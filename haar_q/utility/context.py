"""
This file contains the common step to create a model and network for various scripts.
"""

import sys
import logging
import typing
import pathlib
import dataclasses
import errno
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
import torch
import dacite
import omegaconf
from hydra.core.hydra_config import HydraConfig
from .model_dict import model_dict, ModelProto, NetworkProto
from .random_engine import dump_random_engine_state, load_random_engine_state
from .optimizer import migrate_optimizer
from .reporting import CycleResult, RunReport, calculation_report


DACITE_CAST = [pathlib.Path, torch.device, tuple]


@dataclasses.dataclass
class RuntimeContext:
    """
    This class defines the common runtime environment.
    """

    # The parent path to load the checkpoint from, leave empty to use the current folder or start from scratch
    parent_path: pathlib.Path | None = None
    # The manual random seed, leave empty for set seed automatically
    random_seed: int | None = None
    # The interval to save the checkpoint
    checkpoint_interval: int = 5
    # The device to run on
    device: torch.device = torch.device(type="cuda", index=0)
    # The dtype of the network, leave empty to skip modifying the dtype
    dtype: str | torch.dtype | None = None
    # The maximum absolute step for the process, leave empty to loop forever
    max_absolute_step: int | None = None
    # The maximum relative step for the process, leave empty to loop forever
    max_relative_step: int | None = None
    # CUDA ordinals visible to this process. The first device owns the model and checkpoints.
    gpu_devices: tuple[int, ...] = ()
    # Positive values partition the operator by terms and cap each device block.
    hamiltonian_term_batch_size: int = 0

    def __post_init__(self) -> None:
        self._report: RunReport | None = None
        if type(self.hamiltonian_term_batch_size) is not int or self.hamiltonian_term_batch_size < 0:
            raise ValueError("common.hamiltonian_term_batch_size must be a nonnegative integer.")
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval <= 0:
            raise ValueError("common.checkpoint_interval must be a positive integer.")
        for name in ("max_relative_step", "max_absolute_step"):
            limit = getattr(self, name)
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"common.{name} must be a positive integer or null.")
        if self.gpu_devices:
            if self.device.type != "cuda":
                raise ValueError("common.gpu_devices requires common.device=cuda or cuda:<primary>.")
            if any(type(i) is not int or i < 0 for i in self.gpu_devices):
                raise ValueError("common.gpu_devices must contain nonnegative integer CUDA ordinals.")
            if len(set(self.gpu_devices)) != len(self.gpu_devices):
                raise ValueError("common.gpu_devices must contain distinct CUDA ordinals.")
            if self.device.index is not None and self.device.index != self.gpu_devices[0]:
                raise ValueError("common.device must match the first entry in common.gpu_devices.")
            count = torch.cuda.device_count()
            if max(self.gpu_devices) >= count:
                raise ValueError(f"Requested common.gpu_devices={self.gpu_devices} but only {count} GPUs are visible.")
            self.device = torch.device("cuda", self.gpu_devices[0])
        if isinstance(self.dtype, str):
            match self.dtype:
                case "bfloat16":
                    self.dtype = torch.bfloat16
                case "float16" | "half":
                    self.dtype = torch.float16
                case "float32" | "float":
                    self.dtype = torch.float32
                case "float64" | "double":
                    self.dtype = torch.float64
                case _:
                    raise ValueError(f"Unsupported dtype: {self.dtype}")
        if self.max_absolute_step is not None and self.max_relative_step is not None:
            raise ValueError("Both max_absolute_step and max_relative_step are set, please set only one of them.")

    def folder(self) -> pathlib.Path:
        """
        Get the folder for storing logs.
        """
        return pathlib.Path(HydraConfig.get().runtime.output_dir)

    @contextmanager
    def reporting(self, config: omegaconf.DictConfig) -> Iterator[None]:
        """Enable run files and progress output for this command-line calculation."""
        devices = ", ".join(f"cuda:{index}" for index in self.gpu_devices) or str(self.device)
        with calculation_report(self.folder(), config, devices) as report:
            self._report = report
            try:
                yield
            finally:
                self._report = None

    def setup(self) -> dict[str, typing.Any]:
        """
        Setup the runtime environment, and returns the loaded checkpoint data (if any).
        """
        logging.info("Log directory: %s", self.folder())
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch."
            )
        if self.gpu_devices:
            logging.info("Selected CUDA devices: %s (primary %s)", self.gpu_devices, self.device)
        self.folder().mkdir(parents=True, exist_ok=True)

        logging.info("Disabling PyTorch's default gradient computation")
        torch.set_grad_enabled(False)

        logging.info("Attempting to load checkpoint")
        data: typing.Any = {}
        checkpoint_path = self.folder() / "data.pth" if self.parent_path is None else self.parent_path
        if checkpoint_path.exists():
            logging.info("Checkpoint found at: %s", checkpoint_path)
            data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            logging.info("Checkpoint loaded successfully")
        else:
            if self.parent_path is not None:
                raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
            logging.info("Checkpoint not found at: %s, start from scratch", checkpoint_path)

        if self.random_seed is not None:
            logging.info("Setting random seed to: %d", self.random_seed)
            torch.manual_seed(self.random_seed)
        elif "random" in data:
            logging.info("Loading random seed from the checkpoint")
            torch.set_rng_state(data["random"]["host"])
            if data["random"]["device_type"] == self.device.type:
                load_random_engine_state(data["random"]["device"], self.device)
                workers = data["random"].get("cuda_workers", [])
                if len(workers) == len(self.gpu_devices[1:]):
                    for index, state in zip(self.gpu_devices[1:], workers):
                        torch.cuda.set_rng_state(state, index)
                elif self.gpu_devices[1:]:
                    logging.info("Worker RNG states unavailable for this GPU count; using the current worker states.")
            else:
                logging.info("Skipping loading random engine state for device since the device type does not match")
        else:
            logging.info("Random seed not specified, using current seed: %d", torch.seed())

        logging.info("The checkpoints will be saved every %d steps", self.checkpoint_interval)
        return data

    def cycle_limit_reached(self, action: str, data: dict[str, typing.Any]) -> bool:
        """Check a resumed iterative job before it samples or overwrites its checkpoint."""
        if self.max_absolute_step is None:
            return False
        if action in {"haar", "imag", "excited", "haar_with_orbit"}:
            counters = data.get("haar", data.get("imag", {}))
        elif action in {"vmc", "pretrain", "guide"}:
            counters = data.get(action, {})
        else:
            return False
        return bool(counters.get("global", 0) >= self.max_absolute_step)

    def save(self, data: typing.Any, step: int, *, result: CycleResult | None = None) -> None:
        """
        Save data to checkpoint.
        """
        data["random"] = {
            "host": torch.get_rng_state(),
            "device": dump_random_engine_state(self.device),
            "device_type": self.device.type,
        }
        if len(self.gpu_devices) > 1:
            data["random"]["cuda_workers"] = [torch.cuda.get_rng_state(i) for i in self.gpu_devices[1:]]
        folder = self.folder()
        latest = folder / "data.pth"
        with tempfile.TemporaryDirectory(dir=folder, prefix=".checkpoint-") as staging:
            snapshot = pathlib.Path(staging) / f"data.{step}.pth"
            torch.save(data, snapshot)
            if step % self.checkpoint_interval == 0:
                staged_latest = pathlib.Path(staging) / latest.name
                try:
                    staged_latest.symlink_to(snapshot.name)
                except OSError as exc:
                    unsupported = exc.errno in {
                        errno.EACCES,
                        errno.EPERM,
                        errno.ENOSYS,
                        errno.ENOTSUP,
                        errno.EOPNOTSUPP,
                    }
                    if not unsupported and getattr(exc, "winerror", None) not in {1, 50, 1314}:
                        raise
                    logging.info("Publishing a regular checkpoint file because symlinks are unavailable")
                    shutil.copyfile(snapshot, staged_latest)
                # Finish both writes before replacing either published checkpoint.
                snapshot.replace(folder / snapshot.name)
                staged_latest.replace(latest)
            else:
                snapshot.replace(latest)
        if self._report is not None:
            self._report.checkpoint(step, result)
        if self.max_relative_step is not None:
            self.max_absolute_step = step + self.max_relative_step - 1
            self.max_relative_step = None
        if self.max_absolute_step is not None and step >= self.max_absolute_step:
            logging.info("Reached the maximum step, exiting")
            sys.exit(0)

    def create_model(self, model_config: omegaconf.DictConfig) -> ModelProto:
        """
        Create a model instance from the configuration.
        """
        model_t = model_dict[model_config.name]
        logging.info("Loading the model: %s", model_config.name)
        # Instantiate the parameters first
        model_param = dacite.from_dict(
            data_class=model_t.config_t,
            data=omegaconf.OmegaConf.to_container(model_config.params, resolve=True),  # type: ignore[arg-type]
            config=dacite.Config(cast=DACITE_CAST),
        )
        # Then create the model
        model: ModelProto = model_t(model_param)
        self.configure_model_devices(model)
        logging.info("Physical model loaded successfully")
        return model

    def configure_model_devices(self, model: ModelProto) -> None:
        """Select determinant partitioning or memory-bounded term partitioning for native operators."""
        if self.hamiltonian_term_batch_size or len(self.gpu_devices) > 1:
            from ..hamiltonian import Hamiltonian
            from .parallel_hamiltonian import ParallelHamiltonian
            from .term_hamiltonian import TermHamiltonian

            hamiltonian = getattr(model, "hamiltonian", None)
            if not isinstance(hamiltonian, Hamiltonian):
                raise ValueError("Hamiltonian partitioning requires a model with a native HAAR-Q Hamiltonian.")
            if self.hamiltonian_term_batch_size:
                if isinstance(hamiltonian, TermHamiltonian):
                    return
                devices = tuple(torch.device("cuda", i) for i in self.gpu_devices) or (self.device,)
                if devices[0] == torch.device("cuda"):
                    devices = (torch.device("cuda", torch.cuda.current_device()),)
                operator = TermHamiltonian(hamiltonian, devices, self.hamiltonian_term_batch_size)
                setattr(model, "hamiltonian", operator)
                logging.info(
                    "Partitioned %d Hamiltonian terms across %d device(s), at most %d terms per block.",
                    len(operator.site),
                    len(operator.devices),
                    operator.batch_size,
                )
            elif not isinstance(hamiltonian, ParallelHamiltonian):
                setattr(model, "hamiltonian", ParallelHamiltonian(hamiltonian, self.gpu_devices))

    def create_network(
        self,
        network_config: omegaconf.DictConfig,
        model: ModelProto,
        state_dict: dict[str, typing.Any] | None = None,
    ) -> NetworkProto:
        """
        Create a network instance from the configuration.

        Args:
            network_config: The network configuration part (e.g., config.network).
            model: The physics model instance.
            state_dict: Optional state dict to load into the network.
        """
        network_name = network_config.name
        network_config_t = model.network_dict[network_name]

        logging.info("Initializing the network: %s", network_name)
        network_param = dacite.from_dict(
            data_class=network_config_t,
            data=omegaconf.OmegaConf.to_container(network_config.params, resolve=True),  # type: ignore[arg-type]
            config=dacite.Config(cast=DACITE_CAST),
        )
        # Built-in networks initialize on the CPU. When their parameters are
        # being restored, those discarded draws must not advance the sampler.
        with torch.random.fork_rng(devices=[], enabled=state_dict is not None):
            network: NetworkProto = network_param.create(model)
        logging.info("Network initialized successfully")

        # load_state_dict copies into the destination tensors. Set the requested
        # precision first so float64 checkpoints never pass through float32.
        logging.info("Moving network to device: %s", self.device)
        assert not isinstance(self.dtype, str)
        network = network.to(device=self.device, dtype=self.dtype)
        if state_dict is not None:
            logging.info("Loading state dict of the network")
            network.load_state_dict(state_dict)
        else:
            logging.info("Skipping loading state dict of the network")

        family = network_name.split("/")[0]
        if len(self.gpu_devices) > 1 and family in {"mlp", "transformers", "mps", "spin_backflow"}:
            from .parallel_wavefunction import ParallelWavefunction

            logging.info("Evaluating %s amplitude batches across GPUs %s", family, self.gpu_devices)
            return typing.cast(
                NetworkProto, ParallelWavefunction(network, self.gpu_devices, transformer=family == "transformers")
            )

        if family == "spin_backflow":
            # Determinant batches, sector sampling and quadrature use eager PyTorch.
            return network

        logging.info("Compiling the network")
        network = torch.jit.script(network)  # type: ignore[assignment]

        return network

    def create_optimizer(
        self,
        optimizer_config: omegaconf.DictConfig,
        params: typing.Iterable[torch.Tensor],
        state_dict: dict[str, typing.Any] | None = None,
    ) -> torch.optim.Optimizer:
        """
        Create an optimizer instance from the configuration.

        Args:
            optimizer_config: The optimizer configuration.
            params: The parameters to optimize.
            state_dict: Optional state dict to load into the optimizer.
        """
        logging.info("Initializing the optimizer")

        optimizer_t = getattr(torch.optim, optimizer_config.name)
        # Torch saves group options in checkpoints. Keep YAML sequences as plain Python values.
        options = typing.cast(
            dict[str, typing.Any], omegaconf.OmegaConf.to_container(optimizer_config.params, resolve=True)
        )
        optimizer: torch.optim.Optimizer = optimizer_t(params=params, **options)

        if state_dict is not None:
            logging.info("Loading state dict of the optimizer")
            optimizer.load_state_dict(state_dict)
            migrate_optimizer(optimizer)
        else:
            logging.info("Skipping loading state dict of the optimizer")

        return optimizer
