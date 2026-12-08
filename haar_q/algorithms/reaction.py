"""Paired molecular HAAR-VMC through the standard HAAR-Q input and reporting path."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import platform
import tempfile
import time
from typing import Any, cast
import zipfile

from omegaconf import DictConfig, OmegaConf
import torch

from ..models.fcidump import read_fcidump
from ..utility.action_dict import action_dict
from ..utility.context import RuntimeContext
from ..version import __version__
from .reaction_vmc import ReactionVMCSettings, run_reaction_vmc


_RESULTS = ("REACTION_NETWORKS", "REACTION_SNAPSHOTS", "REACTION.tsv", "REACTION.json")


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class _SnapshotWriter:
    """Store one cycle at a time. The containing run publishes all artifacts together."""

    def __init__(self, staged: Path, endpoints: dict[str, Path], metadata: dict[str, Any]) -> None:
        self.staged = staged
        (staged / "REACTION_SNAPSHOTS").mkdir()
        self.metadata = metadata
        self.inputs: dict[str, dict[str, str]] = {}
        for name, path in endpoints.items():
            self.inputs[name] = {"fcidump": str(path.resolve()), "sha256": _sha256(path)}
        self.pending: dict[str, dict[str, Any]] = {}
        self.paths: list[str] = []

    def __call__(self, cycle: int, name: str, basis: torch.Tensor, normalized: torch.Tensor, energy_Eh: float) -> None:
        if cycle != len(self.paths) + 1 or name in self.pending:
            raise RuntimeError("Unexpected endpoint or cycle order in the reaction snapshot.")
        self.pending[name] = {
            **self.inputs[name],
            "basis": basis.detach().cpu(),
            "amplitudes": normalized.detach().cpu(),
            "energy_Eh": energy_Eh,
        }
        if self.pending.keys() == self.inputs.keys():
            path = f"REACTION_SNAPSHOTS/cycle_{cycle:06d}.pth"
            torch.save({**self.metadata, "cycle": cycle, "endpoints": self.pending}, self.staged / path)
            self.paths.append(path)
            self.pending.clear()


def _require_fresh(folder: Path) -> None:
    if any((folder / name).exists() or (folder / name).is_symlink() for name in _RESULTS):
        raise ValueError("Use a fresh output directory for a paired reaction calculation.")


@contextmanager
def _staged_results(folder: Path) -> Iterator[Path]:
    """Finish all writes before publishing. Publish the JSON manifest last."""
    with tempfile.TemporaryDirectory(dir=folder, prefix=".reaction-") as temporary:
        staged = Path(temporary)
        yield staged
        lock = folder / ".reaction-publish.lock"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise ValueError("A reaction result is being published here. Choose a fresh output directory.") from exc
        try:
            _require_fresh(folder)
            with ExitStack() as rollback:
                for name in _RESULTS:
                    artifact = staged / name
                    if artifact.exists():
                        published = artifact.rename(folder / name)
                        rollback.callback(published.rename, artifact)
                rollback.pop_all()
        finally:
            lock.rmdir()


def _load_reference(path: Path, network_config: DictConfig, sector: tuple[int, int, int]) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Reaction reference checkpoint file not found: {path}")
    # A VMC archive also contains optimizer moments; map its tensors and page in only the network.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    if not isinstance(checkpoint, dict) or not isinstance(state := checkpoint.get("network"), dict) or not state:
        raise ValueError(f"Reaction reference checkpoint must contain a HAAR-Q network state dictionary: {path}")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError(f"Reaction reference checkpoint contains invalid network tensors: {path}")
    saved_config = checkpoint.get("network_config")
    if saved_config is None:
        # Earlier VMC checkpoints stored the architecture alongside their weights in the Hydra run folder.
        sidecar = path.parent / ".hydra" / "config.yaml"
        if sidecar.is_file():
            old_config = OmegaConf.load(sidecar)
            if "network" in old_config:
                saved_config = OmegaConf.to_container(old_config.network, resolve=True)
    if saved_config is not None and saved_config != OmegaConf.to_container(network_config, resolve=True):
        raise ValueError(f"Reaction reference checkpoint network architecture is incompatible: {path}")
    if "sector" in checkpoint and tuple(checkpoint["sector"]) != sector:
        raise ValueError(f"Reaction reference checkpoint electron/spin sector is incompatible: {path}")
    if saved_config is None:
        logging.info("Legacy checkpoint has no architecture metadata; matching network keys and shapes strictly.")
    return state


@dataclass
class ReactionConfig:
    endpoints: dict[str, Path]
    reference: str
    contrasts: dict[str, dict[str, float]]
    orbital_convention: str
    seed_count: int
    target_basis_size: int
    optimizer_steps: int
    unique_seeds: bool
    warmup_steps: int
    transfer: bool
    amplitude_batch_size: int
    refinement_count: int
    reference_checkpoint: Path | None = None
    save_networks: bool = False
    support_mode: str = "union"
    support_cap: int = 0
    save_snapshots: bool = False
    spin_complete_support: bool = False

    def main(self, context: RuntimeContext, runtime_config: DictConfig, checkpoint_data: dict[str, Any]) -> None:
        folder = context.folder()
        _require_fresh(folder)
        if checkpoint_data or context.parent_path:
            raise ValueError("Use a fresh output directory for a paired reaction calculation.")
        if not self.unique_seeds or not self.orbital_convention.strip():
            raise ValueError("Reaction VMC needs unique sampling and a description of the matched orbital convention.")
        if len(self.endpoints) < 2 or self.reference not in self.endpoints:
            raise ValueError("Declare at least two FCIDUMPs and a reference endpoint in the reaction input.")
        if any(not name.strip() or any(c in name for c in "\r\n\t") for name in (*self.endpoints, *self.contrasts)):
            raise ValueError("Use nonempty single-line endpoint and contrast names.")
        # Check electron sectors before expanding any endpoint's spin-orbital integrals.
        sectors = {name: read_fcidump(path, headonly=True)[0] for name, path in self.endpoints.items()}
        n, electrons, ms2 = sectors[self.reference]
        if len(set(sectors.values())) != 1:
            raise ValueError(f"All endpoints must match (NORB, NELEC, MS2), got {sectors}.")
        cycles = context.max_relative_step or context.max_absolute_step
        if cycles is None:
            raise ValueError("Set common.max_relative_step or common.max_absolute_step for the reaction calculation.")
        settings = ReactionVMCSettings(
            seed_count=self.seed_count,
            target_basis_size=self.target_basis_size,
            optimizer_steps=self.optimizer_steps,
            warmup_steps=self.warmup_steps,
            transfer=self.transfer,
            cycles=cycles,
            amplitude_batch_size=self.amplitude_batch_size,
            refinement_count=self.refinement_count,
            support_mode=self.support_mode,
            support_cap=self.support_cap,
            spin_complete_support=self.spin_complete_support,
        )
        models = {}
        for name, path in self.endpoints.items():
            # Endpoint files carry their own scalar offsets. A single-system reference
            # energy in the standard input has no role in a reaction contrast.
            config = OmegaConf.merge(runtime_config.model, {"params": {"model_path": str(path), "ref_energy": None}})
            models[name] = context.create_model(cast(DictConfig, config))
        networks = {}
        for name, model in models.items():
            if name == self.reference and self.reference_checkpoint is not None:
                state = _load_reference(self.reference_checkpoint, runtime_config.network, sectors[name])
                try:
                    networks[name] = context.create_network(runtime_config.network, model, state)
                except RuntimeError as exc:
                    raise ValueError(
                        f"Reaction reference checkpoint is incompatible with the selected network: {exc}"
                    ) from exc
                del state
            else:
                networks[name] = context.create_network(runtime_config.network, model)
        dimension = math.comb(n, (electrons + ms2) // 2) * math.comb(n, (electrons - ms2) // 2)
        # Numeric names keep arbitrary endpoint labels out of filesystem paths.
        checkpoints = (
            {name: f"REACTION_NETWORKS/endpoint_{i:03d}.pth" for i, name in enumerate(models, 1)}
            if self.save_networks
            else {}
        )
        devices = [torch.device("cuda", i) for i in context.gpu_devices] or [context.device]
        payload: dict[str, Any] = {
            "version": __version__,
            "units": "Eh",
            "reference": self.reference,
            "reference_checkpoint": str(self.reference_checkpoint) if self.reference_checkpoint else None,
            "reference_checkpoint_sha256": (
                _sha256(self.reference_checkpoint) if self.save_snapshots and self.reference_checkpoint else None
            ),
            "network_checkpoints": checkpoints,
            "contrasts": self.contrasts,
            "endpoints": {k: str(v) for k, v in self.endpoints.items()},
            "orbital_convention": self.orbital_convention,
            "sector": {"norb": n, "nelec": electrons, "ms2": ms2, "dimension": dimension},
            "settings": asdict(settings),
            "network": OmegaConf.to_container(runtime_config.network, resolve=True),
            "optimizer": OmegaConf.to_container(runtime_config.optimizer, resolve=True),
            "runtime": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "precision": str(context.dtype),
                "torch_threads": torch.get_num_threads(),
                "devices": [str(device) for device in devices],
                "gpu_names": [torch.cuda.get_device_name(device) for device in devices if device.type == "cuda"],
            },
            "seed": context.random_seed,
        }
        with _staged_results(folder) as staged:
            writer = (
                _SnapshotWriter(
                    staged,
                    self.endpoints,
                    {
                        "format": "haar-q-reaction-snapshot-v1",
                        **{
                            key: payload[key]
                            for key in (
                                "version",
                                "sector",
                                "seed",
                                "contrasts",
                                "orbital_convention",
                                "reference",
                                "reference_checkpoint_sha256",
                                "settings",
                                "network",
                                "optimizer",
                                "runtime",
                            )
                        },
                    },
                )
                if self.save_snapshots
                else None
            )
            for device in devices:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            start = time.perf_counter()
            history = run_reaction_vmc(
                models,
                networks,
                lambda net: context.create_optimizer(runtime_config.optimizer, net.parameters()),
                self.contrasts,
                settings,
                self.reference,
                observer=writer,
            )
            for device in devices:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            payload["training_wall_seconds"] = time.perf_counter() - start
            payload["snapshots"] = writer.paths if writer else []
            if writer and (writer.pending or len(writer.paths) != cycles):
                raise RuntimeError("Incomplete reaction snapshots.")
            payload["cycles"] = [asdict(c) for c in history]
            if checkpoints:
                (staged / "REACTION_NETWORKS").mkdir()
                for name, relpath in checkpoints.items():
                    torch.save(
                        {
                            "network": networks[name].state_dict(),
                            "network_config": OmegaConf.to_container(runtime_config.network, resolve=True),
                            "sector": sectors[name],
                            "endpoint": name,
                        },
                        staged / relpath,
                    )
            (staged / "REACTION.json").write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            with (staged / "REACTION.tsv").open("w", encoding="utf-8") as output:
                output.write("cycle\tbasis\tcontrast\tdelta_Eh\tdelta_kcal_per_mol\n")
                for result in history:
                    for label, delta in result.differences.items():
                        output.write(
                            f"{result.cycle}\t{result.basis_size}\t{label}\t{delta:.12f}\t{delta * 627.509474:.8f}\n"
                        )
        for label, delta in history[-1].differences.items():
            message = f"{label}  {delta:+.10f} Eh  {delta * 627.509474:+.4f} kcal/mol"
            print(message, flush=True)
            logging.info(message)


action_dict["reaction"] = ReactionConfig
