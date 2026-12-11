"""
This file implements a variational Monte Carlo method for solving quantum many-body problems.
"""

import logging
import typing
import dataclasses
import omegaconf
import torch
import torch.utils.tensorboard
from ..utility.context import RuntimeContext
from ..utility.action_dict import action_dict
from ..utility.reporting import CycleResult
from .spin_support import complete_spin_support, spin_residual
from .vmc_objective import (
    _batched_projected_backward,
    _projected_energy_loss,
    _projected_energy_residual as _projected_energy_residual,
    expand_seeds,
    sampled_energy,
)


@dataclasses.dataclass
class VmcConfig:
    """
    The VMC optimization for solving quantum many-body problems.
    """

    # The sampling count
    sampling_count: int = 4000
    # Target total number of configurations after Hamiltonian-guided expansion
    relative_count: int = 40000
    # The number of steps for the local optimizer
    local_step: int = 1000
    # Generate configuration uniquely
    unique: bool = True
    # Optimize on the entire expanded support; False restores the legacy objective
    hamiltonian_guided: bool = True
    # Maximum amplitude configurations per forward/backward pass; zero keeps the original full batch
    amplitude_batch_size: int = 0
    # Admit complete spin assignments within each selected spatial pattern.
    spin_complete_support: bool = False
    # Optional post-update spin measurement on the saved zero-extended selected state.
    spin_diagnostic_twice_s: int | None = None

    def __post_init__(self) -> None:
        if self.sampling_count <= 0:
            raise ValueError("sampling_count must be positive.")
        if self.relative_count < 0:
            raise ValueError("relative_count must be nonnegative.")
        if self.local_step <= 0:
            raise ValueError("local_step must be positive.")
        if type(self.amplitude_batch_size) is not int or self.amplitude_batch_size < 0:
            raise ValueError("amplitude_batch_size must be a nonnegative integer (0 disables batching).")
        if self.amplitude_batch_size and not self.hamiltonian_guided:
            raise ValueError("amplitude_batch_size requires hamiltonian_guided=True.")
        if type(self.spin_complete_support) is not bool or (self.spin_complete_support and not self.hamiltonian_guided):
            raise ValueError("spin_complete_support is a boolean option for Hamiltonian-guided VMC.")
        if self.spin_diagnostic_twice_s is not None and (
            type(self.spin_diagnostic_twice_s) is not int
            or self.spin_diagnostic_twice_s < 0
            or not self.hamiltonian_guided
        ):
            raise ValueError("spin_diagnostic_twice_s requires a nonnegative integer and Hamiltonian-guided VMC.")

    def main(
        self,
        context: RuntimeContext,
        runtime_config: omegaconf.DictConfig,
        checkpoint_data: dict[str, typing.Any],
    ) -> None:
        """
        The main function for the VMC optimization.
        """

        # Create Model and Network
        model = context.create_model(runtime_config.model)
        network = context.create_network(runtime_config.network, model, checkpoint_data.get("network"))
        spin_complete = self.spin_complete_support or getattr(network, "requires_spin_complete_support", False)
        if spin_complete and not self.hamiltonian_guided:
            raise ValueError("A spin-adapted proposal network requires Hamiltonian-guided VMC.")
        data = checkpoint_data
        data["network_config"] = omegaconf.OmegaConf.to_container(runtime_config.network, resolve=True)
        if hasattr(model, "n_qubits") and hasattr(model, "n_electrons") and hasattr(model, "n_spins"):
            data["sector"] = (model.n_qubits // 2, model.n_electrons, model.n_spins)
        if self.spin_diagnostic_twice_s is not None:
            if "sector" not in data:
                raise ValueError("The VMC spin diagnostic requires a fixed molecular electron and Ms sector.")
            norb, electrons, ms2 = data["sector"]
            s2 = self.spin_diagnostic_twice_s
            if s2 < abs(ms2) or s2 > min(electrons, 2 * norb - electrons) or (s2 - ms2) % 2:
                raise ValueError("spin_diagnostic_twice_s is incompatible with the molecular spin sector.")

        # Create Optimizer
        optimizer = context.create_optimizer(
            runtime_config.optimizer, network.parameters(), checkpoint_data.get("optimizer")
        )

        logging.info(
            "Arguments Summary: Sampling Count: %d, Relative Count: %d, Local Steps: %d, Unique: %s, "
            "Hamiltonian Guided: %s, Amplitude Batch Size: %d",
            self.sampling_count,
            self.relative_count,
            self.local_step,
            self.unique,
            self.hamiltonian_guided,
            self.amplitude_batch_size,
        )

        if "vmc" not in data:
            data["vmc"] = {"global": 0, "local": 0}
        elif self.spin_diagnostic_twice_s is None:
            data["vmc"].pop("spin_diagnostic", None)

        writer = torch.utils.tensorboard.SummaryWriter(log_dir=context.folder())  # type: ignore[no-untyped-call]

        while True:
            logging.info("Starting a new optimization cycle")

            logging.info("Sampling configurations")
            reweight = None
            if self.unique:
                configs_i, psi_i, _, _ = network.generate_unique(self.sampling_count)
                if not self.hamiltonian_guided:
                    reweight = torch.ones_like(psi_i, dtype=torch.float64)
            else:
                configs_i, psi_i, count, _ = network.generate(self.sampling_count)
                if not self.hamiltonian_guided:
                    reweight = count / psi_i.abs() ** 2
            logging.info("Sampling completed, unique configurations count: %d", len(configs_i))

            logging.info("Calculating relative configurations")
            configs_dst = expand_seeds(model, configs_i, psi_i, self.relative_count)
            if self.hamiltonian_guided:
                # Each selected configuration is one basis state, regardless of
                # sampling multiplicity. New neighbors participate in gradients.
                if spin_complete:
                    configs_dst = complete_spin_support(
                        configs_dst,
                        max(self.sampling_count, self.relative_count),
                        min_singles=getattr(network, "twice_spin", 0),
                    )
                else:
                    configs_dst = torch.unique(configs_dst, dim=0)
                configs_src = configs_dst
            else:
                configs_src = configs_i
            logging.info("Relative configurations calculated, count: %d", len(configs_dst))
            writer.add_scalar("vmc/configs/sampled", len(configs_i), data["vmc"]["global"])  # type: ignore[no-untyped-call]
            writer.add_scalar("vmc/configs/expanded", len(configs_dst), data["vmc"]["global"])  # type: ignore[no-untyped-call]

            @torch.enable_grad()  # type: ignore[no-untyped-call]
            def closure() -> torch.Tensor:
                # Optimizing energy
                optimizer.zero_grad()
                if self.amplitude_batch_size:
                    return _batched_projected_backward(network, model, configs_src, self.amplitude_batch_size)
                psi_src = network(configs_src)
                if self.hamiltonian_guided:
                    with torch.no_grad():
                        hpsi = model.apply_within(configs_src, psi_src.detach(), configs_src)
                    energy, loss = _projected_energy_loss(psi_src, hpsi)
                    loss.backward()  # type: ignore[no-untyped-call]
                    return energy

                assert reweight is not None
                with torch.no_grad():
                    psi_dst = network(configs_dst)
                    hamiltonian_psi_dst = model.apply_within(configs_dst, psi_dst, configs_src)
                energy = sampled_energy(psi_src, hamiltonian_psi_dst, reweight).real
                energy.backward()  # type: ignore[no-untyped-call]
                return energy

            logging.info("Starting local optimization process")

            for i in range(self.local_step):
                energy: torch.Tensor = optimizer.step(closure)  # type: ignore[assignment,arg-type]
                logging.info(
                    "Local optimization in progress, step: %d, energy: %.10f, ref energy: %.10f",
                    i,
                    energy.item(),
                    model.ref_energy,
                )
                writer.add_scalar("vmc/energy", energy, data["vmc"]["local"])  # type: ignore[no-untyped-call]
                writer.add_scalar("vmc/error", energy - model.ref_energy, data["vmc"]["local"])  # type: ignore[no-untyped-call]
                data["vmc"]["local"] += 1

            logging.info("Local optimization process completed")

            if self.spin_diagnostic_twice_s is not None:
                module = typing.cast(torch.nn.Module, network)
                training = module.training
                module.eval()
                try:
                    with torch.no_grad():
                        chunks = torch.split(configs_dst, self.amplitude_batch_size or len(configs_dst))
                        amplitudes = torch.cat([network(chunk).detach().cpu() for chunk in chunks]).to(torch.complex128)
                finally:
                    module.train(training)
                norm = torch.linalg.vector_norm(amplitudes)
                if not torch.isfinite(norm) or norm == 0:
                    raise ValueError("The post-update spin diagnostic requires a finite positive selected norm.")
                state, rows = amplitudes / norm, configs_dst.detach().cpu()
                spin = 0.5 * self.spin_diagnostic_twice_s
                norb, electrons, ms2 = data["sector"]
                expectation, error = spin_residual(rows, state, norb, electrons, ms2, spin)
                data["vmc"]["spin_diagnostic"] = {
                    "twice_s": self.spin_diagnostic_twice_s,
                    "s2": expectation,
                    "residual": error,
                    "basis": rows,
                    "amplitudes": state,
                }
                logging.info(
                    "Post-update selected state: <S^2>=%.10f; target S=%g, spin residual=%.4e", expectation, spin, error
                )
                writer.add_scalar("vmc/spin/s2", expectation, data["vmc"]["global"])  # type: ignore[no-untyped-call]
                writer.add_scalar("vmc/spin/residual", error, data["vmc"]["global"])  # type: ignore[no-untyped-call]

            writer.flush()  # type: ignore[no-untyped-call]

            logging.info("Saving model checkpoint")
            data["vmc"]["global"] += 1
            data["network"] = network.state_dict()
            data["optimizer"] = optimizer.state_dict()
            result = CycleResult(len(configs_i), len(configs_dst), energy.item())
            context.save(data, data["vmc"]["global"], result=result)
            logging.info("Checkpoint successfully saved")

            logging.info("Current optimization cycle completed")


action_dict["vmc"] = VmcConfig
