"""Paired projected HAAR-VMC for electronic energy differences in a matched orbital basis."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch

from ..utility.model_dict import ModelProto, NetworkProto
from .vmc import _batched_projected_backward, _projected_energy_loss, _projected_energy_residual, expand_seeds


@dataclass(frozen=True)
class ReactionVMCSettings:
    """Counts apply per endpoint. The common basis is the union of all endpoint proposals."""

    seed_count: int = 16
    target_basis_size: int = 64
    optimizer_steps: int = 10
    cycles: int = 2
    warmup_steps: int = 10
    transfer: bool = True
    amplitude_batch_size: int = 0
    refinement_count: int = 0

    def __post_init__(self) -> None:
        for name in (
            "seed_count",
            "target_basis_size",
            "optimizer_steps",
            "cycles",
            "warmup_steps",
            "amplitude_batch_size",
            "refinement_count",
        ):
            minimum = 0 if name in {"warmup_steps", "amplitude_batch_size", "refinement_count"} else 1
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Reaction setting {name} must be an integer >= {minimum}.")
        if self.target_basis_size < self.seed_count:
            raise ValueError("target_basis_size must be at least seed_count.")
        if type(self.transfer) is not bool:
            raise ValueError("transfer must be a boolean.")


@dataclass(frozen=True)
class ReactionCycle:
    cycle: int
    basis_size: int
    energies: dict[str, float]
    differences: dict[str, float]
    residual_norms: dict[str, float]
    candidate_size: int
    refinement_size: int
    external_residual_norms: dict[str, float]


@torch.no_grad()
def _propose(model: ModelProto, network: NetworkProto, settings: ReactionVMCSettings) -> torch.Tensor:
    seeds, psi, _, _ = network.generate_unique(settings.seed_count)
    if not len(seeds) or not psi.isfinite().all():
        raise ValueError("Reaction sampling produced an empty or nonfinite wavefunction.")
    return expand_seeds(model, seeds, psi, settings.target_basis_size)


def _fit(
    model: ModelProto,
    network: NetworkProto,
    optimizer: torch.optim.Optimizer,
    basis: torch.Tensor,
    steps: int,
    batch: int,
) -> None:
    @torch.enable_grad()  # type: ignore[no-untyped-call]
    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        if batch:
            energy = _batched_projected_backward(network, model, basis, batch)
        else:
            psi = network(basis)
            with torch.no_grad():
                hpsi = model.apply_within(basis, psi.detach(), basis)
            energy, loss = _projected_energy_loss(psi, hpsi)
            loss.backward()  # type: ignore[no-untyped-call]
        if not torch.isfinite(energy):
            raise ValueError("Nonfinite projected reaction energy during optimization.")
        return energy

    for _ in range(steps):
        optimizer.step(closure)  # type: ignore[arg-type]


def _refine(
    models: dict[str, ModelProto], basis: torch.Tensor, normalized: dict[str, torch.Tensor], count: int
) -> tuple[torch.Tensor, int, dict[str, float]]:
    """Screen endpoint paths, then rank external rows by their largest exact residual magnitude."""
    if not count:
        return basis[:0], 0, {}
    candidates = torch.unique(
        torch.cat(
            [m.find_relative(basis, normalized[name], count, configs_exclude=basis) for name, m in models.items()]
        ),
        dim=0,
    )
    if not len(candidates):
        return basis[:0], 0, dict.fromkeys(models, 0.0)
    norms = {}
    scores = torch.zeros(len(candidates), device=basis.device, dtype=torch.float64)
    for name, model in models.items():
        # Matvec sums every path into this row, including paths that cancel.
        residual = model.apply_within(basis, normalized[name], candidates)
        norms[name] = torch.linalg.vector_norm(residual).item()
        if not math.isfinite(norms[name]):
            raise ValueError(f"Nonfinite external residual at endpoint {name}.")
        scores = torch.maximum(scores, residual.abs())
    # Stable order gives tied scores a reproducible packed-row tiebreak.
    selected = torch.argsort(scores, descending=True, stable=True)[:count]
    selected = selected[scores[selected] > 0]
    return candidates[selected], len(candidates), norms


@torch.no_grad()
def _measure(
    models: dict[str, ModelProto],
    networks: dict[str, NetworkProto],
    basis: torch.Tensor,
    contrasts: dict[str, dict[str, float]],
    reference: str,
    batch: int,
    cycle: int,
    refinement_count: int,
) -> tuple[ReactionCycle, torch.Tensor]:
    """Evaluate every final state on exactly the same support and energy origin."""
    energies: dict[str, float] = {}
    residuals: dict[str, float] = {}
    centered: dict[str, torch.Tensor] = {}
    normalized: dict[str, torch.Tensor] = {}
    for name in (reference, *(k for k in models if k != reference)):
        if batch:
            psi = torch.cat([networks[name](chunk) for chunk in torch.split(basis, batch)])
        else:
            psi = networks[name](basis)
        hpsi = models[name].apply_within(basis, psi, basis)
        energy, residual = _projected_energy_residual(psi, hpsi)
        norm2 = torch.vdot(psi, psi).real
        if refinement_count:
            normalized[name] = psi / norm2.sqrt()
        energies[name] = energy.item()
        residuals[name] = (torch.linalg.vector_norm(residual) * norm2.sqrt()).item()
        if not math.isfinite(energies[name]) or not math.isfinite(residuals[name]):
            raise ValueError(f"Nonfinite projected energy or residual at endpoint {name}.")
        # Subtract a common scalar before accumulating the determinant contributions.
        # Unlike local energies this expression stays defined at individual amplitude nodes.
        centered[name] = (psi.conj() * (hpsi - energies[reference] * psi)).real / norm2
    differences = {}
    for label, weights in contrasts.items():
        terms = torch.zeros_like(centered[reference], dtype=torch.float64)
        for name, weight in weights.items():
            terms.add_(centered[name], alpha=weight)
        # Floating-point representations of balanced decimal coefficients can sum to a few ulps.
        differences[label] = terms.sum().item() + energies[reference] * math.fsum(weights.values())
        if not math.isfinite(differences[label]):
            raise ValueError(f"Nonfinite reaction energy difference for contrast {label}.")
    selected, candidate_size, external = _refine(models, basis, normalized, refinement_count)
    return ReactionCycle(
        cycle, len(basis), energies, differences, residuals, candidate_size, len(selected), external
    ), selected


def run_reaction_vmc(
    models: dict[str, ModelProto],
    networks: dict[str, NetworkProto],
    optimizer_factory: Callable[[NetworkProto], torch.optim.Optimizer],
    contrasts: dict[str, dict[str, float]],
    settings: ReactionVMCSettings,
    reference: str,
) -> list[ReactionCycle]:
    """Optimize endpoint ground states on paired supports and return balanced electronic contrasts.

    The caller supplies identically ordered occupation labels, a common particle/spin sector
    and consistent scalar energy conventions. Each endpoint minimizes its own variational
    energy. Direct differences use the post-update normalized contributions.
    """
    if len(models) < 2 or models.keys() != networks.keys() or reference not in models:
        raise ValueError("Reaction VMC requires at least two matched model/network endpoints and a valid reference.")
    parameters: set[int] = set()
    for network in networks.values():
        current = {id(p) for p in network.parameters()}
        if current & parameters:
            raise ValueError("Each reaction endpoint needs independent network parameters.")
        parameters.update(current)
    if not contrasts:
        raise ValueError("Specify at least one reaction energy difference.")
    for label, weights in contrasts.items():
        if (
            not weights.keys() <= models.keys()
            or not all(math.isfinite(w) for w in weights.values())
            or not any(w > 0 for w in weights.values())
            or not any(w < 0 for w in weights.values())
            or abs(math.fsum(weights.values())) > 1e-14 * max(abs(w) for w in weights.values())
        ):
            raise ValueError(f"Contrast {label} needs valid endpoints and finite balanced positive/negative weights.")

    origin = networks[reference]
    if settings.warmup_steps:
        support = _propose(models[reference], origin, settings)
        _fit(
            models[reference],
            origin,
            optimizer_factory(origin),
            support,
            settings.warmup_steps,
            settings.amplitude_batch_size,
        )
    if settings.transfer:
        state = origin.state_dict()
        for name, network in networks.items():
            if name != reference:
                network.load_state_dict(state)
    # The reference and its copies start paired training with fresh optimizer moments.
    optimizers = {name: optimizer_factory(network) for name, network in networks.items()}
    history = []
    carry = None
    for cycle in range(1, settings.cycles + 1):
        proposals = [_propose(model, networks[name], settings) for name, model in models.items()]
        if carry is not None and len(carry):
            proposals.append(carry)
        basis = torch.unique(torch.cat(proposals), dim=0)
        for name, network in networks.items():
            _fit(
                models[name], network, optimizers[name], basis, settings.optimizer_steps, settings.amplitude_batch_size
            )
        summary, carry = _measure(
            models,
            networks,
            basis,
            contrasts,
            reference,
            settings.amplitude_batch_size,
            cycle,
            settings.refinement_count,
        )
        history.append(summary)
    return history
