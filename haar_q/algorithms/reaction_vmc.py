"""Paired projected HAAR-VMC for electronic energy differences in a matched orbital basis."""

from collections.abc import Callable
from dataclasses import dataclass, field
import math

import torch

from ..utility.model_dict import ModelProto, NetworkProto
from .vmc_objective import _batched_projected_backward, _projected_energy_loss, _projected_energy_residual, expand_seeds
from .spin_support import complete_spin_support


@dataclass(frozen=True)
class ReactionVMCSettings:
    """Proposal counts apply per endpoint; support_cap limits the basis actually fitted."""

    seed_count: int = 16
    target_basis_size: int = 64
    optimizer_steps: int = 10
    cycles: int = 2
    warmup_steps: int = 10
    transfer: bool = True
    amplitude_batch_size: int = 0
    refinement_count: int = 0
    support_mode: str = "union"
    support_cap: int = 0
    spin_complete_support: bool = False

    def __post_init__(self) -> None:
        for name in (
            "seed_count",
            "target_basis_size",
            "optimizer_steps",
            "cycles",
            "warmup_steps",
            "amplitude_batch_size",
            "refinement_count",
            "support_cap",
        ):
            minimum = 0 if name in {"warmup_steps", "amplitude_batch_size", "refinement_count", "support_cap"} else 1
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Reaction setting {name} must be an integer >= {minimum}.")
        if self.target_basis_size < self.seed_count:
            raise ValueError("target_basis_size must be at least seed_count.")
        if type(self.transfer) is not bool:
            raise ValueError("transfer must be a boolean.")
        if type(self.spin_complete_support) is not bool:
            raise ValueError("spin_complete_support must be a boolean.")
        if self.support_mode not in ("union", "independent"):
            raise ValueError("support_mode must be 'union' or 'independent'.")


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
    proposal_sizes: dict[str, int] = field(default_factory=dict)
    support_sizes: dict[str, int] = field(default_factory=dict)
    fit_evaluations: dict[str, int] = field(default_factory=dict)
    warmup_evaluations: dict[str, int] = field(default_factory=dict)
    matvec_calls: dict[str, int] = field(default_factory=dict)
    selection_calls: dict[str, int] = field(default_factory=dict)


WavefunctionObserver = Callable[[int, str, torch.Tensor, torch.Tensor, float], None]


def _amplitudes(network: NetworkProto, basis: torch.Tensor, batch: int) -> torch.Tensor:
    if batch:
        return torch.cat([network(chunk) for chunk in torch.split(basis, batch)])
    return network(basis)


@torch.no_grad()
def _limit_support(basis: torch.Tensor, networks: list[NetworkProto], settings: ReactionVMCSettings) -> torch.Tensor:
    """Truncate lexically ordered rows by maximum conditional probability across participating endpoints."""
    cap = settings.support_cap
    spin_complete = settings.spin_complete_support or any(
        getattr(net, "requires_spin_complete_support", False) for net in networks
    )
    if not spin_complete and (not cap or len(basis) <= cap):
        return basis
    if spin_complete and not cap:
        cap = settings.target_basis_size * len(networks) + settings.refinement_count
    scores = torch.zeros(len(basis), device=basis.device, dtype=torch.float64)
    for net in networks:
        absolute = _amplitudes(net, basis, settings.amplitude_batch_size).abs().to(torch.float64)
        maximum = absolute.max()
        if not torch.isfinite(maximum) or maximum <= 0:
            raise ValueError("Each endpoint must have a finite, positive norm on its proposal space.")
        weights = (absolute / maximum).square()
        scores = torch.maximum(scores, weights / weights.sum())
    priority = torch.argsort(scores, descending=True, stable=True)
    if spin_complete:
        return complete_spin_support(
            basis[priority], cap, min_singles=max(getattr(net, "twice_spin", 0) for net in networks)
        )
    return basis[torch.sort(priority[:cap]).values]


@torch.no_grad()
def _propose(model: ModelProto, network: NetworkProto, settings: ReactionVMCSettings) -> tuple[torch.Tensor, int]:
    seeds, psi, _, _ = network.generate_unique(settings.seed_count)
    if not len(seeds) or not psi.isfinite().all():
        raise ValueError("Reaction sampling produced an empty or nonfinite wavefunction.")
    return expand_seeds(model, seeds, psi, settings.target_basis_size), int(len(seeds) < settings.target_basis_size)


def _fit(
    model: ModelProto,
    network: NetworkProto,
    optimizer: torch.optim.Optimizer,
    basis: torch.Tensor,
    steps: int,
    batch: int,
) -> int:
    calls = 0

    @torch.enable_grad()  # type: ignore[no-untyped-call]
    def closure() -> torch.Tensor:
        nonlocal calls
        calls += 1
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
    return calls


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
    bases: dict[str, torch.Tensor],
    contrasts: dict[str, dict[str, float]],
    reference: str,
    settings: ReactionVMCSettings,
    cycle: int,
    observer: WavefunctionObserver | None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, torch.Tensor]]:
    """Evaluate each final state on its fitted support using a common energy origin."""
    energies: dict[str, float] = {}
    residuals: dict[str, float] = {}
    centered: dict[str, torch.Tensor] = {}
    normalized: dict[str, torch.Tensor] = {}
    for name in (reference, *(k for k in models if k != reference)):
        basis = bases[name]
        psi = _amplitudes(networks[name], basis, settings.amplitude_batch_size)
        hpsi = models[name].apply_within(basis, psi, basis)
        energy, residual = _projected_energy_residual(psi, hpsi)
        norm2 = torch.vdot(psi, psi).real
        energies[name] = energy.item()
        residuals[name] = (torch.linalg.vector_norm(residual) * norm2.sqrt()).item()
        if not math.isfinite(energies[name]) or not math.isfinite(residuals[name]):
            raise ValueError(f"Nonfinite projected energy or residual at endpoint {name}.")
        if observer is not None or settings.refinement_count:
            state = psi / norm2.sqrt()
            if observer is not None:
                observer(cycle, name, basis, state, energies[name])
            if settings.refinement_count:
                normalized[name] = state
        # Subtract a common scalar before accumulating the determinant contributions.
        # Unlike local energies this expression stays defined at individual amplitude nodes.
        centered[name] = (psi.conj() * (hpsi - energies[reference] * psi)).real / norm2
    differences = {}
    for label, weights in contrasts.items():
        if settings.support_mode == "union":
            terms = torch.zeros_like(centered[reference], dtype=torch.float64)
            for name, weight in weights.items():
                terms.add_(centered[name], alpha=weight)
            delta = terms.sum().item()
        else:
            # Independent row indices do not refer to the same determinants.
            delta = math.fsum(
                weight * centered[name].sum(dtype=torch.float64).item() for name, weight in weights.items()
            )
        # Floating-point representations of balanced decimal coefficients can sum to a few ulps.
        differences[label] = delta + energies[reference] * math.fsum(weights.values())
        if not math.isfinite(differences[label]):
            raise ValueError(f"Nonfinite reaction energy difference for contrast {label}.")
    return energies, differences, residuals, normalized


def run_reaction_vmc(
    models: dict[str, ModelProto],
    networks: dict[str, NetworkProto],
    optimizer_factory: Callable[[NetworkProto], torch.optim.Optimizer],
    contrasts: dict[str, dict[str, float]],
    settings: ReactionVMCSettings,
    reference: str,
    *,
    observer: WavefunctionObserver | None = None,
) -> list[ReactionCycle]:
    """Optimize endpoint ground states on paired supports and return balanced electronic contrasts.

    The caller supplies identically ordered occupation labels, a common particle/spin sector
    and consistent scalar energy conventions. Each endpoint minimizes its own variational
    energy. The optional read-only observer receives the post-update packed
    rows, normalized amplitudes and energy for each cycle and endpoint.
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
    warmup = dict.fromkeys(models, 0)
    warmup_selection = 0
    if settings.warmup_steps:
        support, warmup_selection = _propose(models[reference], origin, settings)
        if (
            settings.support_cap
            or settings.spin_complete_support
            or getattr(origin, "requires_spin_complete_support", False)
        ):
            support = _limit_support(torch.unique(support, dim=0), [origin], settings)
        warmup[reference] = _fit(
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
    groups = [tuple(models)] if settings.support_mode == "union" else [(name,) for name in models]
    carry: dict[str, torch.Tensor] = {}
    for cycle in range(1, settings.cycles + 1):
        proposals = {}
        selection_calls = {}
        for name, model in models.items():
            rows, selection_calls[name] = _propose(model, networks[name], settings)
            proposals[name] = torch.unique(rows, dim=0)
        if cycle == 1:
            selection_calls[reference] += warmup_selection
        bases = {}
        for names in groups:
            pieces = [proposals[name] for name in names]
            if names[0] in carry and len(carry[names[0]]):
                pieces.append(carry[names[0]])
            ordered = torch.unique(torch.cat(pieces), dim=0) if len(pieces) > 1 else pieces[0]
            basis = _limit_support(ordered, [networks[name] for name in names], settings)
            bases.update(dict.fromkeys(names, basis))
        fits = {}
        for name, network in networks.items():
            fits[name] = _fit(
                models[name],
                network,
                optimizers[name],
                bases[name],
                settings.optimizer_steps,
                settings.amplitude_batch_size,
            )
        energies, deltas, residuals, normalized = _measure(
            models, networks, bases, contrasts, reference, settings, cycle, observer
        )
        warm = warmup if cycle == 1 else dict.fromkeys(models, 0)
        matvec_calls = {name: fits[name] + warm[name] + 1 for name in models}
        external = {}
        candidates = 0
        for names in groups:
            selected, n_candidates, norms = _refine(
                {name: models[name] for name in names}, bases[names[0]], normalized, settings.refinement_count
            )
            carry[names[0]] = selected
            candidates += n_candidates
            external.update(norms)
            for name in names:
                selection_calls[name] += int(settings.refinement_count > 0)
                matvec_calls[name] += int(n_candidates > 0)
        unique_rows = (
            len(bases[reference])
            if settings.support_mode == "union"
            else len(torch.unique(torch.cat(list(bases.values())), dim=0))
        )
        history.append(
            ReactionCycle(
                cycle=cycle,
                basis_size=unique_rows,
                energies=energies,
                differences=deltas,
                residual_norms=residuals,
                candidate_size=candidates,
                refinement_size=sum(len(rows) for rows in carry.values()),
                external_residual_norms=external,
                proposal_sizes={name: len(rows) for name, rows in proposals.items()},
                support_sizes={name: len(rows) for name, rows in bases.items()},
                fit_evaluations=fits,
                warmup_evaluations=warm,
                matvec_calls=matvec_calls,
                selection_calls=selection_calls,
            )
        )
    return history
