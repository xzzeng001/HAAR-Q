"""Seed expansion and differentiable energy estimators shared by VMC workflows."""

import typing

import torch

from ..utility.model_dict import ModelProto, NetworkProto


def expand_seeds(model: ModelProto, seeds: torch.Tensor, psi: torch.Tensor, target: int) -> torch.Tensor:
    """Append Hamiltonian-connected states, preserving the seed rows as a prefix."""
    remaining = target - len(seeds)
    if remaining <= 0:
        return seeds
    return torch.cat((seeds, model.find_relative(seeds, psi, remaining, configs_exclude=seeds)))


def sampled_energy(psi: torch.Tensor, hpsi: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted sampled estimator with only the bra differentiated by VMC and guide."""
    bra = psi.conj() * weights
    return (bra @ hpsi) / (bra @ psi.detach())


def _projected_energy_residual(psi: torch.Tensor, hpsi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use one global norm for the entire selected configuration space."""
    with torch.no_grad():
        state = psi.detach()
        norm = torch.vdot(state, state).real
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("The wavefunction must have a finite, positive norm on the selected configurations.")
        energy = torch.vdot(state, hpsi.detach()).real / norm
        residual = (hpsi.detach() - energy * state) / norm
    return energy, residual


def _projected_energy_loss(psi: torch.Tensor, hpsi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the selected-space energy and a surrogate with its exact gradient.

    The Hamiltonian must be Hermitian, and ``hpsi`` must be its action on
    ``psi`` in the same fixed configuration basis. Native Hamiltonian kernels
    need not support autograd: the detached residual supplies both terms of
    the Rayleigh-quotient derivative, including the factor of two.
    """
    energy, residual = _projected_energy_residual(psi, hpsi)
    loss = 2 * torch.vdot(psi, residual).real
    return energy, loss


def _batched_projected_backward(
    network: NetworkProto, model: ModelProto, configs: torch.Tensor, batch_size: int
) -> torch.Tensor:
    """Accumulate the exact gradient while retaining only one chunk's graph.

    Amplitudes must be deterministic and independent across configurations,
    as in the built-in MLP, Transformer and MPS networks. The full amplitude
    vector and Hamiltonian action remain in memory; only activations are batched.
    """
    module = typing.cast(torch.nn.Module, network)
    with torch.no_grad():
        # The recomputation pass supplies the single set of persisted router statistics.
        routing = {
            name: value.clone()
            for name, value in module.named_buffers()
            if name.rsplit(".", 1)[-1] in {"accumulater", "count"}
        }
        try:
            psi = torch.cat([network(chunk) for chunk in torch.split(configs, batch_size)])
        finally:
            for name, value in module.named_buffers():
                if name in routing:
                    value.copy_(routing[name])
        hpsi = model.apply_within(configs, psi, configs)
        energy, residual = _projected_energy_residual(psi, hpsi)
        del psi, hpsi
    for chunk, residual_chunk in zip(torch.split(configs, batch_size), torch.split(residual, batch_size), strict=True):
        loss = 2 * torch.vdot(network(chunk), residual_chunk).real
        loss.backward()  # type: ignore[no-untyped-call]
    return energy
