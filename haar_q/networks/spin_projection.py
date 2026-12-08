"""Finite SU(2) quadrature for a collinear, spatially varying Slater determinant."""

import numpy as np
from scipy.special import eval_jacobi  # type: ignore[import-untyped]
import torch
from torch.autograd.function import once_differentiable
from typing import Any


class _Determinant(torch.autograd.Function):
    """First-order determinant with the cofactor derivative even at rank N-1 nodes."""

    @staticmethod
    def forward(ctx: Any, matrix: torch.Tensor) -> torch.Tensor:
        lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
        indices = torch.arange(1, matrix.shape[-1] + 1, device=matrix.device)
        parity = (pivots != indices).sum(-1) % 2
        value = (1 - 2 * parity) * lu.diagonal(dim1=-2, dim2=-1).prod(-1)
        ctx.save_for_backward(matrix, lu, pivots, info, value)
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        matrix, lu, pivots, info, value = ctx.saved_tensors
        eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
        cofactor = torch.empty_like(matrix)
        regular = (info == 0) & (value != 0)
        if bool(regular.all()):
            cofactor = torch.linalg.lu_solve(lu, pivots, value.conj()[:, None, None] * eye, adjoint=True)
        else:
            if bool(regular.any()):
                cofactor[regular] = torch.linalg.lu_solve(
                    lu[regular], pivots[regular], value[regular].conj()[:, None, None] * eye, adjoint=True
                )
            # At a node det(A) A^{-H} is undefined but the determinant
            # polynomial has a well-defined gradient. Form the products of
            # all singular values except one, avoiding division by zero.
            u, singular, vh = torch.linalg.svd(matrix[~regular], full_matrices=False)
            one = torch.ones_like(singular[:, :1])
            prefix = torch.cat((one, singular[:, :-1].cumprod(1)), dim=1)
            suffix = torch.cat((singular[:, 1:].flip([1]).cumprod(1).flip([1]), one), dim=1)
            phase = torch.linalg.det(u @ vh).conj()
            cofactor[~regular] = (u * (phase[:, None] * prefix * suffix)[:, None, :]) @ vh
        return (gradient[:, None, None] * cofactor,)


def _det(matrix: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and matrix.requires_grad:
        return _Determinant.apply(matrix)  # type: ignore[no-untyped-call]
    return torch.linalg.det(matrix)


class SpinProjector(torch.nn.Module):
    """Evaluate <occupation|P^S_MM|Slater> with alpha columns followed by beta.

    Each batch element can use its own spatial orbital matrix. To preserve
    total spin in the resulting wavefunction that matrix must be identical
    for all spin assignments of the same spatial occupation pattern.
    The returned coefficient uses the repository's interleaved Fock order.
    """

    quadrature: torch.Tensor

    def __init__(self, n_alpha: int, n_beta: int, twice_spin: int) -> None:
        super().__init__()
        n = n_alpha + n_beta
        m2 = abs(n_alpha - n_beta)
        if min(n_alpha, n_beta) < 0 or not m2 <= twice_spin <= n or (twice_spin - m2) % 2:
            raise ValueError("Choose a physical total spin compatible with the particle numbers and spin projection.")
        self.n_alpha, self.n_beta, self.twice_spin = n_alpha, n_beta, twice_spin
        # Both endpoints have M=(N_alpha-N_beta)/2. Each term in the
        # rotated overlap contains an even number of spin flips. With u
        # singly occupied sites the integrand has degree <= u/2+S in cos(beta).
        max_nodes = self.node_count(n)
        table = np.zeros((max_nodes, max_nodes, 3))
        for k in range(1, max_nodes + 1):
            x, w = np.polynomial.legendre.leggauss(k)
            c, s = np.sqrt((1 + x) / 2), np.sqrt((1 - x) / 2)
            d_mm = c**m2 * eval_jacobi((twice_spin - m2) // 2, 0, m2, x)
            weight = w * (twice_spin + 1) / 2 * d_mm
            table[k - 1, :k] = np.column_stack([c, s, weight])
        self.register_buffer("quadrature", torch.from_numpy(table), persistent=False)

    def node_count(self, unpaired: int) -> int:
        """Number of Gauss points sufficient for a batch with at most this many open sites."""
        return (unpaired + self.twice_spin) // 4 + 1

    def forward(self, spatial: torch.Tensor, occupations: torch.Tensor) -> torch.Tensor:
        """Accept orbital matrices [batch, sites, particles] and binary occupations [batch, 2*sites]."""
        n = self.n_alpha + self.n_beta
        if spatial.ndim != 3 or spatial.shape[2] != n:
            raise ValueError("Expected one spatial orbital column per particle.")
        batch, sites, _ = spatial.shape
        if max(self.n_alpha, self.n_beta) > sites or self.twice_spin > 2 * sites - n:
            raise ValueError("The orbital capacity cannot represent the requested spin sector.")
        if occupations.shape != (batch, 2 * sites) or occupations.dtype not in (torch.bool, torch.uint8):
            raise ValueError("Expected binary interleaved alpha/beta occupations.")
        if occupations.device != spatial.device or not (spatial.is_floating_point() or spatial.is_complex()):
            raise ValueError(
                "Orbital matrices and occupations must share a device and orbitals must be floating point."
            )
        if not torch.isfinite(spatial).all() or (occupations.dtype == torch.uint8 and torch.any(occupations > 1)):
            raise ValueError("Spin projection requires finite orbitals and binary occupations.")
        occupied = occupations.bool()
        valid = (occupied[:, ::2].sum(1) == self.n_alpha) & (occupied[:, 1::2].sum(1) == self.n_beta)
        if batch == 0:
            return spatial.sum((1, 2))
        if n == 0:
            return torch.where(valid, spatial.sum((1, 2)) + 1, 0)
        indices = torch.arange(2 * sites, device=spatial.device)
        # Retain canonical Fock order even when occupations differ in each row.
        # Sorting sentinels also allows out-of-sector rows to return zero.
        rows = torch.where(occupied, indices, 2 * sites).sort(dim=1).values[:, :n].clamp_max(2 * sites - 1)
        orbitals = spatial.gather(1, (rows // 2).unsqueeze(-1).expand(-1, -1, n))
        if min(self.n_alpha, self.n_beta) == 0:
            return torch.where(valid, _det(orbitals), 0)
        beta_row = (rows % 2).bool().unsqueeze(-1)
        beta_column = torch.arange(n, device=spatial.device) >= self.n_alpha
        same = beta_row == beta_column
        unpaired = occupied[:, ::2] ^ occupied[:, 1::2]
        seniority = unpaired.sum(1)
        valid = valid & (seniority >= self.twice_spin)
        max_open = int(torch.where(valid, seniority, 0).max().item())
        if max_open == 0:
            # All surviving rows are closed-shell singlets (or the batch has none).
            return torch.where(valid, _det(orbitals * same), 0)
        nodes = self.node_count(max_open)
        rule = self.quadrature[nodes - 1, :nodes].to(device=spatial.device, dtype=spatial.real.dtype)
        is_open_row = unpaired.gather(1, rows // 2).unsqueeze(-1)
        result = spatial.new_zeros(batch)
        for c, s, w in rule.unbind():
            # exp(-i beta S_y) has off-diagonals (-s,+s) for alpha,beta rows.
            rotation = torch.where(same, c, torch.where(beta_row, s, -s))
            # Inverse-rotate both rows of each doubly occupied spatial orbital.
            # This multiplies the determinant by det(R^-1)=1, and leaves a
            # spin-diagonal block whose entries are independent of the angle.
            result = result + w * _det(orbitals * torch.where(is_open_row, rotation, same))
        return torch.where(valid, result, 0)
