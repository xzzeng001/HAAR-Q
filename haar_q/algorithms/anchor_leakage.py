"""Lower bounds outside an approximate low-energy anchor subspace."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class AnchorLeakage:
    complement_lower: float
    sin_upper: float
    separation: float
    residual_norm: float


def anchor_leakage(
    basis: np.ndarray, anchor_action: np.ndarray, *, ground_lower: float, next_lower: float
) -> AnchorLeakage:
    """Bound the compression of the anchor Hamiltonian to the complement of basis.

    For k orthonormal columns U, supply H_A U in the full sector, an
    independent lower bound on the ground energy and another on the (k+1)th
    energy counting multiplicity. In exact arithmetic, separation from the
    latter bounds the largest principal sine by ||R||_2 / separation using
    the residual Sylvester equation. A unit vector outside U then has weight
    at most sin_upper**2 in the true low-k anchor space.
    """
    u, hu = np.asarray(basis), np.asarray(anchor_action)
    if u.ndim != 2 or hu.shape != u.shape or not 1 <= u.shape[1] < u.shape[0]:
        raise ValueError("Supply matching matrices with 1 <= k < dimension.")
    if not all(math.isfinite(x) for x in (ground_lower, next_lower)) or ground_lower > next_lower:
        raise ValueError("Provide finite ordered anchor spectral floors.")
    if not np.isfinite(u).all() or not np.isfinite(hu).all():
        raise ValueError("The basis and Hamiltonian action must be finite.")
    if not np.allclose(u.conj().T @ u, np.eye(u.shape[1]), rtol=0, atol=1e-10):
        raise ValueError("The anchor basis must have orthonormal columns.")
    projected = u.conj().T @ hu
    if not np.allclose(projected, projected.conj().T, rtol=1e-12, atol=1e-10):
        raise ValueError("The projected Hamiltonian must be Hermitian.")
    projected = (projected + projected.conj().T) / 2
    separation = float(next_lower - np.linalg.eigvalsh(projected)[-1])
    residual = float(np.linalg.norm(hu - u @ projected, ord=2))
    sine = residual / separation if separation > residual else 1.0
    floor = (1 - sine**2) * next_lower + sine**2 * ground_lower
    return AnchorLeakage(float(floor), sine, separation, residual)


def nested_anchor_floors(
    basis: np.ndarray, anchor_action: np.ndarray, *, ground_lower: float, next_lower_by_rank: dict[int, float]
) -> dict[int, AnchorLeakage]:
    """Bound one complement with the lowest nested Ritz spaces of the same anchor block.

    Entry r requires a lower bound on the (r+1)th exact anchor energy.
    Every returned floor holds outside the entire input basis because that
    complement lies inside the complement of each retained Ritz subspace.
    Their maximum uses no new Hamiltonian-vector products.
    """
    u, hu = np.asarray(basis), np.asarray(anchor_action)
    if u.ndim != 2 or hu.shape != u.shape or u.shape[1] not in next_lower_by_rank:
        raise ValueError("Supply matching matrices and the full-rank next-root floor.")
    k = u.shape[1]
    full = anchor_leakage(u, hu, ground_lower=ground_lower, next_lower=next_lower_by_rank[k])
    projected = u.conj().T @ hu
    rotation = np.linalg.eigh((projected + projected.conj().T) / 2)[1]
    floors = {k: full}
    for rank, next_floor in next_lower_by_rank.items():
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= k:
            raise ValueError("Each nested rank must be a positive integer within the block.")
        if rank < k:
            v = rotation[:, :rank]
            floors[rank] = anchor_leakage(u @ v, hu @ v, ground_lower=ground_lower, next_lower=next_floor)
    return floors
