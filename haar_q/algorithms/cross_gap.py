"""Direct electronic energy differences from aligned endpoint wavefunctions.

All vectors must use the same orthonormal determinant basis and electron
sector. The caller supplies orbital transport including its fermionic signs.
Include nuclear and frozen-core shifts in the Hamiltonian difference to report
total energies. No eigenvalue or reference energy enters the fit.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CrossGapResult:
    """Energies use the units of the Hamiltonians. Overlap mass is dimensionless."""

    raw_gap: float | None
    gap: float | None
    overlap_mass: float
    residual_rms: float | None
    condition_bound: float | None
    clipped: bool
    bounds: tuple[float, float] | None

    @property
    def accepted(self) -> bool:
        return self.gap is not None


def _matrix(values: ArrayLike, name: str, *, allow_vector: bool = False) -> NDArray:
    data = np.asarray(values)
    if data.dtype.kind not in "bifuc":
        raise ValueError(f"{name} must be numeric")
    data = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64, copy=False)
    if allow_vector and data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return data


def _weights(weights: ArrayLike | None, size: int) -> NDArray:
    if weights is None:
        return np.full(size, 1 / size)
    array = np.asarray(weights)
    if array.shape != (size,) or array.dtype.kind not in "biuf":
        raise ValueError("Provide one real weight per replica")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all() or np.any(array < 0) or array.max() == 0:
        raise ValueError("Replica weights must be finite, nonnegative, with positive total weight")
    scaled = array / array.max()
    return scaled / scaled.sum()


def lowest_replica_ritz(gram: ArrayLike, hamiltonian: ArrayLike) -> tuple[float, NDArray]:
    """Solve the endpoint variational problem in the linearly independent replica span."""
    g, h = _matrix(gram, "gram"), _matrix(hamiltonian, "hamiltonian")
    if g.shape[0] != g.shape[1] or g.shape != h.shape:
        raise ValueError("The Gram and Hamiltonian blocks must be square with the same shape")
    levels, basis = np.linalg.eigh((g + g.conj().T) / 2)
    keep = levels > 1e-10 * levels[-1]
    if not keep.any() or levels[0] < -1e-10 * levels[-1]:
        raise ValueError("Replica Gram matrix must be positive semidefinite with nonzero rank")
    x = basis[:, keep] / np.sqrt(levels[keep])
    projected = x.conj().T @ h @ x
    energies, coeff = np.linalg.eigh((projected + projected.conj().T) / 2)
    return float(energies[0]), x @ coeff[:, 0]


def cross_gap_from_blocks(
    overlap: ArrayLike,
    action: ArrayLike,
    *,
    min_overlap_mass: float = 1e-4,
    bounds: tuple[float, float] | None = None,
    left_weights: ArrayLike | None = None,
    right_weights: ArrayLike | None = None,
) -> CrossGapResult:
    """Fit a real right-minus-left gap to cross-replica Hamiltonian equations.

    For normalized columns A and B, supply S=A†B and K=A†(H_B-H_A)B.
    One can reuse endpoint actions via K=A†(H_B B)-(H_A A)†B. The fit
    minimizes the weighted sum of |K_ij-g S_ij|² with product weights.
    Exact endpoint eigenvectors with a common energy at each endpoint obey
    K=g S. For approximate replicas the fit residual measures inconsistency
    among equations and does not bound the physical error.

    Abstains when the weighted mean of |S_ij|² falls below min_overlap_mass
    or is numerically zero. At fixed states, an operator perturbation changes
    the fit by at most its spectral norm times condition_bound. Optional
    caller-supplied bounds must enclose the target gap. For the difference
    between two ground energies, spectral bounds on H_B-H_A suffice by the
    variational principle. Projecting the fit onto a valid interval can only
    decrease its distance to the target.
    """
    s, k = _matrix(overlap, "overlap"), _matrix(action, "action")
    if s.shape != k.shape:
        raise ValueError("The overlap and action blocks must have identical shapes")
    if not np.isfinite(min_overlap_mass) or not 0 <= min_overlap_mass <= 1:
        raise ValueError("min_overlap_mass must be between zero and one")
    if bounds is not None:
        lo, hi = map(float, bounds)
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("bounds must be finite and ordered")
        bounds = (lo, hi)
    magnitude = np.abs(s)
    original_type = np.asarray(overlap).real.dtype
    eps = np.finfo(original_type).eps if original_type.kind == "f" else np.finfo(float).eps
    if np.any(magnitude > 1 + max(1e-12, 8 * eps)):
        raise ValueError("The overlap block must come from individually normalized columns")
    weights = np.outer(_weights(left_weights, s.shape[0]), _weights(right_weights, s.shape[1]))
    mass = float(np.sum(weights * magnitude**2))
    if mass < min_overlap_mass or mass <= np.finfo(float).eps ** 2:
        return CrossGapResult(None, None, mass, None, None, False, bounds)

    raw = float(np.vdot(weights * s, k).real / mass)
    rms = float(np.linalg.norm(np.sqrt(weights) * (k - raw * s)))
    if not np.isfinite([raw, rms]).all():
        raise ValueError("Unrepresentable fit or residual; rescale the energy units")
    condition = float(np.sum(weights * magnitude) / mass)
    gap = float(np.clip(raw, *bounds)) if bounds is not None else raw
    return CrossGapResult(raw, gap, mass, rms, condition, gap != raw, bounds)


def cross_gap(
    left: ArrayLike,
    right: ArrayLike,
    delta_right: ArrayLike,
    *,
    min_overlap_mass: float = 1e-4,
    bounds: tuple[float, float] | None = None,
    left_weights: ArrayLike | None = None,
    right_weights: ArrayLike | None = None,
) -> CrossGapResult:
    """Fit a gap from state columns and (H_right-H_left) applied to right.

    Vectors are accepted for a single replica. Each column is normalized
    together with its action so amplitudes and phases can vary between runs.
    """
    a = _matrix(left, "left", allow_vector=True)
    b = _matrix(right, "right", allow_vector=True)
    action = _matrix(delta_right, "delta_right", allow_vector=True)
    if b.shape != action.shape or a.shape[0] != b.shape[0]:
        raise ValueError("States and actions must share a basis; one action is required per right replica")
    norm_a, norm_b = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    if any(np.any(norm == 0) or not np.isfinite(norm).all() for norm in (norm_a, norm_b)):
        raise ValueError("State norms must be finite and positive")
    bra = (a / norm_a).conj().T
    return cross_gap_from_blocks(
        bra @ (b / norm_b),
        bra @ (action / norm_b),
        min_overlap_mass=min_overlap_mass,
        bounds=bounds,
        left_weights=left_weights,
        right_weights=right_weights,
    )
