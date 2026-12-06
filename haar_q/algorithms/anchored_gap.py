"""Propagate a ground-energy enclosure from an independently characterized anchor."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


def restricted_difference_bounds(
    core: float, h: np.ndarray, eri: np.ndarray, counts: tuple[int, int]
) -> tuple[float, float]:
    """Bound the whole restricted operator spectrum from small difference integrals.

    eri[p,q,r,s] is in chemists' ordering. At fixed N every one-body
    term can also be distributed over electron pairs. Intersect five valid
    decompositions. Identical-spin pairs live in the antisymmetric space.
    The largest eigenproblem is spatial-pair sized, independent of the
    many-determinant dimension. This dense implementation supports n <= 16.
    """
    h, eri = np.asarray(h), np.asarray(eri)
    if h.ndim != 2 or not 1 <= len(h) <= 16 or h.shape != (len(h), len(h)) or eri.shape != (len(h),) * 4:
        raise ValueError("Supply a square one-body matrix and a four-index ERI array for 1 to 16 orbitals.")
    n = len(h)
    if not all(isinstance(k, (int, np.integer)) and 0 <= k <= n for k in counts) or len(counts) != 2:
        raise ValueError("Invalid alpha and beta electron counts.")
    if not np.isfinite(h).all() or not np.isfinite(eri).all() or not math.isfinite(core):
        raise ValueError("Difference integrals must be finite.")
    pair = eri.transpose(0, 2, 1, 3).reshape(n * n, n * n)
    if not (
        np.allclose(h, h.T.conj(), atol=1e-12, rtol=1e-12)
        and np.allclose(pair, pair.T.conj(), atol=1e-12, rtol=1e-12)
        and np.allclose(eri, eri.transpose(2, 3, 0, 1), atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("Expected Hermitian, particle-exchange symmetric restricted integrals.")
    orbitals = np.linalg.eigvalsh(h)
    one_lo = sum(orbitals[:k].sum() for k in counts)
    one_hi = sum(orbitals[n - k :].sum() for k in counts)
    electrons = sum(counts)
    if electrons < 2:
        return float(core + one_lo), float(core + one_hi)
    distributed = (np.kron(h, np.eye(n)) + np.kron(np.eye(n), h)) / (electrons - 1)
    same = sum(math.comb(k, 2) for k in counts)
    opposite = counts[0] * counts[1]
    i, j = np.triu_indices(n, k=1)
    ij, ji = n * i + j, n * j + i
    lows, highs = [], []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = pair + t * distributed
        lo, hi = core + (1 - t) * one_lo, core + (1 - t) * one_hi
        if opposite:
            levels = np.linalg.eigvalsh(p)
            lo += opposite * levels[0]
            hi += opposite * levels[-1]
        if same:
            levels = np.linalg.eigvalsh(p[np.ix_(ij, ij)] - p[np.ix_(ij, ji)])
            lo += same * levels[0]
            hi += same * levels[-1]
        lows.append(lo)
        highs.append(hi)
    return float(max(lows)), float(min(highs))


@dataclass(frozen=True)
class BlockBounds:
    ground_lower: float
    excited_lower: float
    ritz_upper: float


def transported_block(
    basis: np.ndarray, h_basis: np.ndarray, *, complement_lower: float, coupling: Literal["matrix", "norm"] = "matrix"
) -> BlockBounds:
    """Enclose the two lowest target levels given Q H_target Q >= gamma Q.

    Q projects outside the supplied orthonormal columns. A transported
    anchor provides gamma from a lower bound on its *complement compression*
    plus a lower bound on H_target-H_anchor. Merely approximate anchor roots
    need a justified complement bound of their own.
    """
    u, hu = np.asarray(basis), np.asarray(h_basis)
    if u.ndim != 2 or hu.shape != u.shape or not 1 <= u.shape[1] < u.shape[0]:
        raise ValueError("Expected matching matrices with 1 <= number of columns < sector dimension.")
    if not np.isfinite(u).all() or not np.isfinite(hu).all() or not math.isfinite(complement_lower):
        raise ValueError("The block and complement floor must be finite.")
    n, k = u.shape
    if not np.allclose(u.conj().T @ u, np.eye(k), rtol=0, atol=1e-10):
        raise ValueError("The anchor block must have orthonormal columns.")
    m = u.conj().T @ hu
    if not np.allclose(m, m.conj().T, rtol=1e-12, atol=1e-10):
        raise ValueError("The projected target Hamiltonian must be Hermitian.")
    m = (m + m.T.conj()) * 0.5
    c = hu - u @ m
    # Only range(C) couples to the retained block. Keep tiny singular
    # values, including zeros, to preserve multiplicities at crossings.
    _, s, vh = np.linalg.svd(c, full_matrices=False)
    ritz = np.linalg.eigvalsh(m)
    if coupling == "norm":
        # Below gamma the Schur term C* C / (gamma-lambda) can be
        # upper-bounded by ||C||^2 I / (gamma-lambda) for every root.
        lower = 0.5 * (ritz + complement_lower - np.hypot(ritz - complement_lower, 2 * s[0]))
        return BlockBounds(float(lower[0]), float(lower[1]) if k > 1 else complement_lower, float(ritz[0]))
    if coupling != "matrix":
        raise ValueError("Choose matrix or norm for the residual coupling.")
    rank_limit = min(k, n - k)
    b = s[:rank_limit, None] * vh[:rank_limit]
    small = np.block([[m, b.T.conj()], [b, complement_lower * np.eye(rank_limit)]])
    levels = np.linalg.eigvalsh(small)
    extra = min(2, n - k - rank_limit)
    if extra:
        levels = np.sort(np.r_[levels, np.full(extra, complement_lower)])
    return BlockBounds(float(levels[0]), float(levels[1]), float(ritz[0]))


@dataclass(frozen=True)
class AnchorGap:
    lower: float
    upper: float
    energy: float
    variance: float
    excited_floor: float
    temple_used: bool

    @property
    def width(self) -> float:
        return self.upper - self.lower


def anchored_gap(
    trial: np.ndarray,
    h_trial: np.ndarray,
    *,
    anchor_ground: tuple[float, float],
    anchor_excited_lower: float,
    operator_interval: tuple[float, float],
    block: BlockBounds | None = None,
) -> AnchorGap:
    """Enclose E0(B)-E0(A) in one common finite Hermitian sector.

    The caller supplies independently justified bounds on E0(A), E1(A)
    and the whole spectrum of H_B-H_A. E1 counts eigenvalues including
    multiplicity. h_trial must be the full H_B action, including couplings
    outside the support of the trial and using the same scalar convention.
    In particular, a selected-space variance cannot be substituted here.
    All guarantees assume valid inputs and exact arithmetic.
    """
    a_lo, a_hi = anchor_ground
    d_lo, d_hi = operator_interval
    if not all(math.isfinite(x) for x in (a_lo, a_hi, anchor_excited_lower, d_lo, d_hi)):
        raise ValueError("All supplied spectral bounds must be finite.")
    if a_lo > a_hi or d_lo > d_hi:
        raise ValueError("Spectral bounds must be ordered.")
    v, hv = np.asarray(trial), np.asarray(h_trial)
    if v.ndim != 1 or v.size == 0 or hv.shape != v.shape or not np.isfinite(v).all() or not np.isfinite(hv).all():
        raise ValueError("Supply a finite trial vector and its full action with identical vector shapes.")
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("The trial must have positive finite norm.")
    v, hv = v / norm, hv / norm
    expectation = complex(np.vdot(v, hv))
    if abs(expectation.imag) > 1e-10 * max(1, abs(expectation)):
        raise ValueError("The Rayleigh quotient of a Hermitian Hamiltonian must be real.")
    energy = float(expectation.real)
    residual = hv - energy * v
    variance = float(np.vdot(residual, residual).real)
    floor = anchor_excited_lower + d_lo
    if block is not None:
        if not all(math.isfinite(x) for x in (block.excited_lower, block.ground_lower, block.ritz_upper)):
            raise ValueError("The transported block bounds must be finite.")
        floor = max(floor, block.excited_lower)
    if not all(math.isfinite(x) for x in (energy, variance, floor)):
        raise ValueError("Nonfinite trial moments or transported threshold.")
    used = energy < floor
    lower = max(d_lo, energy - variance / (floor - energy) - a_hi) if used else d_lo
    upper = min(d_hi, energy - a_lo)
    if block is not None:
        lower = max(lower, block.ground_lower - a_hi)
        upper = min(upper, block.ritz_upper - a_lo)
    if lower > upper:
        # Endpoints from independent floating-point paths can straddle an
        # exact equality. Keep their hull only within roundoff at this scale.
        scale = max(1.0, abs(energy), abs(a_lo), abs(a_hi), abs(lower), abs(upper))
        if lower - upper > 64 * np.finfo(float).eps * scale:
            raise ValueError("The supplied bounds and Hamiltonian action imply an empty gap interval.")
        lower, upper = upper, lower
    return AnchorGap(float(lower), float(upper), energy, variance, floor, used)
