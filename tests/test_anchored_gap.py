import math

import numpy as np
import pytest
from pyscf.fci import direct_spin1  # type: ignore[import-untyped]

from haar_q.algorithms.anchored_gap import anchored_gap, restricted_difference_bounds, transported_block


def test_transport_encloses_actual_ground_and_uses_full_residual() -> None:
    a = np.diag([-1.0, 0.5, 2.0])
    b = a + np.array([[0.15, 0.12j, 0], [-0.12j, -0.03, 0.01], [0, 0.01, 0.04]])
    bounds = np.linalg.eigvalsh(b - a)
    v = np.array([3j, 0, 0])
    result = anchored_gap(
        v, b @ v, anchor_ground=(-1.002, -0.999), anchor_excited_lower=0.45, operator_interval=(bounds[0], bounds[-1])
    )
    gap = np.linalg.eigvalsh(b)[0] + 1
    assert result.temple_used and result.lower <= gap <= result.upper
    assert result.width < 0.025
    assert result.variance == pytest.approx(0.12**2)


def test_excited_root_zero_variance_does_not_certify_a_ground_state() -> None:
    v = np.array([0, 1])
    result = anchored_gap(v, v, anchor_ground=(0, 0), anchor_excited_lower=1, operator_interval=(-0.5, 0.5))
    assert not result.temple_used and (result.lower, result.upper) == (-0.5, 0.5)


def test_inconsistent_physical_bounds_and_complex_energy_fail() -> None:
    v = np.ones(1)
    kwargs = dict(anchor_ground=(0.0, 0.0), anchor_excited_lower=2.0, operator_interval=(0.5, 1.0))
    with pytest.raises(ValueError, match="empty gap"):
        anchored_gap(v, -v, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Hermitian"):
        anchored_gap(v, 1j * v, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("counts", [(2, 1), (2, 0), (1, 1), (0, 1), (0, 0)])
def test_pair_bounds_enclose_whole_explicit_spectrum(counts: tuple[int, int]) -> None:
    n = 3
    rng = np.random.default_rng(1611)
    h, factor = rng.normal(size=(2, n, n))
    h, factor = h + h.T, factor + factor.T
    eri = np.einsum("pq,rs->pqrs", factor, factor)
    lo, hi = restricted_difference_bounds(0.3, h, eri, counts)
    dim = math.prod(math.comb(n, k) for k in counts)
    h2 = direct_spin1.absorb_h1e(h, eri, n, counts, 0.5)
    mat = np.column_stack([direct_spin1.contract_2e(h2, v, n, counts).ravel() for v in np.eye(dim)])
    levels = np.linalg.eigvalsh(mat) + 0.3
    assert lo <= levels[0] + 1e-12 and levels[-1] <= hi + 1e-12


def test_repartition_recovers_exact_scalar_after_one_two_body_cancellation() -> None:
    h = np.diag([-0.3, 0.4, 0.7])
    ident = np.eye(3)
    eri = -(np.einsum("pq,rs->pqrs", h, ident) + np.einsum("pq,rs->pqrs", ident, h)) / 2
    assert restricted_difference_bounds(0.125, h, eri, (2, 1)) == pytest.approx((0.125, 0.125))


@pytest.mark.parametrize("k", [1, 3, 6])
def test_compressed_block_matches_uncompressed_comparison_operator(k: int) -> None:
    rng = np.random.default_rng(12)
    mat = rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7))
    h = mat + mat.conj().T
    anchor = np.linalg.qr(mat)[0]
    u, q = anchor[:, :k], anchor[:, k:]
    gamma = np.linalg.eigvalsh(q.conj().T @ h @ q)[0] - 0.5
    result = transported_block(u, h @ u, complement_lower=gamma)
    compare = h - q @ (q.conj().T @ h @ q - gamma * np.eye(7 - k)) @ q.conj().T
    lo = np.linalg.eigvalsh(compare)[:2]
    assert (result.ground_lower, result.excited_lower) == pytest.approx(lo)
    assert np.all(lo <= np.linalg.eigvalsh(h)[:2] + 1e-12)
    loose = transported_block(u, h @ u, complement_lower=gamma, coupling="norm")
    assert loose.ground_lower <= result.ground_lower + 1e-12
    assert loose.excited_lower <= result.excited_lower + 1e-12


def test_uncoupled_complement_roots_count_with_multiplicity() -> None:
    u = np.eye(5)[:, :1]
    result = transported_block(u, u, complement_lower=-2)
    assert (result.ground_lower, result.excited_lower, result.ritz_upper) == (-2, -2, 1)
