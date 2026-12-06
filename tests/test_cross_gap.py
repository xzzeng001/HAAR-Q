import numpy as np
import pytest

from haar_q.algorithms.cross_gap import cross_gap, cross_gap_from_blocks


def test_exact_roots_in_different_complex_bases() -> None:
    a = np.array([[2.0, 1j], [-1j, 0.0]])
    b = np.array([[1.0, 1.0], [1.0, 2.0]])
    ea, va = np.linalg.eigh(a)
    eb, vb = np.linalg.eigh(b)
    left = np.column_stack([va[:, 0], -2j * va[:, 0]])
    right = (1 + 2j) * vb[:, 0]
    result = cross_gap(left, right, (b - a) @ right)
    assert result.accepted
    assert result.gap == pytest.approx(eb[0] - ea[0])
    assert result.residual_rms == pytest.approx(0.0, abs=1e-13)


def test_weighted_complex_replicas_and_endpoint_action_identity() -> None:
    rng = np.random.default_rng(126)
    a, b, left, right = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(4)]
    a, b = a + a.conj().T, b + b.conj().T
    left /= np.linalg.norm(left, axis=0)
    right /= np.linalg.norm(right, axis=0)
    lw, rw = np.array([0, 2, 4, 1]), np.array([3, 1, 1, 2])
    w = np.outer(lw / lw.sum(), rw / rw.sum())
    s = left.conj().T @ right
    k = left.conj().T @ (b @ right) - (a @ left).conj().T @ right
    result = cross_gap_from_blocks(s, k, left_weights=lw, right_weights=rw)
    assert result.raw_gap is not None
    assert result.raw_gap == pytest.approx((w * s.conj() * k).sum().real / (w * abs(s) ** 2).sum())
    assert result.residual_rms == pytest.approx(np.sqrt((w * abs(k - result.raw_gap * s) ** 2).sum()))
    phases = np.exp(1j * np.arange(4))
    direct = cross_gap(left * phases, right / phases, (b - a) @ right / phases, left_weights=lw, right_weights=rw)
    for name in ("raw_gap", "overlap_mass", "condition_bound", "residual_rms"):
        assert getattr(direct, name) == pytest.approx(getattr(result, name))
    shifted = cross_gap_from_blocks(s, k + 3.5 * s, left_weights=lw, right_weights=rw)
    assert shifted.gap == pytest.approx(3.5 + result.raw_gap)
    reversed_gap = cross_gap_from_blocks(s.conj().T, -k.conj().T, left_weights=rw, right_weights=lw)
    assert reversed_gap.gap == pytest.approx(-result.raw_gap)


def test_bounds_and_fixed_state_operator_sensitivity() -> None:
    left, right = np.array([1.0, 0.0]), np.array([0.1, np.sqrt(0.99)])
    perturbation = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = cross_gap(left, right, perturbation @ right, bounds=(-1.0, 1.0))
    assert result.accepted and result.clipped and result.raw_gap is not None
    assert result.gap == 1.0
    assert result.raw_gap > 9.0
    assert result.condition_bound == pytest.approx(10.0)
    assert result.raw_gap <= result.condition_bound * np.linalg.norm(perturbation, ord=2)


@pytest.mark.parametrize("overlap", [0.0, 1e-12, 1e-4])
def test_unresolved_overlap_abstains(overlap: float) -> None:
    result = cross_gap_from_blocks([[overlap]], [[1.0]])
    assert not result.accepted
    assert result.raw_gap is None and result.gap is None
    assert result.residual_rms is None and not result.clipped
    assert result.overlap_mass == pytest.approx(overlap**2)


def test_one_disconnected_pair_can_be_pooled_with_usable_pairs() -> None:
    s = np.array([[1.0], [0.0]])
    result = cross_gap_from_blocks(s, np.array([[2.0], [3j]]), left_weights=[1, 3])
    assert result.gap == pytest.approx(2.0)
    assert result.overlap_mass == pytest.approx(0.25)
    assert result.residual_rms == pytest.approx(np.sqrt(6.75))
    assert result.condition_bound == pytest.approx(1.0)


def test_invalid_inputs_are_rejected_even_when_overlap_vanishes() -> None:
    for action in ([[0.0], [1.0]], [[np.nan]], [[np.inf]]):
        with pytest.raises(ValueError):
            cross_gap_from_blocks([[0.0]], action)
    for bounds in ((1.0, -2.0), (-1.0, np.inf)):
        with pytest.raises(ValueError):
            cross_gap_from_blocks([[0.0]], [[0.0]], bounds=bounds)
    for weights in ([0, 0], [-1, 2], [np.nan, 2], [1]):
        with pytest.raises(ValueError):
            cross_gap_from_blocks([[0], [0]], [[0], [0]], left_weights=weights)
    with pytest.raises(ValueError):
        cross_gap_from_blocks([[1.1]], [[2]])
    with pytest.raises(ValueError):
        cross_gap([0.0], [1.0], [0.0])
