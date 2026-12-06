import numpy as np
import pytest

from haar_q.algorithms.anchor_leakage import anchor_leakage, nested_anchor_floors


def test_mixed_subspace_complement_and_angle() -> None:
    h = np.diag([-2.0, -1.0, 2.0, 3.0])
    theta = 0.07
    u = np.array([[np.cos(theta), 0], [0, 1], [1j * np.sin(theta), 0], [0, 0]])
    result = anchor_leakage(u, h @ u, ground_lower=-2, next_lower=2)
    actual = 2 * np.cos(theta) ** 2 - 2 * np.sin(theta) ** 2
    assert np.sin(theta) <= result.sin_upper < 0.2
    assert -2 < result.complement_lower <= actual


def test_exact_block_and_missed_low_root() -> None:
    h = np.diag([1, 2, 3, 4])
    for indices, expected, sine in [([0, 1], 3, 0), ([0, 2], 1, 1)]:
        u = np.eye(4)[:, indices]
        result = anchor_leakage(u, h @ u, ground_lower=1, next_lower=3)
        assert result.residual_norm == 0
        assert result.complement_lower == expected
        assert result.sin_upper == sine


def test_nonorthogonal_or_invalid_inputs() -> None:
    u = np.eye(3)[:, :2]
    with pytest.raises(ValueError, match="orthonormal"):
        anchor_leakage(u * 2, u, ground_lower=0, next_lower=1)
    with pytest.raises(ValueError, match="floors"):
        anchor_leakage(u, u, ground_lower=2, next_lower=1)


def test_nested_ritz_resolves_lowest_root_in_mixed_block() -> None:
    h = np.diag([-2.0, -1.0, 1.0, 2.0, 3.0])
    u = np.eye(5)[:, [0, 2, 3, 4]]
    rot = np.linalg.qr(np.random.default_rng(94).normal(size=(4, 4)))[0]
    u = u @ rot
    data = nested_anchor_floors(u, h @ u, ground_lower=-2, next_lower_by_rank={1: -1, 4: 3 - 1e-10})
    assert data[4].complement_lower == -2
    assert data[1].complement_lower == pytest.approx(-1)
