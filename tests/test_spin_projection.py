from itertools import combinations

import numpy as np
import pytest
import torch

from haar_q.networks.spin_projection import SpinProjector


def basis(sites: int, a: int, b: int) -> list[int]:
    return [
        sum(1 << (2 * p) for p in alpha) + sum(1 << (2 * p + 1) for p in beta)
        for alpha in combinations(range(sites), a)
        for beta in combinations(range(sites), b)
    ]


@pytest.mark.parametrize(
    "sites,a,b,s2",
    [(3, 2, 1, 1), (3, 1, 2, 3), (3, 1, 1, 0), (3, 1, 1, 2), (4, 2, 2, 0), (4, 2, 2, 2), (4, 2, 2, 4)],
)
def test_quadrature_matches_many_body_spin_projector(sites: int, a: int, b: int, s2: int) -> None:
    """Check every determinant against a separately constructed fixed-M S² spectral projection."""
    strings = basis(sites, a, b)
    raised = {det: i for i, det in enumerate(basis(sites, a + 1, b - 1))}
    plus = np.zeros((len(raised), len(strings)))
    occ = np.array([[(x >> k) & 1 for k in range(2 * sites)] for x in strings], dtype=np.uint8)
    rng = np.random.default_rng(134)
    # Complex orbitals vary with spatial occupancy while spin partners share them.
    orbital = rng.normal(size=(sites, a + b)) + 1j * rng.normal(size=(sites, a + b))
    charges = occ[:, ::2] + occ[:, 1::2]
    matrices = orbital[None] + 0.37 * charges[:, :, None]
    raw = np.empty(len(strings), dtype=complex)
    for j, det in enumerate(strings):
        for i in range(sites):
            if (det >> (2 * i)) & 3 == 2:
                plus[raised[det ^ (3 << (2 * i))], j] = 1
        rows = occ[j].nonzero()[0]
        raw[j] = np.linalg.det(matrices[j, rows // 2, :] * ((rows % 2)[:, None] == (np.arange(a + b) >= a)))
    m = (a - b) / 2
    total = plus.T @ plus + m * (m + 1) * np.eye(len(strings))
    eig, vectors = np.linalg.eigh(total)
    target = s2 * (s2 + 2) / 4
    picked = vectors[:, np.isclose(eig, target)]
    expected = picked @ (picked.T @ raw)
    actual = SpinProjector(a, b, s2)(torch.from_numpy(matrices), torch.from_numpy(occ)).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-12)
    np.testing.assert_allclose(total @ actual, target * actual, atol=2e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_autograd_at_zero_slater_amplitude(dtype: torch.dtype) -> None:
    orbital = torch.tensor([[[0, 0.7], [0, 0.9]], [[1, 0], [-0.2, 0.4]]], dtype=dtype)
    if orbital.is_complex():
        orbital[0, :, 1] += 0.3j
        orbital[1, 0, 0] -= 0.2j
    orbital.requires_grad_()
    occ = torch.tensor([[1, 0, 0, 1], [1, 0, 0, 1]], dtype=torch.bool)
    projector = SpinProjector(1, 1, 0)
    assert torch.autograd.gradcheck(lambda x: projector(x, occ), (orbital,))
    assert torch.autograd.grad(projector(orbital, occ).real.sum(), orbital)[0][0].abs().sum() > 0


def test_pcluster_sized_hole_sector_projection_on_two_open_sites() -> None:
    """CAS(114e,73o) leaves 32 holes; use a complete two-spin pattern as an algebraic check."""
    generator = torch.Generator().manual_seed(21)
    orbitals = torch.randn((1, 73, 32), dtype=torch.float64, generator=generator).expand(2, -1, -1)
    occ = torch.zeros((2, 146), dtype=torch.uint8)
    occ[:, :30] = 1
    occ[0, [30, 33]] = 1
    occ[1, [31, 32]] = 1
    projector = SpinProjector(16, 16, 0)
    assert projector.quadrature.shape[0] == 9
    assert projector.node_count(2) == 1
    result = projector(orbitals, occ)
    assert result.abs().max() > 0
    assert (result / result.abs().max()).sum().abs() < 1e-11


def test_wrong_sector_rows_vacuum_and_polarized_limit() -> None:
    values = torch.eye(2, dtype=torch.float64).repeat(2, 1, 1)
    occ = torch.tensor([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=torch.uint8)
    assert SpinProjector(2, 0, 2)(values, occ).tolist() == [1.0, 0.0]
    assert SpinProjector(0, 0, 0)(values[:, :, :0], occ * 0).tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="capacity"):
        SpinProjector(2, 2, 2)(torch.zeros(1, 2, 4), occ[:1])
    with pytest.raises(ValueError, match="physical"):
        SpinProjector(2, 1, 0)
    with pytest.raises(ValueError, match="finite orbitals"):
        SpinProjector(2, 0, 2)(values * float("nan"), occ)
    with pytest.raises(ValueError, match="binary"):
        SpinProjector(2, 0, 2)(values, occ * 2)


def test_batch_seniority_rule_preserves_coefficients_and_gradients() -> None:
    generator = torch.Generator().manual_seed(821)
    orbitals = torch.randn((3, 5, 4), dtype=torch.float64, generator=generator, requires_grad=True)
    occ = torch.zeros((3, 10), dtype=torch.uint8)
    occ[0, [0, 1, 2, 3]] = 1  # Two doubly occupied sites.
    occ[1, [0, 1, 2, 5]] = 1  # Two unpaired spins.
    occ[2, [0, 2, 5, 7]] = 1  # Four unpaired spins.
    for spin in (0, 2, 4):
        projector = SpinProjector(2, 2, spin)
        batch = projector(orbitals, occ)
        individual = torch.cat([projector(orbitals[i : i + 1], occ[i : i + 1]) for i in range(3)])
        torch.testing.assert_close(batch, individual, rtol=1e-12, atol=1e-12)
        db = torch.autograd.grad(batch.sum(), orbitals)[0]
        di = torch.autograd.grad(individual.sum(), orbitals)[0]
        torch.testing.assert_close(db, di, rtol=1e-12, atol=1e-12)
        if spin > 0:
            assert batch[0] == 0 and db[0].abs().sum() == 0
        assert projector(orbitals[:0], occ[:0]).shape == (0,)
