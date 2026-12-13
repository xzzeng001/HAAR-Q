"""Compare selected Slater–Condon products with packed fermionic operators on CPU."""

from itertools import combinations

import numpy as np
from openfermion.config import EQ_TOLERANCE  # type: ignore[import-untyped]
import pytest
import torch

from haar_q.algorithms.spin_support import complete_spin_support
from haar_q.hamiltonian import Hamiltonian
from haar_q.models._integrals import _packed_terms
from haar_q.models._selected_spin import build_selected
from haar_q.utility.bitspack import pack_int


@pytest.mark.parametrize("scale", [1.0, EQ_TOLERANCE])
def test_random_sector_including_cancellation_thresholds(scale: float) -> None:
    n = 5
    rng = np.random.default_rng(351)
    h = rng.integers(-8, 9, (n, n)) * (scale * 0.23)
    pairs = n * (n + 1) // 2
    eri = rng.integers(-15, 16, pairs * (pairs + 1) // 2) * (scale * 0.43)
    integrals = (0.6 * scale, h + h.T, eri)
    # Include all singles, opposite- and same-spin doubles, and higher excitations.
    dets = [
        sum(1 << i for i in (*up, *down))
        for up in combinations(range(0, 2 * n, 2), 2)
        for down in combinations(range(1, 2 * n, 2), 3)
    ]
    rng.shuffle(dets)
    configs = torch.tensor([list(x.to_bytes(2, "little")) for x in dets], dtype=torch.uint8)
    matrix = build_selected(configs, integrals)
    native = Hamiltonian(_packed_terms(integrals), kind="fermi")
    vector = rng.standard_normal(len(dets)) + 1j * rng.standard_normal(len(dets))
    expected = native.apply_within(configs, torch.from_numpy(vector), configs)
    np.testing.assert_allclose(matrix @ vector, expected.numpy(), rtol=1e-12, atol=scale * 1e-12)
    np.testing.assert_allclose(matrix.diagonal(), native.diagonal_term(configs).numpy(), atol=scale * 1e-12)
    assert (matrix - matrix.T).nnz == 0


def test_spin_complete_support_spans_multiple_machine_words() -> None:
    # Embed a six-orbital native Hamiltonian in a 73-orbital basis without
    # generating millions of dummy operators. Occupied spectators cross both word boundaries.
    active = np.array([0, 31, 32, 63, 64, 72])
    n = 73
    rng = np.random.default_rng(960)
    h = rng.standard_normal((6, 6))
    h += h.T
    eri = rng.standard_normal(231)
    site, kind, coef = _packed_terms((0.7, h, eri))
    mapped = torch.tensor(active, dtype=torch.int16)[site.long() // 2] * 2 + site % 2
    native = Hamiltonian((mapped, kind, coef), kind="fermi")

    def pair_map(indices: np.ndarray) -> np.ndarray:
        i, j = np.tril_indices(len(indices))
        return indices[i] * (indices[i] + 1) // 2 + indices[j]

    pairs = n * (n + 1) // 2
    expanded = np.zeros(pairs * (pairs + 1) // 2)
    expanded[pair_map(pair_map(active))] = eri
    h1 = np.zeros((n, n))
    h1[np.ix_(active, active)] = h
    seeds = torch.zeros((2, 2 * n), dtype=torch.uint8)
    seeds[:, :100] = 1
    seeds[:, 2 * active] = 0
    seeds[:, 2 * active + 1] = 0
    seeds[0, 2 * active + np.arange(6) % 2] = 1
    seeds[1] = seeds[0]
    seeds[1, 0] = 0
    seeds[1, 144] = 1
    configs = complete_spin_support(pack_int(seeds, 1), max_rows=30)
    assert len(configs) == 26
    matrix = build_selected(configs, (0.7, h1, expanded))
    amplitudes = torch.tensor(rng.standard_normal(len(configs)), dtype=torch.complex128)
    result = native.apply_within(configs, amplitudes, configs)
    np.testing.assert_allclose(matrix @ amplitudes.numpy(), result.numpy(), rtol=1e-12, atol=1e-12)


def test_sector_checks_and_sparse_zero_case() -> None:
    integrals = (0.0, np.zeros((2, 2)), np.zeros(6))
    assert build_selected(torch.tensor([[3], [12]], dtype=torch.uint8), integrals).nnz == 0
    for invalid in ([[1], [2]], [[1], [1]], [[16]], [[0]] * 8193):
        with pytest.raises(ValueError):
            build_selected(torch.tensor(invalid, dtype=torch.uint8), integrals)


def test_fourteen_singles_exchange_block_crosses_double_substitution_batch() -> None:
    """Unit exchange on every open-shell pair yields a known high-spin eigenpair."""
    n = 73
    seed = torch.zeros((1, 2 * n), dtype=torch.uint8)
    seed[0, :100] = 1
    sites = np.arange(59, 73)
    seed[0, 2 * sites + np.arange(14) % 2] = 1
    configs = complete_spin_support(pack_int(seed, 1), max_rows=3432)
    pairs = n * (n + 1) // 2
    eri = np.zeros(pairs * (pairs + 1) // 2)
    for j, i in combinations(sites, 2):
        ij = i * (i + 1) // 2 + j
        eri[ij * (ij + 1) // 2 + ij] = 1.0
    matrix = build_selected(configs, (0.0, np.zeros((n, n)), eri))
    # Each row has 2*C(7,2) same-spin pairs and 7*7 opposite-spin swaps.
    assert matrix.nnz == 3432 * 50
    assert np.all(matrix.diagonal() == -42.0)
    assert np.all(matrix @ np.ones(3432) == -91.0)
