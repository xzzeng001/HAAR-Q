"""Build a small selected-space Hamiltonian from real restricted FCIDUMP integrals."""

from array import array

import numpy as np
from openfermion.config import EQ_TOLERANCE  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
import torch


MAX_ROWS = 8192
MAX_PAIRS = 2_000_000


def _connections(dets: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return lower-triangle single and double substitutions, including fermionic signs."""
    singles = array("i")
    doubles = array("i")
    count = 0
    for i, bra in enumerate(dets):
        for j, ket in enumerate(dets[:i]):
            diff = bra ^ ket
            if diff.bit_count() > 4:
                continue
            count += 1
            if count > MAX_PAIRS:
                raise MemoryError(f"More than {MAX_PAIRS} connected determinant pairs in the selected space.")
            added, removed = bra & diff, ket & diff
            common = bra & ket
            # Bits below an operator contribute its prefix parity. XOR counts
            # spectators crossed an odd number of times, including above bit 63.
            if added.bit_count() == 1:
                parity = (common & ((added - 1) ^ (removed - 1))).bit_count() & 1
                singles.extend((i, j, added.bit_length() - 1, removed.bit_length() - 1, 1 - 2 * parity))
            else:
                q, s = added & -added, removed & -removed
                p, r = added ^ q, removed ^ s
                prefix = (p - 1) ^ (q - 1) ^ (r - 1) ^ (s - 1)
                # a†_p a†_q a_r a_s, p>q and r>s. Creating p crosses q as well.
                parity = (common & prefix).bit_count() & 1
                doubles.extend(
                    (
                        i,
                        j,
                        p.bit_length() - 1,
                        q.bit_length() - 1,
                        r.bit_length() - 1,
                        s.bit_length() - 1,
                        2 * parity - 1,
                    )
                )
    return np.frombuffer(singles, dtype=np.intc).reshape(-1, 5), np.frombuffer(doubles, dtype=np.intc).reshape(-1, 7)


def _pair(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    hi = np.maximum(i, j).astype(np.int64, copy=False)
    return hi * (hi + 1) // 2 + np.minimum(i, j)


def _two_body(eri: np.ndarray, p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray, cutoff: float) -> np.ndarray:
    """Match _integrals._term_blocks for canonical p>q, r>s in a fixed spin sector."""

    def half(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        values = 0.5 * eri[_pair(_pair(p // 2, a // 2), _pair(q // 2, b // 2))]
        return np.where(((p ^ a) & 1 == 0) & (np.abs(values) >= cutoff), values, 0.0)

    # Reproduce the three intermediate OpenFermion normal-order additions.
    direct, exchange = half(s, r), half(r, s)
    if not cutoff:
        return 2 * (direct - exchange)
    value = direct - exchange
    value[np.abs(value) < cutoff] = 0
    value -= exchange
    value[np.abs(value) < cutoff] = 0
    value += direct
    value[np.abs(value) < cutoff] = 0
    return value


def build_selected(
    configs: torch.Tensor, integrals: tuple[float, np.ndarray, np.ndarray], *, screen: bool = True
) -> csr_matrix:
    """Return H in the exact row order of unique packed fixed-(Nα,Nβ) determinants.

    Pair discovery takes quadratic time but stores only connected pairs. There
    is no full spin-orbital integral tensor or dense determinant-space matrix.
    Disable screening only to audit the raw spatial integrals offline.
    """
    core, h1, eri = integrals
    n = len(h1)
    pairs = n * (n + 1) // 2
    if not n or h1.shape != (n, n) or eri.shape != (pairs * (pairs + 1) // 2,):
        raise ValueError("Expected a square one-body matrix and eightfold-packed two-electron integrals.")
    if configs.ndim != 2 or configs.dtype != torch.uint8 or configs.size(1) != (2 * n + 7) // 8:
        raise ValueError("Expected packed uint8 rows with two spin orbitals per spatial orbital.")
    if not 1 <= len(configs) <= MAX_ROWS:
        raise ValueError(f"Provide 1 to {MAX_ROWS} determinants.")
    packed = configs.detach().cpu().numpy()
    dets = [int.from_bytes(row, "little") for row in packed]
    if len(set(dets)) != len(dets) or max(dets).bit_length() > 2 * n:
        raise ValueError("Expected unique determinant rows with zero padding.")
    occ = np.unpackbits(packed, axis=1, bitorder="little")[:, : 2 * n].astype(np.float64)
    for spin in (0, 1):
        counts = occ[:, spin::2].sum(axis=1)
        if np.any(counts != counts[0]):
            raise ValueError("Expected one fixed (Nα, Nβ) sector.")

    cutoff = EQ_TOLERANCE if screen else 0.0
    h = np.where(np.abs(h1) >= cutoff, h1, 0.0)
    # Each occupied pair contributes once. a†_p a†_q a_p a_q has sign -1.
    q, p = np.triu_indices(2 * n, k=1)
    interaction = np.zeros((2 * n, 2 * n))
    interaction[p, q] = -_two_body(eri, p, q, p, q, cutoff)
    diagonal = occ @ np.repeat(h.diagonal(), 2) + np.sum((occ @ interaction) * occ, axis=1)
    if abs(core) >= cutoff:
        diagonal += core

    singles, doubles = _connections(dets)
    values = np.empty(len(singles) + len(doubles))
    k = np.arange(2 * n)
    # A single replacement s -> p has one spectator term per common
    # occupied orbital k. Reorder a†_p a†_k a_k a_s into canonical pairs.
    for start in range(0, len(singles), 512):
        rows, _, p1, s1, sign = singles[start : start + 512].T
        a, b = p1[:, None], s1[:, None]
        coeff = _two_body(eri, np.maximum(a, k), np.minimum(a, k), np.maximum(k, b), np.minimum(k, b), cutoff)
        coeff *= np.where((a < k) ^ (k < b), -1, 1)
        coeff[(k == a) | (k == b)] = 0
        values[start : start + len(rows)] = sign * (h[p1 // 2, s1 // 2] + np.sum(coeff * occ[rows], axis=1))
    for start in range(0, len(doubles), 65536):
        _, _, p, q, r, s, sign = doubles[start : start + 65536].T
        offset = len(singles) + start
        values[offset : offset + len(sign)] = sign * _two_body(eri, p, q, r, s, cutoff)

    row = np.concatenate((singles[:, 0], doubles[:, 0]))
    col = np.concatenate((singles[:, 1], doubles[:, 1]))
    lower = csr_matrix((values, (row, col)), shape=(len(dets), len(dets)))
    matrix = lower + lower.T
    matrix.setdiag(diagonal)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix
