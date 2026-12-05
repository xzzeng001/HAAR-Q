"""Bound a ground-state energy difference from matched restricted integrals alone."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pyscf import ao2mo  # type: ignore[import-untyped]

from haar_q.models.fcidump import _load_integrals


def interval(a: Path, b: Path, permutation: list[int] | None = None) -> tuple[float, float]:
    """Bounds for B−A. permutation[i] is the B orbital aligned to A orbital i."""
    sector, _ = _load_integrals(a, headonly=True)
    n, electrons, ms = sector
    if _load_integrals(b, headonly=True)[0] != sector:
        raise ValueError("Both Hamiltonians must have the same fixed electron and Ms sector.")
    if n > 16:
        raise ValueError("This dense two-particle illustration supports at most 16 spatial orbitals.")
    perm = list(range(n)) if permutation is None else permutation
    if sorted(perm) != list(range(n)):
        raise ValueError("Specify each zero-based B orbital exactly once.")
    _, left = _load_integrals(a)
    _, right = _load_integrals(b)
    assert left is not None and right is not None
    core_a, h_a, g_a = left
    core_b, h_b, g_b = right
    one = np.linalg.eigvalsh(h_b[np.ix_(perm, perm)] - h_a)
    na, nb = (electrons + ms) // 2, (electrons - ms) // 2
    lower = core_b - core_a + sum(one[:na]) + sum(one[:nb])
    upper = core_b - core_a + sum(one[n - na :]) + sum(one[n - nb :])
    if electrons >= 2:
        g = ao2mo.restore(1, g_b, n)[np.ix_(perm, perm, perm, perm)] - ao2mo.restore(1, g_a, n)
        # (pq|rs) acts from |q,s> to |p,r> in the unsymmetrized spatial pair space.
        pair = np.linalg.eigvalsh(g.transpose(0, 2, 1, 3).reshape(n * n, n * n))
        lower += math.comb(electrons, 2) * pair[0]
        upper += math.comb(electrons, 2) * pair[-1]
    return float(lower), float(upper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--permutation", type=int, nargs="+", help="Zero-based B indices in A order.")
    args = parser.parse_args()
    lo, hi = interval(args.a, args.b, args.permutation)
    print(json.dumps({"lower_Eh": lo, "upper_Eh": hi, "width_Eh": hi - lo}, allow_nan=False))
