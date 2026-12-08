"""Find a paired determinant reference by descending Slater diagonal energies."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from haar_q.models.fcidump import _load_integrals


def packed_pairs(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    high = np.maximum(i, j)
    return high * (high + 1) // 2 + np.minimum(i, j)


def optimize(path: Path) -> dict[str, Any]:
    """Swap occupied and empty pairs until every single pair move is stationary.

    For a binary spatial occupation vector x (each marked site holds two
    electrons), the total diagonal is Ecore + 2 h·x + xᵀ(2J-K)x. The
    fixed original orbital order determines how exact ties are resolved.
    """
    (n, electrons, ms2), integrals = _load_integrals(path)
    if ms2 != 0 or electrons % 2:
        raise ValueError("A closed-shell paired determinant requires even electron count and MS2=0.")
    assert integrals is not None
    core, h1, eri = integrals
    orbitals = np.arange(n, dtype=np.int64)
    ii = packed_pairs(orbitals, orbitals)
    ij = packed_pairs(orbitals[:, None], orbitals)
    w = 2 * eri[packed_pairs(ii[:, None], ii)] - eri[packed_pairs(ij, ij)]
    h = 2 * h1.diagonal()
    x = np.arange(n) < electrons // 2

    def energy() -> float:
        return float(h[x].sum() + w[np.ix_(x, x)].sum())

    current = initial = energy()
    swaps = []
    tolerance = 1e-10
    while x.any() and not x.all():
        occupied, empty = np.flatnonzero(x), np.flatnonzero(~x)
        gradient = h + 2 * w[:, x].sum(axis=1)
        delta = (
            gradient[empty]
            - gradient[occupied, None]
            + w.diagonal()[empty]
            + w.diagonal()[occupied, None]
            - 2 * w[np.ix_(occupied, empty)]
        )
        i, j = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[i, j] >= -tolerance:
            break
        old, new = occupied[i], empty[j]
        x[old], x[new] = False, True
        after = energy()
        if not after < current or abs(after - current - delta[i, j]) > 1e-8:
            raise RuntimeError("Pair swap failed its direct diagonal energy check.")
        current = after
        swaps.append([int(old + 1), int(new + 1)])
    return dict(
        reference_occupation="".join("2" if v else "0" for v in x),
        initial_energy_Eh=core + initial,
        diagonal_energy_Eh=core + current,
        swaps_one_based=swaps,
        electrons=electrons,
        spatial_orbitals=n,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fcidump", type=Path)
    print(json.dumps(optimize(parser.parse_args().fcidump), indent=2, allow_nan=False))
