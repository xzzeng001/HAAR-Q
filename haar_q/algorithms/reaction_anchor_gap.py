"""Estimate ground-energy differences from one small dense anchor and matrix-free targets."""

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import ao2mo, lib  # type: ignore[import-untyped]
from pyscf.fci import cistring, direct_spin1  # type: ignore[import-untyped]
import torch

from ..models.fcidump import _load_integrals
from .anchored_gap import AnchorGap, anchored_gap, restricted_difference_bounds, transported_block
from .reaction_diagnostics import _decode


class _Endpoint:
    def __init__(self, path: Path) -> None:
        (self.n, ne, ms), integrals = _load_integrals(path)
        assert integrals is not None
        self.core, self.h, eri = integrals
        self.g = ao2mo.restore(1, eri, self.n)
        self.counts = ((ne + ms) // 2, (ne - ms) // 2)
        self.h2 = direct_spin1.absorb_h1e(self.h, eri, self.n, self.counts, 0.5)
        self.links = tuple(cistring.gen_linkstr_index_trilidx(range(self.n), k) for k in self.counts)
        with path.open("rb") as fp:
            self.digest = hashlib.file_digest(fp, "sha256").hexdigest()

    def apply(self, v: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(v):
            return self.apply(v.real) + 1j * self.apply(v.imag)
        y = direct_spin1.contract_2e(self.h2, np.ascontiguousarray(v), self.n, self.counts, self.links)
        return np.asarray(y).ravel() + self.core * v


def _summary(result: AnchorGap, lower: float, upper: float) -> dict[str, Any]:
    lo, hi = max(result.lower, lower), min(result.upper, upper)
    if lo > hi:
        raise ValueError("Independent interval estimates do not intersect")
    return {
        "lower_Eh": lo,
        "upper_Eh": hi,
        "width_Eh": hi - lo,
        "midpoint_Eh": (lo + hi) / 2,
        "trial_total_Eh": result.energy,
        "variance_Eh2": result.variance,
        "excited_floor_Eh": result.excited_floor,
        "temple_used": bool(result.temple_used),
    }


def _ritz(u: np.ndarray, hu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = u.conj().T @ hu
    c = np.linalg.eigh((m + m.conj().T) * 0.5)[1][:, 0]
    return u @ c, hu @ c


def evaluate_anchor(
    anchor: Path,
    targets: list[Path],
    *,
    rank: int,
    orbital_convention: str,
    max_dimension: int = 1500,
    max_memory_mib: int = 512,
    trial_snapshot: Path | None = None,
    trial_label: str | None = None,
) -> dict[str, Any]:
    """Reuse the anchor eigensystem across targets in the same fixed orbital identification.

    An optional archived HAAR-VMC state must belong to the anchor or target
    and share the declared orbital convention. Its component outside the
    anchor block costs one additional full target action when nonzero.
    """
    if not targets or not orbital_convention.strip():
        raise ValueError("Provide targets and the common orbital labeling and phase convention")
    if (trial_snapshot is not None) != bool(trial_label):
        raise ValueError("Supply both trial_snapshot and trial_label for a neural trial")
    sector, _ = _load_integrals(anchor, headonly=True)
    if any(_load_integrals(p, headonly=True)[0] != sector for p in targets):
        raise ValueError("Anchor and targets require the same fixed electron and spin-projection sector")
    n, ne, ms = sector
    if n > 16:
        raise ValueError("The dense pair spectral calculation is limited to 16 spatial orbitals")
    na, nb = (math.comb(n, k) for k in ((ne + ms) // 2, (ne - ms) // 2))
    dim = na * nb
    if not 1 <= rank < dim:
        raise ValueError("Anchor rank must be at least one and smaller than the sector dimension")
    # Full dense anchor, eigensolver work arrays, complex trial vectors, pair
    # eigensystems and PySCF's single-threaded determinant contraction buffers.
    estimate = 8 * (12 * dim**2 + (16 * rank + 100) * dim + 30 * n**4 + 8 * (na + nb) * n**2 + 160 * (na + n * (n + 1)))
    if dim > max_dimension or estimate > max_memory_mib * 2**20:
        raise ValueError(
            f"Anchor/pair workspace exceeds limits: {n} orbitals, dimension {dim}, estimated {estimate / 2**20:.1f} MiB"
        )
    with lib.with_omp_threads(1):
        a = _Endpoint(anchor)
        matrix = np.empty((dim, dim), order="F")
        col = np.zeros(dim)
        for j in range(dim):
            col[j] = 1
            matrix[:, j] = a.apply(col)
            col[j] = 0
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
            raise ValueError("Dense anchor Hamiltonian is not symmetric")
        levels, roots = np.linalg.eigh(matrix)
        # The padding handles numerical eigensolver residuals and roundoff on these
        # small problems. It does not constitute a validated-arithmetic enclosure.
        residual = float(np.linalg.norm(matrix @ roots - roots * levels, ord="fro"))
        pad = max(1e-10, 4 * residual, 128 * dim * np.finfo(float).eps * max(1.0, np.max(np.abs(levels))))
        u = roots[:, :rank].copy()
        del matrix, roots
        neural, neural_meta = None, None
        if trial_snapshot is not None and trial_label is not None:
            snap = torch.load(trial_snapshot, map_location="cpu", mmap=True, weights_only=True)
            if (
                snap["format"] != "haar-q-reaction-snapshot-v1"
                or trial_label not in snap["endpoints"]
                or snap["orbital_convention"] != orbital_convention
                or tuple(snap["sector"][k] for k in ("norb", "nelec", "ms2")) != sector
            ):
                raise ValueError("Neural snapshot format, endpoint, sector or orbital convention differs")
            data = snap["endpoints"][trial_label]
            addr, coeff = _decode(data["basis"], data["amplitudes"], n, a.counts, nb)
            neural = np.zeros(dim, dtype=coeff.dtype)
            neural[addr] = coeff
            neural_meta = {"label": trial_label, "sha256": data["sha256"], "seed": snap["seed"], "cycle": snap["cycle"]}
        rows = []
        for target in targets:
            b = _Endpoint(target)
            lo, hi = restricted_difference_bounds(b.core - a.core, b.h - a.h, b.g - a.g, a.counts)
            bounds = (lo - pad, hi + pad)
            enclose = partial(
                anchored_gap,
                anchor_ground=(levels[0] - pad, levels[0] + pad),
                anchor_excited_lower=levels[1] - pad,
                operator_interval=bounds,
            )
            hu = np.column_stack([b.apply(v) for v in u.T])
            one = enclose(u[:, 0], hu[:, 0])
            block = transported_block(u, hu, complement_lower=levels[rank] - pad + bounds[0])
            trial, hv = _ritz(u, hu)
            result = enclose(trial, hv, block=block)
            merged = _summary(result, one.lower, one.upper)
            calls = rank
            enriched = None
            if neural is not None and neural_meta is not None:
                if neural_meta["sha256"] not in (a.digest, b.digest):
                    raise ValueError("Neural trial integral SHA-256 must match anchor or target")
                q = neural - u @ (u.T @ neural)
                q -= u @ (u.T @ q)
                norm = np.linalg.norm(q)
                enriched = merged
                if norm > 1e-10:
                    q /= norm
                    trial, hv = _ritz(np.column_stack((u, q)), np.column_stack((hu, b.apply(q))))
                    extra = enclose(trial, hv, block=block)
                    enriched = _summary(extra, merged["lower_Eh"], merged["upper_Eh"])
                    calls += 1
            rows.append(
                {
                    "path": str(target),
                    "sha256": b.digest,
                    "target_actions": calls,
                    "block_actions": rank,
                    "operator_interval_Eh": bounds,
                    "one_action_gap": _summary(one, *bounds),
                    "gap": merged,
                    "neural_gap": enriched,
                }
            )
    return {
        "format": "haar-q-anchored-gap-v1",
        "units": "Eh",
        "orbital_convention": orbital_convention,
        "numerics": "Float64 eigenvalues and integral bounds with empirical padding; no validated roundoff guarantee.",
        "anchor": {
            "path": str(anchor),
            "sha256": a.digest,
            "full_sector_dimension": dim,
            "hamiltonian_actions": dim,
            "rank": rank,
            "ground_Eh": levels[0],
            "excited_Eh": levels[1],
            "complement_floor_Eh": levels[rank] - pad,
            "eigensystem_residual_Fro_Eh": residual,
            "padding_Eh": pad,
            "estimated_workspace_MiB": estimate / 2**20,
        },
        "neural_trial": neural_meta,
        "targets": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--target", type=Path, nargs="+", action="extend", required=True)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--max-dimension", type=int, default=1500)
    parser.add_argument("--max-memory-mib", type=int, default=512)
    parser.add_argument(
        "--orbital-convention", required=True, help="Common ordering and phases; identity mapping is used."
    )
    parser.add_argument("--trial-snapshot", type=Path, help="Optional aligned HAAR-VMC reaction snapshot.")
    parser.add_argument("--trial-label", help="Saved endpoint belonging to the anchor or current target.")
    args = parser.parse_args()
    result = evaluate_anchor(
        args.anchor,
        args.target,
        rank=args.rank,
        orbital_convention=args.orbital_convention,
        max_dimension=args.max_dimension,
        max_memory_mib=args.max_memory_mib,
        trial_snapshot=args.trial_snapshot,
        trial_label=args.trial_label,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
