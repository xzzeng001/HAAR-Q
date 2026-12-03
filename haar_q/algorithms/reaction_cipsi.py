"""Deterministic Epstein–Nesbet selected CI for bounded, fixed-spin-projection reaction benchmarks."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from pyscf.fci import cistring, direct_spin1  # type: ignore[import-untyped]
import torch
import yaml  # type: ignore[import-untyped]

from ..models.fcidump import _load_integrals
from ..version import __version__
from .reaction_diagnostics import _lowest


@dataclass(frozen=True)
class CipsiSettings:
    support_cap: int
    batch_size: int = 8
    pt2_target: float | None = None
    denominator_floor: float = 1e-10
    max_dimension: int = 20_000
    max_memory_mib: int = 512
    max_matvecs: int = 10_000

    def __post_init__(self) -> None:
        for count in (self.support_cap, self.batch_size, self.max_dimension, self.max_memory_mib, self.max_matvecs):
            if type(count) is not int or count < 1:
                raise ValueError("Selected-CI counts and resource limits must be positive integers.")
        if self.pt2_target is not None and (not math.isfinite(self.pt2_target) or self.pt2_target < 0):
            raise ValueError("PT2 target must be finite and nonnegative (in Eh).")
        if not math.isfinite(self.denominator_floor) or self.denominator_floor <= 0:
            raise ValueError("The denominator floor must be finite and positive (in Eh).")


def _select(
    diagonal: np.ndarray, apply: Callable[[np.ndarray], np.ndarray], scalar: float, settings: CipsiSettings
) -> dict[str, Any]:
    """Build a nested Ritz space from the lowest diagonal occupation in PySCF address order."""
    dim = len(diagonal)
    if not np.isfinite(diagonal).all() or not math.isfinite(scalar):
        raise ValueError("Selected CI requires finite integral energies.")
    calls = 0

    def counted(vector: np.ndarray) -> np.ndarray:
        nonlocal calls
        if calls >= settings.max_matvecs:
            raise ValueError("Selected CI exceeded max_matvecs for one endpoint.")
        calls += 1
        return apply(vector)

    basis = np.array([diagonal.argmin()], dtype=np.int64)
    initial = int(basis[0])
    history: list[dict[str, Any]] = []
    scratch = np.zeros(dim)
    while True:

        def project(vector: np.ndarray) -> np.ndarray:
            scratch[basis] = vector
            return counted(scratch)[basis]

        levels, roots = _lowest(project, len(basis), 1)
        energy = float(levels[0])
        coeff = roots[:, 0]
        scratch[basis] = coeff
        hpsi = counted(scratch)
        internal = float(np.linalg.norm(hpsi[basis] - energy * coeff))
        if not np.isfinite(hpsi).all() or not math.isfinite(internal) or internal > 1e-8:
            raise ValueError("Selected-space Ritz residual exceeds 1e-8 Eh or is nonfinite.")
        available = np.ones(dim, dtype=bool)
        available[basis] = False
        external = np.flatnonzero(available)
        gaps = diagonal[external] - energy
        numerator = np.square(hpsi[external])
        intruders = gaps <= settings.denominator_floor
        safe = ~intruders
        contributions = np.zeros(len(external))
        contributions[safe] = numerator[safe] / gaps[safe]
        pt2 = None if intruders.any() else -float(np.sum(contributions))
        total = float(energy + scalar)
        reached = None if settings.pt2_target is None else pt2 is not None and abs(pt2) <= settings.pt2_target
        row = {
            "support_size": len(basis),
            "ritz_Eh": total,
            "pt2_Eh": pt2,
            "corrected_Eh": None if pt2 is None else total + pt2,
            "intruders": int(intruders.sum()),
            "external_count": len(external),
            "external_residual_norm_Eh": float(np.linalg.norm(hpsi[external])),
            "ritz_residual_norm_Eh": internal,
            "matvecs_cumulative": calls,
        }
        history.append(row)
        if not len(external):
            reason = "full_space"
            break
        if reached:
            reason = "pt2_target"
            break
        if len(basis) >= settings.support_cap:
            reason = "support_cap"
            break
        # First promote small or sign-inverted denominators, ordered by coupling.
        # Other rows are ranked by |EN contribution|. Ties prefer lower Haa then address.
        scores = np.where(intruders, numerator, contributions)
        order = np.lexsort((external, diagonal[external], -scores, safe))
        count = min(settings.batch_size, len(external), settings.support_cap - len(basis))
        added = external[order[:count]]
        row["added_addresses"] = added.tolist()
        basis = np.sort(np.concatenate((basis, added)))
    return {
        "initial_address": initial,
        "selected_addresses": basis.tolist(),
        "history": history,
        "stop_reason": reason,
        "pt2_target_met": reached,
        "support_size": len(basis),
        "matvecs": calls,
        "ritz_Eh": total,
        "pt2_Eh": pt2,
        "corrected_Eh": history[-1]["corrected_Eh"],
    }


def _endpoint(path: Path, sector: tuple[int, int, int], digest: str | None, settings: CipsiSettings) -> dict[str, Any]:
    started = perf_counter()
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest is not None and digest != actual:
        raise ValueError(f"FCIDUMP SHA-256 mismatch: {path}")
    n, nel, ms2 = sector
    counts = ((nel + ms2) // 2, (nel - ms2) // 2)
    na, nb = (math.comb(n, k) for k in counts)
    dim = na * nb
    # Includes full CI contraction buffers (~n^2 vectors) and iterative Ritz solve.
    # Native BLAS runtime overhead is platform-dependent and external to this estimate.
    estimated = 8 * ((n * n + 140) * dim + 6 * n**4 + 6 * (na + nb) * n * n)
    if n >= 64 or dim > settings.max_dimension or estimated > 2**20 * settings.max_memory_mib:
        raise ValueError(
            f"Selected-CI limits exceeded for {n} orbitals, {dim} determinants, estimated {estimated / 2**20:.1f} MiB."
        )
    _, integrals = _load_integrals(path)
    assert integrals is not None
    scalar, h1, eri = integrals
    diagonal = direct_spin1.make_hdiag(h1, eri, n, counts)
    links = tuple(cistring.gen_linkstr_index_trilidx(range(n), k) for k in counts)
    reduced = direct_spin1.absorb_h1e(h1, eri, n, counts, 0.5)

    def apply(vector: np.ndarray) -> np.ndarray:
        return np.asarray(direct_spin1.contract_2e(reduced, vector, n, counts, links)).ravel()

    result = _select(diagonal, apply, scalar, settings)
    return {
        **result,
        "fcidump": str(path),
        "sha256": actual,
        "dimension": dim,
        "estimated_bytes": estimated,
        "elapsed_seconds": perf_counter() - started,
    }


def run_study(source: Path, settings: CipsiSettings, integral_root: Path | None = None) -> dict[str, Any]:
    """Read explicit example YAML or a trusted reaction snapshot and run each endpoint independently."""
    declared_sector = None
    if source.suffix == ".pth":
        snapshot = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if snapshot.get("format") != "haar-q-reaction-snapshot-v1":
            raise ValueError("Unsupported HAAR-Q reaction snapshot format.")
        declared_sector = tuple(snapshot["sector"][field] for field in ("norb", "nelec", "ms2"))
        reaction = snapshot
        inputs = {name: item["fcidump"] for name, item in snapshot["endpoints"].items()}
        hashes = {name: item["sha256"] for name, item in snapshot["endpoints"].items()}
    else:
        reaction = yaml.safe_load(source.read_text(encoding="utf-8"))["reaction"]
        inputs = reaction["endpoints"]
        hashes = {}
    if len(inputs) < 2 or not reaction["contrasts"]:
        raise ValueError("Specify at least two endpoints and one contrast.")
    paths = {
        name: (
            integral_root / Path(str(path).replace("\\", "/")).name if integral_root else source.parent / path
        ).resolve()
        for name, path in inputs.items()
    }
    sectors = {name: _load_integrals(path, headonly=True)[0] for name, path in paths.items()}
    sector = next(iter(sectors.values()))
    if len(set(sectors.values())) != 1:
        raise ValueError(f"FCIDUMP sectors differ: {sectors}")
    if declared_sector is not None and sector != declared_sector:
        raise ValueError(f"FCIDUMP sector {sector} differs from snapshot sector {declared_sector}.")
    weights = reaction["contrasts"]
    for label, terms in weights.items():
        if (
            not terms
            or not terms.keys() <= paths.keys()
            or not all(math.isfinite(w) for w in terms.values())
            or min(terms.values()) >= 0
            or max(terms.values()) <= 0
            or abs(math.fsum(terms.values())) > 1e-14 * max(abs(w) for w in terms.values())
        ):
            raise ValueError(f"Invalid balanced contrast {label}.")
    endpoints = {name: _endpoint(path, sector, hashes.get(name), settings) for name, path in paths.items()}
    contrasts = {}
    for label, terms in weights.items():
        active = {g: w for g, w in terms.items() if w}
        contrasts[label] = {
            field: (
                None
                if any(endpoints[g][field] is None for g in active)
                else math.fsum(w * endpoints[g][field] for g, w in active.items())
            )
            for field in ("ritz_Eh", "pt2_Eh", "corrected_Eh")
        }
    return {
        "format": "haar-q-reaction-cipsi-v1",
        "version": __version__,
        "sector": dict(zip(("norb", "nelec", "ms2"), sector, strict=True)),
        "settings": asdict(settings),
        "contrast_weights": weights,
        "endpoints": endpoints,
        "contrasts": contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-i", "--input", required=True, type=Path, help="Explicit reaction YAML or .pth reaction snapshot."
    )
    parser.add_argument("--support-cap", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pt2-target", type=float, help="Stop at absolute Epstein–Nesbet PT2 <= this many Eh.")
    parser.add_argument("--denominator-floor", type=float, default=1e-10)
    parser.add_argument("--max-dimension", type=int, default=20_000)
    parser.add_argument("--max-memory-mib", type=int, default=512)
    parser.add_argument("--max-matvecs", type=int, default=10_000, help="Per endpoint.")
    parser.add_argument("--integral-root", type=Path, help="Resolve endpoint basenames in this folder.")
    parser.add_argument("--output", type=Path, help="New JSON file. Default: stdout.")
    args = vars(parser.parse_args())
    source, output, root = args.pop("input"), args.pop("output"), args.pop("integral_root")
    result = json.dumps(run_study(source, CipsiSettings(**args), root), indent=2, allow_nan=False)
    if output:
        with output.open("x", encoding="utf-8") as handle:
            handle.write(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
