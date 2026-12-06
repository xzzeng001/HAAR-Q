"""Replay aligned HAAR-VMC snapshots to estimate a right-minus-left energy difference."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models.fcidump import Model, ModelConfig, _load_integrals
from .cross_gap import cross_gap_from_blocks, lowest_replica_ritz


def _state(data: dict[str, Any], sector: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    n, electrons, ms2 = sector
    basis, coeff = data["basis"], data["amplitudes"]
    if (
        basis.dtype != torch.uint8
        or basis.ndim != 2
        or basis.shape[1] != (2 * n + 7) // 8
        or coeff.shape != (len(basis),)
        or not len(basis)
        or not (coeff.is_floating_point() or coeff.is_complex())
    ):
        raise ValueError("Invalid packed determinant or amplitude layout")
    raw = basis.numpy()
    alpha = np.bitwise_count(raw & 85).sum(axis=1, dtype=np.int64)
    beta = np.bitwise_count(raw & 170).sum(axis=1, dtype=np.int64)
    if (
        np.any(alpha + beta != electrons)
        or np.any(alpha - beta != ms2)
        or (2 * n % 8 and np.any(raw[:, -1] >> (2 * n % 8)))
    ):
        raise ValueError("Snapshot determinants lie outside the declared sector")
    values = coeff.detach().to(torch.complex128)
    norm = torch.linalg.vector_norm(values)
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("Snapshot amplitudes must have a finite positive norm")
    return basis.contiguous(), (values / norm).contiguous()


def evaluate_snapshots(
    paths: list[Path],
    left: str,
    right: str,
    *,
    integral_root: Path | None = None,
    min_overlap_mass: float = 1e-4,
    device: str = "cpu",
    bounds: tuple[float, float] | None = None,
    bounds_source: str | None = None,
) -> dict[str, Any]:
    """Use one native selected-row contraction per endpoint per replica.

    Orbital identification is identity in the convention declared in the
    snapshot. Both Hamiltonians and states must already use matched orbital
    labels and phases. This offline calculation uses uniform replica weights.
    """
    if not paths or left == right:
        raise ValueError("Provide snapshots and two distinct endpoint labels")
    if (bounds is not None) != bool(bounds_source and bounds_source.strip()):
        raise ValueError("Specify both bounds and their independent source")
    snapshots = [torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in paths]
    seen: set[int] = set()
    protocol = None
    for path, snap in zip(paths, snapshots, strict=True):
        convention = snap.get("orbital_convention")
        if (
            snap.get("format") != "haar-q-reaction-snapshot-v1"
            or not isinstance(convention, str)
            or not convention.strip()
        ):
            raise ValueError(f"Unsupported snapshot or missing orbital convention at {path}")
        if left not in snap["endpoints"] or right not in snap["endpoints"]:
            raise ValueError(f"Unknown endpoint label at {path}")
        if snap["seed"] in seen:
            raise ValueError("Ensemble requires distinct seeds")
        seen.add(snap["seed"])
        current = (
            tuple(
                snap.get(k)
                for k in (
                    "sector",
                    "orbital_convention",
                    "cycle",
                    "settings",
                    "version",
                    "network",
                    "optimizer",
                    "reference",
                    "reference_checkpoint_sha256",
                )
            ),
            snap.get("runtime", {}).get("precision"),
            tuple(snap["endpoints"][name]["sha256"] for name in (left, right)),
        )
        if protocol is not None and current != protocol:
            raise ValueError("Replica integrals, sectors, orbital conventions, cycles or training settings differ")
        protocol = current

    first = snapshots[0]
    sector = (first["sector"]["norb"], first["sector"]["nelec"], first["sector"]["ms2"])
    labels = (left, right)
    integrals = []
    for name in labels:
        saved = first["endpoints"][name]
        original = saved["fcidump"]
        path = integral_root / Path(original.replace("\\", "/")).name if integral_root else Path(original)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != saved["sha256"]:
                raise ValueError(f"FCIDUMP SHA-256 mismatch at {name}")
        if _load_integrals(path, headonly=True)[0] != sector:
            raise ValueError(f"Sector differs for {name}")
        integrals.append(path)

    states = [_state(snap["endpoints"][name], sector) for name in labels for snap in snapshots]
    counts = [len(basis) for basis, _ in states]
    union, flat = torch.unique(torch.cat([basis for basis, _ in states]), dim=0, return_inverse=True)
    indices = flat.split(counts)
    r = len(paths)
    # Columns zero outside the saved supports make every contraction on this union exact.
    vectors = torch.zeros((len(union), 2 * r), dtype=torch.complex128)
    for j, (ix, (_, coeff)) in enumerate(zip(indices, states, strict=True)):
        if len(ix.unique()) != len(ix):
            raise ValueError("Duplicate determinant on the saved support")
        vectors[ix, j] = coeff
    gram = (vectors.mH @ vectors).numpy()
    target = union.to(device)
    action = np.empty((2 * r, 2 * r), dtype=np.complex128)
    for g, name in enumerate(labels):
        model = Model(ModelConfig(integrals[g], ref_energy=0.0, cache_layout="mapped"))
        for i, snap in enumerate(snapshots):
            j = g * r + i
            basis, coeff = states[j]
            hv = model.apply_within(basis.to(device), coeff.to(device), target)
            action[:, j] = (vectors.mH @ hv.cpu()).numpy()
            data = snap["endpoints"][name]
            expected = float(data["energy_Eh"])
            tol = max(1e-8, 64 * torch.finfo(data["amplitudes"].dtype).eps * max(1.0, abs(expected)))
            if not np.isfinite(expected) or abs(action[j, j] - expected) > tol:
                raise ValueError(f"Replayed energy disagrees at {name}, seed {snap['seed']}")
    s, k = gram[:r, r:], action[:r, r:] - action[r:, :r].conj().T
    fitted = cross_gap_from_blocks(s, k, min_overlap_mass=min_overlap_mass, bounds=bounds)
    el, cl = lowest_replica_ritz(gram[:r, :r], action[:r, :r])
    er, cr = lowest_replica_ritz(gram[r:, r:], action[r:, r:])
    purified = cross_gap_from_blocks(
        np.atleast_2d(cl.conj() @ s @ cr),
        np.atleast_2d(cl.conj() @ k @ cr),
        min_overlap_mass=min_overlap_mass,
        bounds=bounds,
    )
    return {
        "format": "haar-q-reaction-cross-gap-v1",
        "units": "Eh",
        "left": left,
        "right": right,
        "sha256": {name: first["endpoints"][name]["sha256"] for name in labels},
        "sector": first["sector"],
        "orbital_convention": first["orbital_convention"],
        "cycle": first["cycle"],
        "seeds": [snap["seed"] for snap in snapshots],
        "hamiltonian_actions": 2 * r,
        "union_size": len(union),
        "min_overlap_mass": min_overlap_mass,
        "bounds_source": bounds_source,
        "fit": {**asdict(fitted), "accepted": fitted.accepted},
        "variational_gap_Eh": float(np.mean(np.diag(action)[r:].real - np.diag(action)[:r].real)),
        "ritz_gap_Eh": er - el,
        "ritz_cross": {**asdict(purified), "accepted": purified.accepted},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--left", required=True, help="Initial endpoint label.")
    parser.add_argument("--right", required=True, help="Final endpoint label.")
    parser.add_argument("--integral-root", type=Path, help="Locate each FCIDUMP by its original basename.")
    parser.add_argument("--min-overlap-mass", type=float, default=1e-4)
    parser.add_argument(
        "--bounds", nargs=2, type=float, metavar=("LOW", "HIGH"), help="Independent gap enclosure in Eh."
    )
    parser.add_argument("--bounds-source", help="Record the derivation or identifier of the supplied enclosure.")
    parser.add_argument("--device", default="cpu", help="Native Hamiltonian contraction device, e.g. cpu or cuda:0.")
    args = parser.parse_args()
    report = evaluate_snapshots(
        args.snapshots,
        args.left,
        args.right,
        integral_root=args.integral_root,
        min_overlap_mass=args.min_overlap_mass,
        device=args.device,
        bounds=tuple(args.bounds) if args.bounds else None,
        bounds_source=args.bounds_source,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
