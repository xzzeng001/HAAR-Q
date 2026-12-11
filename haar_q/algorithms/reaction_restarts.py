"""Select endpoint wavefunctions from predeclared restarts using energy and total spin."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from .spin_support import spin_residual as spin_residual


def select_restarts(paths: list[Path], spin: float, tolerance: float, max_updates: int) -> dict[str, Any]:
    """Take the lowest acceptable variational energy per geometry, without reference solutions."""
    if not paths or tolerance < 0 or not math.isfinite(tolerance) or max_updates <= 0:
        raise ValueError("Supply snapshots, a finite nonnegative tolerance and a positive work limit.")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Each restart snapshot must be distinct.")
    protocol = None
    selected: dict[str, dict[str, Any]] = {}
    trials = []
    for path in paths:
        snap = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if snap.get("format") != "haar-q-reaction-snapshot-v1":
            raise ValueError(f"Unsupported reaction snapshot format: {path}")
        sector = snap["sector"]
        current = (
            sector,
            snap["contrasts"],
            snap["orbital_convention"],
            snap["cycle"],
            tuple(
                snap.get(key)
                for key in ("version", "reference", "reference_checkpoint_sha256", "settings", "network", "optimizer")
            ),
            snap.get("runtime", {}).get("precision"),
            {name: data["sha256"] for name, data in snap["endpoints"].items()},
        )
        if protocol is not None and protocol != current:
            raise ValueError(
                "Restarts must compare identical integrals, sectors, contrasts, training protocols and cycles."
            )
        protocol = current
        for name, data in snap["endpoints"].items():
            energy = float(data["energy_Eh"])
            if not math.isfinite(energy):
                raise ValueError("Nonfinite variational energy in restart.")
            s2, error = spin_residual(
                data["basis"], data["amplitudes"], sector["norb"], sector["nelec"], sector["ms2"], spin, max_updates
            )
            row = {
                "endpoint": name,
                "seed": snap["seed"],
                "cycle": snap["cycle"],
                "snapshot": str(path),
                "energy_Eh": energy,
                "s2": s2,
                "spin_residual": error,
                "accepted": error <= tolerance,
            }
            trials.append(row)
            if row["accepted"] and (name not in selected or energy < selected[name]["energy_Eh"]):
                selected[name] = row
    assert protocol is not None
    missing = sorted(protocol[-1].keys() - selected.keys())
    differences = (
        {}
        if missing
        else {
            name: math.fsum(weight * selected[g]["energy_Eh"] for g, weight in coefficients.items())
            for name, coefficients in protocol[1].items()
        }
    )
    return {
        "target_spin": spin,
        "spin_tolerance": tolerance,
        "missing_endpoints": missing,
        "selected": selected,
        "differences_Eh": differences,
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--spin", required=True, type=float, help="Target total spin S, e.g. 0.5 for a doublet.")
    parser.add_argument("--spin-tolerance", required=True, type=float, help="Maximum total-spin residual.")
    parser.add_argument("--max-updates", default=10_000_000, type=int, help="Spin-flip work cap per state.")
    args = parser.parse_args()
    result = select_restarts(args.snapshots, args.spin, args.spin_tolerance, args.max_updates)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["missing_endpoints"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
