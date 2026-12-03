"""Select endpoint wavefunctions from predeclared restarts using energy and total spin."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


def spin_residual(
    basis: torch.Tensor,
    amplitudes: torch.Tensor,
    norb: int,
    nelec: int,
    ms2: int,
    spin: float,
    max_updates: int = 10_000_000,
) -> tuple[float, float]:
    """Return <S²> and ||(S²-S(S+1))v|| for the zero-extended normalized state."""
    if (
        not math.isfinite(spin)
        or spin < abs(ms2) / 2
        or spin > min(nelec, 2 * norb - nelec) / 2
        or not (spin - abs(ms2) / 2).is_integer()
    ):
        raise ValueError("Target spin is incompatible with the fixed sector.")
    if (
        basis.dtype != torch.uint8
        or basis.ndim != 2
        or basis.shape[1] * 8 < 2 * norb
        or amplitudes.shape != (len(basis),)
        or not len(basis)
    ):
        raise ValueError("Invalid packed determinants or amplitude shape.")
    alpha_mask = ((1 << (2 * norb)) - 1) // 3
    state = {}
    for raw, value in zip(basis.cpu().numpy(), amplitudes.detach().cpu().tolist(), strict=True):
        det = int.from_bytes(raw.tobytes(), "little")
        if (
            det in state
            or det.bit_length() > 2 * norb
            or det.bit_count() != nelec
            or (det & alpha_mask).bit_count() * 2 - nelec != ms2
        ):
            raise ValueError("Snapshot contains a duplicate or out-of-sector determinant.")
        state[det] = complex(value)
    norm = math.fsum(abs(v) ** 2 for v in state.values())
    if not math.isfinite(norm) or abs(norm - 1) > 2e-5:
        raise ValueError("Expected a normalized finite wavefunction.")
    # S² = S- S+ + M(M+1). In the interleaved orbital ordering each
    # on-site spin flip joins adjacent spin orbitals, with positive Fock sign.
    raised: dict[int, complex] = {}
    updates = 0
    for det, value in state.items():
        bits = (det >> 1) & ~det & alpha_mask
        updates += bits.bit_count()
        if updates > max_updates:
            raise ValueError("Spin diagnostic exceeds max_updates.")
        while bits:
            bit = bits & -bits
            dest = det ^ (3 * bit)
            raised[dest] = raised.get(dest, 0j) + value
            bits ^= bit
    m = ms2 / 2
    expectation = m * (m + 1) + math.fsum(abs(v) ** 2 for v in raised.values()) / norm
    offset = m * (m + 1) - spin * (spin + 1)
    residual = {det: offset * value for det, value in state.items()}
    for det, value in raised.items():
        bits = det & ~(det >> 1) & alpha_mask
        updates += bits.bit_count()
        if updates > max_updates:
            raise ValueError("Spin diagnostic exceeds max_updates.")
        while bits:
            bit = bits & -bits
            dest = det ^ (3 * bit)
            residual[dest] = residual.get(dest, 0j) + value
            bits ^= bit
    return expectation, math.sqrt(math.fsum(abs(v) ** 2 for v in residual.values()) / norm)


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
