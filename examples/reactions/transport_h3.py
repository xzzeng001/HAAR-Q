"""Replay a frozen-state H3 transport test on four geometries, in hartree."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gap_enclosure import interval
import numpy as np
from prepare import hydrogen_integrals
from pyscf import gto, lib  # type: ignore[import-untyped]
from pyscf.fci import cistring, direct_spin1  # type: ignore[import-untyped]
from pyscf.tools import fcidump  # type: ignore[import-untyped]
from transport_h3_states import HERE, HOLDOUT_SEEDS, SEEDS

from haar_q.algorithms.cross_gap import cross_gap


DISPLACEMENTS = (0.0, 0.01, 0.05, 0.10)


def reflection() -> np.ndarray:
    """Signed action of the site reversal on ordered alpha/beta creation operators."""
    blocks = []
    for count in (2, 1):
        strings = list(map(int, cistring.make_strings(range(3), count)))
        block = np.zeros((3, 3))
        for col, string in enumerate(strings):
            images = [2 - p for p in range(3) if string & (1 << p)]
            parity = sum(i > j for k, i in enumerate(images) for j in images[k + 1 :]) % 2
            row = strings.index(sum(1 << j for j in images))
            block[row, col] = (-1) ** parity
        blocks.append(block)
    return np.kron(*blocks)


def matrix(path: Path) -> np.ndarray:
    """Construct a nine-determinant Hamiltonian for this small benchmark only."""
    data = fcidump.read(str(path), verbose=False)
    h2 = direct_spin1.absorb_h1e(data["H1"], data["H2"], 3, (2, 1), 0.5)
    eye = np.eye(9)
    return np.column_stack([direct_spin1.contract_2e(h2, col, 3, (2, 1)) for col in eye]) + data["ECORE"] * eye


def amplitudes(states: dict[str, Any], start: int, name: str) -> np.ndarray:
    pairs = [np.asarray(states[str(seed)][name], dtype=float) for seed in range(start, start + 5)]
    vectors = np.column_stack([z[:, 0] + 1j * z[:, 1] for z in pairs])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=0), 1, atol=1e-12, rtol=0)
    return vectors


def mean_energy(h: np.ndarray, vectors: np.ndarray) -> float:
    return float(np.vdot(vectors, h @ vectors).real / vectors.shape[1])


def restart_controls(a: np.ndarray, b: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    """Additional, post hoc restart controls with the same five trial vectors."""
    chosen = []
    optimized = []
    ranks = []
    for h, vectors in ((a, left), (b, right)):
        diagonal = np.sum(vectors.conj() * (h @ vectors), axis=0).real
        chosen.append(vectors[:, np.argmin(diagonal)])
        q, singular, _ = np.linalg.svd(vectors, full_matrices=False)
        q = q[:, singular > 1e-10 * singular[0]]
        _, eigvecs = np.linalg.eigh(q.conj().T @ h @ q)
        optimized.append(q @ eigvecs[:, 0])
        ranks.append(q.shape[1])
    delta = b - a
    out: dict[str, Any] = {"ritz_ranks": ranks}
    for label, (v, w) in (("min", chosen), ("ritz", optimized)):
        out[label + "_endpoint_gap"] = float((np.vdot(w, b @ w) - np.vdot(v, a @ v)).real)
        out[label + "_left_expectation"] = float(np.vdot(v, delta @ v).real)
        out[label + "_cross"] = cross_gap(v, w, delta @ w).gap
    return out


def block_scores(a: np.ndarray, b: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    d_right = (b - a) @ right
    full = cross_gap(left, right, d_right, min_overlap_mass=1e-4)
    diagonal = [cross_gap(v, w, dw, min_overlap_mass=1e-4) for v, w, dw in zip(left.T, right.T, d_right.T, strict=True)]
    usable = [r.gap for r in diagonal if r.gap is not None]
    return {
        "endpoint_difference": mean_energy(b, right) - mean_energy(a, left),
        "left_expectation": mean_energy(b - a, left),
        "right_expectation": mean_energy(b - a, right),
        "cross_replica": full.gap,
        "single_pair_mean_accepted": float(np.mean(usable)) if usable else None,
        "single_pair_accepted": len(usable),
        "single_pair_gaps": [r.gap for r in diagonal],
        "overlap_mass": full.overlap_mass,
        "restart_controls": restart_controls(a, b, left, right),
    }


def barrier_rows(states: dict[str, Any], a: np.ndarray) -> list[dict[str, Any]]:
    """Score the fresh states at the training path point and at the nearby archived saddle."""
    rows = []
    for label in ("s", "ts"):
        path = HERE / f"H3-{label}.FCIDUMP"
        b = matrix(path)
        blocks = [
            {
                "first_seed": start,
                **block_scores(a, b, amplitudes(states, start, "R"), amplitudes(states, start, "S")),
            }
            for start in HOLDOUT_SEEDS[::5]
        ]
        lo, hi = interval(HERE / "H3-r.FCIDUMP", path)
        gap = float(np.linalg.eigvalsh(b)[0] - np.linalg.eigvalsh(a)[0])
        if not lo - 1e-10 <= gap <= hi + 1e-10:
            raise ValueError("The FCI barrier lies outside the integral interval.")
        rows.append(
            {
                "contrast": f"{label.upper()}-R",
                "integrals": path.name,
                "ground_gap_Eh": gap,
                "integral_bounds": [lo, hi],
                "integral_midpoint": 0.5 * (lo + hi),
                "blocks": blocks,
            }
        )
    return rows


def study(archive: Path, *, holdout: bool = False) -> dict[str, Any]:
    seeds = HOLDOUT_SEEDS if holdout else SEEDS
    packet = json.loads(archive.read_text(encoding="utf-8"))
    if packet["format"] != "haar-q-frozen-h3-v1" or set(packet["states"]) != {str(seed) for seed in seeds}:
        raise ValueError("Expected all twenty documented frozen trial pairs.")
    perm = reflection()
    a = matrix(HERE / "H3-r.FCIDUMP")
    b0 = matrix(HERE / "H3-p.FCIDUMP")
    np.testing.assert_allclose(perm @ perm.T, np.eye(9), atol=1e-14, rtol=0)
    np.testing.assert_allclose(perm @ b0 @ perm.T, a, atol=1e-10, rtol=0)
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "perturbed.FCIDUMP"
        for offset in DISPLACEMENTS:
            mol = gto.M(
                atom=f"H 0 0 {-0.74 - offset}; H 0 0 0; H 0 0 4",
                basis="sto-3g",
                spin=1,
                unit="Angstrom",
                verbose=0,
            )
            h1, eri = hydrogen_integrals(mol)
            fcidump.from_integrals(
                str(path), h1, eri, 3, 3, nuc=mol.energy_nuc(), ms=1, tol=1e-14, float_format=" %.16e"
            )
            native = matrix(path)
            b = perm @ native @ perm.T
            if offset == 0.0:
                np.testing.assert_allclose(native, b0, atol=1e-10, rtol=0)
            blocks = []
            for start in seeds[::5]:
                left = amplitudes(packet["states"], start, "R")
                right = perm @ amplitudes(packet["states"], start, "P")
                blocks.append({"first_seed": start, **block_scores(a, b, left, right)})
            lo, hi = interval(HERE / "H3-r.FCIDUMP", path, [2, 1, 0])
            # The alternative midpoint uses an extra nine-dimensional Delta-H diagonalization.
            delta_spectrum = np.linalg.eigvalsh(b - a)
            # Independent FCI enters after every candidate has been evaluated.
            exact_native, _ = direct_spin1.kernel(h1, eri, 3, (2, 1), ecore=mol.energy_nuc())
            np.testing.assert_allclose(np.linalg.eigvalsh(b)[0], exact_native, atol=1e-10, rtol=0)
            gap = float(exact_native - np.linalg.eigvalsh(a)[0])
            if not lo - 1e-10 <= gap <= hi + 1e-10:
                raise ValueError("The FCI gap lies outside the aligned integral interval.")
            rows.append(
                {
                    "short_bond_offset_angstrom": offset,
                    "ground_gap_Eh": gap,
                    "integral_midpoint": 0.5 * (lo + hi),
                    "integral_bounds": [lo, hi],
                    "many_body_delta_midpoint": float(0.5 * (delta_spectrum[0] + delta_spectrum[-1])),
                    "blocks": blocks,
                }
            )
    result = {
        "units": "Eh",
        "contrast": "P(offset)-R(0)",
        "frozen_states": f"Arm C seeds {seeds[0]}-{seeds[-1]} cycle 3, four disjoint blocks of five, no retraining",
        "restart_controls": "prespecified for fresh seeds" if holdout else "post hoc controls",
        "overlap_mass_threshold": 1e-4,
        "geometry": rows,
    }
    if holdout:
        result["path_and_stationary_barrier"] = barrier_rows(packet["states"], a)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--holdout", action="store_true", help="Use the fresh-seed dataset and score both barriers.")
    parser.add_argument("--output", type=Path, help="Optional complete JSON output. Defaults to standard output.")
    args = parser.parse_args()
    lib.num_threads(1)
    archive = args.states or HERE / "results" / (
        "transport_h3_holdout_states.json" if args.holdout else "transport_h3_states.json"
    )
    output = json.dumps(study(archive, holdout=args.holdout), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
