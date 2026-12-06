"""Replay the frozen two-replica HCN/HNC and cyclobutadiene gap comparison."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from paired_study import ARMS
from probe_study import FCI_EH, read_run

from haar_q.algorithms.cross_gap import cross_gap_from_blocks, lowest_replica_ritz


CASES = {
    "hcn-hnc-valence": (("HCN", "HNC"), (512, 2048), tuple(ARMS), tuple(range(2333, 2343))),
    "cbd": (("R", "Q"), (16,), ("C",), tuple(range(2500, 2504))),
}
MASS_FLOOR = 1e-4


def summaries(case: str, roots: list[Path]) -> dict[tuple[int, str, int], Path]:
    """Require the complete frozen panel and reject mixing settings across replicas."""
    _, caps, arms, seeds = CASES[case]
    found: dict[tuple[int, str, int], Path] = {}
    for root in roots:
        for path in sorted(root.rglob("REACTION.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            s = meta["settings"]
            arm = next(key for key, pair in ARMS.items() if pair == (s["support_mode"], s["transfer"]))
            key = s["support_cap"], arm, meta["seed"]
            if key in found:
                raise ValueError(f"Duplicate study cell {key}")
            found[key] = path
    expected = {(cap, arm, seed) for cap in caps for arm in arms for seed in seeds}
    if expected != found.keys():
        raise ValueError(f"Study cells differ: missing {expected - found.keys()}, extra {found.keys() - expected}")
    return found


def contractions(case: str, paths: list[Path], integrals: Path) -> dict[str, np.ndarray]:
    (left, right), _, _, _ = CASES[case]
    runs = [read_run(case, path, integrals) for path in paths]
    meta, models, _, _ = runs[0]
    for item, _, _, _ in runs:
        if item["settings"] != meta["settings"] or item["orbital_convention"] != meta["orbital_convention"]:
            raise ValueError("Replica settings or orbital identifications differ.")
    vs, hvs, blocks = {}, {}, {}
    for side, label in (("l", left), ("r", right)):
        v = np.column_stack([states[label] for _, _, _, states in runs])
        model = models[label]
        hv = np.column_stack([model.apply(col) for col in v.T]) + model.scalar * v
        e = np.sum(v.conj() * hv, axis=0).real
        saved = [item["cycles"][-1]["energies"][label] for item, _, _, _ in runs]
        np.testing.assert_allclose(e, saved, rtol=0, atol=1e-8)
        vs[label], hvs[label] = v, hv
        blocks[side + "_gram"] = v.conj().T @ v
        blocks[side + "_h"] = v.conj().T @ hv

    # Reuse both own-endpoint Hamiltonian actions in every contraction, including Ritz.
    blocks["s"] = vs[left].conj().T @ vs[right]
    blocks["k"] = vs[left].conj().T @ hvs[right] - hvs[left].conj().T @ vs[right]
    return blocks


def compare(blocks: dict[str, np.ndarray]) -> dict[str, Any]:
    s, k = blocks["s"], blocks["k"]
    estimate = cross_gap_from_blocks(s, k, min_overlap_mass=MASS_FLOOR)
    diagonal = [
        cross_gap_from_blocks(s[i : i + 1, i : i + 1], k[i : i + 1, i : i + 1], min_overlap_mass=MASS_FLOOR)
        for i in range(2)
    ]
    el, cl = lowest_replica_ritz(blocks["l_gram"], blocks["l_h"])
    er, cr = lowest_replica_ritz(blocks["r_gram"], blocks["r_h"])
    rs = np.atleast_2d(cl.conj() @ s @ cr)
    rk = np.atleast_2d(cl.conj() @ k @ cr)
    purified = cross_gap_from_blocks(rs, rk, min_overlap_mass=MASS_FLOOR)
    diagonal_gaps = [p.gap for p in diagonal if p.gap is not None]
    return {
        "mean_variational_Eh": float(np.mean(np.diag(blocks["r_h"] - blocks["l_h"]).real)),
        "mean_single_cross_Eh": float(np.mean(diagonal_gaps)) if len(diagonal_gaps) == 2 else None,
        "all_pairs_Eh": estimate.gap,
        "ritz_Eh": er - el,
        "ritz_cross_Eh": purified.gap,
        "single_1_mass": diagonal[0].overlap_mass,
        "single_2_mass": diagonal[1].overlap_mass,
        "all_pairs_mass": estimate.overlap_mass,
        "ritz_cross_mass": purified.overlap_mass,
        "endpoint_actions": 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, nargs="+", help="Roots containing the complete checkpoint archive.")
    source.add_argument("--blocks", type=Path, help="Replay the bundled 2-by-2 contraction matrices.")
    parser.add_argument("--save-blocks", type=Path, help="New archive of sufficient statistics for exact replay.")
    parser.add_argument("--integral-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output", type=Path, required=True, help="New per-block CSV; blank estimates denote abstention."
    )
    args = parser.parse_args()
    if args.save_blocks and not args.runs:
        parser.error("--save-blocks requires --runs")
    cells = summaries(args.case, args.runs) if args.runs else {}
    archive: dict[str, Any] = {"case": args.case, "blocks": {}}
    if args.blocks:
        archive = json.loads(args.blocks.read_text(encoding="utf-8"))
        if archive["case"] != args.case:
            raise ValueError("Contractions belong to a different molecular system.")
    (left, right), caps, arms, seeds = CASES[args.case]
    rows = []
    for cap in caps:
        for arm in arms:
            for a, b in zip(seeds[::2], seeds[1::2], strict=True):
                key = f"{cap}-{arm}-{a}-{b}"
                if args.runs:
                    block = contractions(args.case, [cells[cap, arm, i] for i in (a, b)], args.integral_root)
                    archive["blocks"][key] = {k: [v.real.tolist(), v.imag.tolist()] for k, v in block.items()}
                else:
                    block = {k: np.asarray(re) + 1j * np.asarray(im) for k, (re, im) in archive["blocks"][key].items()}
                result = compare(block)
                rows.append({"case": args.case, "cap": cap, "arm": arm, "seed_1": a, "seed_2": b, **result})
    # Model-space FCI enters only after every independent prediction has been computed.
    for row in rows:
        row["fci_gap_Eh"] = FCI_EH[args.case][right] - FCI_EH[args.case][left]
    if args.save_blocks:
        with args.save_blocks.open("x", encoding="utf-8") as out:
            out.write(json.dumps(archive, separators=(",", ":"), allow_nan=False) + "\n")
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
