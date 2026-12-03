"""Estimate paired factorial effects within one reaction, contrast and support cap."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def summarize(
    csv_file: Path, repeats: int = 10000, seed: int = 20261203, plan_file: Path | None = None
) -> dict[str, Any]:
    """Keep complete, successful A–D blocks and bootstrap matched random seeds."""
    if repeats < 2 or seed < 0:
        raise ValueError("Use at least two bootstrap replicates and a nonnegative bootstrap seed.")
    plan = json.loads((plan_file or csv_file.with_name("plan.json")).read_text(encoding="utf-8"))
    with csv_file.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    labels = plan.get("contrast_names") or sorted({r["contrast"] for r in rows if r["contrast"]})
    if not labels:
        raise ValueError("The study plan has no contrast names and its CSV contains no evaluated contrasts.")
    planned_seeds = plan["seeds"]
    planned_caps = plan["caps"]
    index: dict[tuple[int, int, str, str], tuple[str, float | None]] = {}
    for row in rows:
        cap, run_seed, arm = int(row["cap"]), int(row["seed"]), row["arm"]
        if cap not in planned_caps or run_seed not in planned_seeds or arm not in plan["arms"]:
            raise ValueError(f"CSV record outside the study plan: {row['run']}")
        status = row["status"]
        if status not in {"ok", "failed", "support_underfilled"}:
            raise ValueError(f"Unknown run status {status!r}.")
        # A process failure has one CSV row for the entire run and no evaluated contrast.
        for label in [row["contrast"]] if row["contrast"] else labels:
            key = cap, run_seed, label, arm
            if key in index or label not in labels:
                raise ValueError(f"Duplicate or unexpected contrast record {key}.")
            value = float(row["error_Eh"]) if status == "ok" else None
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Nonfinite error in {key}.")
            index[key] = status, value
    groups = []
    for cap in planned_caps:
        for label in labels:
            blocks = []
            complete = []
            exclusions: dict[int, dict[str, str]] = {}
            for run_seed in planned_seeds:
                block = [index.get((cap, run_seed, label, arm), ("missing", None)) for arm in "ABCD"]
                reasons = {arm: item[0] for arm, item in zip("ABCD", block, strict=True) if item[0] != "ok"}
                if reasons:
                    exclusions[run_seed] = reasons
                else:
                    blocks.append([value for _, value in block])
                    complete.append(run_seed)
            effects: dict[str, Any] = {}
            by_arm = {}
            if blocks:
                signed = np.asarray(blocks, dtype=np.float64)
                for arm, values in zip("ABCD", np.abs(signed.T) * 627.509474, strict=True):
                    by_arm[arm] = {
                        "mae_kcal_per_mol": float(values.mean()),
                        "within_1_kcal_per_mol": int(np.count_nonzero(values <= 1)),
                    }
                rng = np.random.default_rng(seed)
                # Each draw uses complete seed blocks across all methods and error measures.
                draws = rng.integers(len(blocks), size=(repeats, len(blocks))) if len(blocks) > 1 else None
                for measure, errors in (("signed_error", signed), ("absolute_error", np.abs(signed))):
                    a, b, c, d = errors.T
                    metrics = {
                        "transfer": (b - a + d - c) / 2,
                        "union": (c - a + d - b) / 2,
                        "interaction": d - c - b + a,
                    }
                    effects[measure] = {}
                    for name, values in metrics.items():
                        interval = (
                            np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()
                            if draws is not None
                            else None
                        )
                        effects[measure][name] = {"mean_Eh": float(values.mean()), "paired_percentile_95_Eh": interval}
            groups.append(
                {
                    "cap": cap,
                    "contrast": label,
                    "planned": len(planned_seeds),
                    "matched": len(complete),
                    "excluded": len(exclusions),
                    "matched_seeds": complete,
                    "excluded_seed_arms": exclusions,
                    "effects": effects,
                    "arm_errors_on_matched_seeds": by_arm,
                }
            )
    return {
        "case": plan.get("case") or Path(plan["input"]).stem,
        "bootstrap_seed": seed,
        "replicates": repeats,
        "units": "Eh",
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Study contrasts.csv with its sibling plan.json.")
    parser.add_argument("--plan", type=Path, help="Study plan JSON when stored separately from the CSV.")
    parser.add_argument("--output", type=Path, help="Save the JSON report to a new file; defaults to stdout.")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261203)
    args = parser.parse_args()
    report = json.dumps(summarize(args.csv, args.replicates, args.bootstrap_seed, args.plan), indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(report + "\n")


if __name__ == "__main__":
    main()
