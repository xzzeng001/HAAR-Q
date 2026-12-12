"""Analyze changes in factorial MAE effects across budgets and decompose them on matched seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def analyze(directory: Path) -> dict:
    plan = json.loads((directory / "scale-plan.json").read_text(encoding="utf-8"))
    seeds, caps = plan["seeds"], plan["caps"]
    if len(seeds) < 2 or len(caps) < 2:
        raise ValueError("The scale analysis requires multiple matched seeds and caps.")
    with (directory / "scale-contrasts.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "scale-diagnostics.csv").open(newline="", encoding="utf-8") as stream:
        endpoints = list(csv.DictReader(stream))

    def key(row: dict[str, str]) -> tuple[int, int, str]:
        return int(row["cap"]), int(row["seed"]), row["arm"]

    by_run = {key(row): row for row in rows}
    by_state = {(*key(row), row["endpoint"]): row for row in endpoints}
    count = len(caps) * len(seeds) * 4
    if len(rows) != len(by_run) or len(rows) != count or len(endpoints) != len(by_state) or len(endpoints) != 2 * count:
        raise ValueError("Expected one final contrast and two scored endpoints per cell.")
    # Each of these arrays has fixed axes (cap, paired seed, study arm).
    errors = np.empty((len(caps), len(seeds), 4))
    fitting = np.empty_like(errors)
    selection = np.empty_like(errors)
    for i, cap in enumerate(caps):
        for j, seed in enumerate(seeds):
            for k, arm in enumerate("ABCD"):
                run = cap, seed, arm
                row = by_run[run]
                if row["status"] != "ok":
                    raise ValueError(f"Incomplete cell: {run}")
                product, reactant = (by_state[(*run, label)] for label in ("HNC", "HCN"))
                errors[i, j, k] = float(row["error_Eh"])
                fitting[i, j, k] = float(product["fit_error_Eh"]) - float(reactant["fit_error_Eh"])
                selection[i, j, k] = float(product["selection_error_Eh"]) - float(reactant["selection_error_Eh"])
    np.testing.assert_allclose(fitting + selection, errors, atol=1e-8, rtol=0)
    total, fit, sel = (np.abs(a) * 627.509474 for a in (errors, fitting, selection))
    cancel = fit + sel - total
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(seeds), size=(10_000, len(seeds)))
    results = {}
    for factor, weights in {"transfer": [-0.5, 0.5, -0.5, 0.5], "union": [-0.5, -0.5, 0.5, 0.5]}.items():
        per_seed = total @ weights
        shift = per_seed[-1] - per_seed[0]
        results[factor] = {
            "effects_by_cap": {
                cap: {
                    "total_MAE": float(per_seed[i].mean()),
                    "absolute_fit": float((fit[i] @ weights).mean()),
                    "absolute_selection": float((sel[i] @ weights).mean()),
                    "subtracted_cancellation": float(-(cancel[i] @ weights).mean()),
                }
                for i, cap in enumerate(caps)
            },
            "last_minus_first_cap": {
                "mean": float(shift.mean()),
                "paired_percentile_95": np.quantile(shift[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            },
        }
    return {"caps": caps, "matched_seeds": seeds, "units": "kcal/mol", "effects": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent / "results")
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
