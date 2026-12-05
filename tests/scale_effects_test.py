"""Cross-budget effects keep their seed pairing when fit and selection cancel."""

import csv
import json
from pathlib import Path
import runpy

import pytest


def test_intervention_decomposition_and_cap_shift(tmp_path: Path) -> None:
    study = Path(__file__).resolve().parents[1] / "examples/reactions/scale_effects.py"
    analyze = runpy.run_path(str(study))["analyze"]
    (tmp_path / "scale-plan.json").write_text(json.dumps({"caps": [8, 16], "seeds": [1, 2]}))
    with (
        (tmp_path / "scale-contrasts.csv").open("w", newline="") as f,
        (tmp_path / "scale-diagnostics.csv").open("w", newline="") as g,
    ):
        contrasts, states = csv.writer(f), csv.writer(g)
        contrasts.writerow(["cap", "seed", "arm", "status", "error_Eh"])
        states.writerow(["cap", "seed", "arm", "endpoint", "fit_error_Eh", "selection_error_Eh"])
        for cap in (8, 16):
            for seed in (1, 2):
                for arm in "ABCD":
                    # Fit errors cancel the signed selection error at the smaller cap in B/D.
                    transfer = arm in "BD"
                    fit = float(seed) if transfer else 0
                    selection = -float(seed) if cap == 8 else float(seed)
                    contrasts.writerow([cap, seed, arm, "ok", fit + selection])
                    states.writerow([cap, seed, arm, "HCN", 0.0, max(0.0, -selection)])
                    states.writerow([cap, seed, arm, "HNC", fit, max(0.0, selection)])
    report = analyze(tmp_path)["effects"]
    transfer = report["transfer"]
    for cap in (8, 16):
        d = transfer["effects_by_cap"][cap]
        assert d["total_MAE"] == pytest.approx(
            d["absolute_fit"] + d["absolute_selection"] + d["subtracted_cancellation"]
        )
    assert transfer["last_minus_first_cap"]["mean"] == pytest.approx(3 * 627.509474)
    assert report["union"]["last_minus_first_cap"]["paired_percentile_95"] == [0.0, 0.0]
