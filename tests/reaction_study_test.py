"""Check the signed factorial estimands and complete-seed pairing in the study analysis."""

import csv
import json
from pathlib import Path
import runpy

import pytest


def test_paired_factorial_effects(tmp_path: Path) -> None:
    analyze = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/reactions/paired_effects.py"))[
        "summarize"
    ]
    plan = {"case": "example", "contrast_names": ["gap"], "seeds": [1, 2, 3, 4], "caps": [8, 16], "arms": list("ABCD")}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    path = tmp_path / "contrasts.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "cap", "seed", "arm", "status", "contrast", "error_Eh"])
        for cap in (8, 16):
            for run_seed in (1, 2, 3, 4):
                for arm, error in zip("ABCD", [1, -2, 4, 7], strict=True):
                    if run_seed == 4 or (cap == 16 and run_seed > 1):
                        continue
                    status = "support_underfilled" if run_seed == 3 and arm == "D" else "ok"
                    writer.writerow(["run", cap, run_seed, arm, status, "gap", error * run_seed])
    small, large = analyze(path, repeats=1000)["groups"]
    assert small["matched"] == 2
    assert small["excluded_seed_arms"][3] == {"D": "support_underfilled"}
    assert small["excluded_seed_arms"][4] == dict.fromkeys("ABCD", "missing")
    for metric, expected in (("signed_error", [0.0, 9.0, 9.0]), ("absolute_error", [3.0, 6.0, 3.0])):
        assert [e["mean_Eh"] for e in small["effects"][metric].values()] == pytest.approx(expected)
    assert small["effects"]["absolute_error"]["union"]["paired_percentile_95_Eh"] == [4.0, 8.0]
    assert small["arm_errors_on_matched_seeds"]["A"]["mae_kcal_per_mol"] == pytest.approx(1.5 * 627.509474)
    assert small["arm_errors_on_matched_seeds"]["A"]["within_1_kcal_per_mol"] == 0
    assert large["matched"] == 1
    assert large["effects"]["absolute_error"]["union"]["paired_percentile_95_Eh"] is None
    named_plan = (tmp_path / "plan.json").rename(tmp_path / "named-plan.json")
    assert analyze(path, repeats=1000, plan_file=named_plan)["groups"] == [small, large]
