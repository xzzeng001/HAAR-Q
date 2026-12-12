"""Check the frozen H3 experiment's units, denominator and paired work."""

import csv
from pathlib import Path
import subprocess
import sys


def test_saddle_replay_compares_the_same_number_of_accepted_runs(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "examples/reactions/reliability.py"
    replay = subprocess.check_output([sys.executable, str(script)], cwd=tmp_path, text=True)
    forward, reverse = replay.split("TS-R, 24 runs, ")[1].split("TS-P, 24 runs, ")
    assert "drift: 20 accepted, 16 wrong, 4 wrong at k=5" in forward
    assert "residual: 2 accepted, 0 wrong, 0 wrong at k=5" in forward
    assert "joint: 5 accepted, 0 wrong, 0 wrong at k=5" in forward
    assert "response: 6 accepted, 3 wrong, 3 wrong at k=3" in reverse
    assert "joint: 3 accepted, 0 wrong, 0 wrong at k=3" in reverse


def test_published_restart_budget_and_joint_outcomes() -> None:
    source = Path(__file__).resolve().parents[1] / "examples/reactions/results/restart_cost.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64
    assert {(int(r["first_seed"]), r["arm"], r["policy"]) for r in rows} == {
        (seed, arm, policy)
        for seed in range(2450, 2474, 3)
        for arm in ("C", "D")
        for policy in ("long", "long_screened", "restart", "restart_screened")
    }
    for row in rows:
        assert [int(row[f"{name}_matvecs"]) for name in "RSP"] == [1509, 1359, 1359]
        if row["status"] == "no_eligible_state":
            assert row["missing_endpoints"] and row["pass"] == "False"
            continue
        assert row["status"] == "ok" and not row["missing_endpoints"]
        first = int(row["first_seed"])
        for g in "RSP":
            allowed = [first] if row["policy"].startswith("long") else range(first, first + 3)
            assert int(row[f"{g}_seed"]) in allowed
        roots = min(float(row[f"{g}_ground_weight"]) for g in "RSP") >= 0.90
        gap = max(abs(float(row[f"{c}_error_Eh"])) for c in ("exchange", "forward_path", "reverse_path"))
        assert (row["pass"] == "True") == (roots and gap * 627.509474 <= 1)
