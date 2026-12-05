"""Check the frozen H3 experiment's units, denominator and paired work."""

import csv
from pathlib import Path


def test_published_restart_budget_and_joint_outcomes() -> None:
    source = Path(__file__).resolve().parents[1] / "examples/reactions/restart_cost.csv"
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
