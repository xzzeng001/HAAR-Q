"""Summarize accessible trial-space lowering and the errors of the resulting energy contrasts."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


KCAL_PER_EH = 627.509474


def gain(row: dict[str, str], name: str) -> float:
    if name == "raw":
        return 0.0
    if name == "best":
        return max(float(row[key + "_gain_Eh"]) for key in ("in", "out", "peer"))
    return float(row[name + "_gain_Eh"])


def summarize(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({(r["case"], r["cap"]) for r in rows}) != 1:
        raise ValueError("Supply one nonempty reaction and support budget per input file.")
    case = rows[0]["case"]
    contrasts = {
        "h3-exchange": {"S-R": ("S", "R"), "P-R": ("P", "R"), "S-P": ("S", "P")},
        "h3-saddle": {"TS-R": ("TS", "R"), "TS-P": ("TS", "P"), "P-R": ("P", "R")},
        "hcn-hnc-valence": {"HNC-HCN": ("HNC", "HCN")},
        "cbd": {"Q-R": ("Q", "R")},
    }[case]
    groups: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        group = groups[row["arm"], row["seed"]]
        if row["endpoint"] in group:
            raise ValueError("Duplicate endpoint.")
        group[row["endpoint"]] = row
    metrics: dict[str, Any] = {}
    for label, (g, h) in contrasts.items():
        values: dict[str, list[float]] = defaultdict(list)
        for group in groups.values():
            raw = float(group[g]["energy_Eh"]) - float(group[h]["energy_Eh"])
            truth = float(group[g]["fci_Eh"]) - float(group[h]["fci_Eh"])
            for name in ("raw", "in", "out", "peer", "restart", "phase", "best"):
                if name == "restart" and not all(group[k]["restart_gain_Eh"] for k in (g, h)):
                    continue
                values[name].append(abs(raw - gain(group[g], name) + gain(group[h], name) - truth) * KCAL_PER_EH)
        metrics[label] = {
            k: {"mean_absolute_kcal": mean(v), "within_1": sum(x <= 1 for x in v), "runs": len(v)}
            for k, v in values.items()
        }
    true_large_fit = [r for r in rows if float(r["fit_error_Eh"]) * KCAL_PER_EH > 1]
    return {
        "case": case,
        "cap": int(rows[0]["cap"]),
        "endpoints": len(rows),
        "actions": dict(Counter(r["action"] for r in rows)),
        "actual_fit_above_1_kcal": len(true_large_fit),
        "certified_by_internal": sum(float(r["in_gain_Eh"]) * KCAL_PER_EH > 1 for r in rows),
        "certified_by_internal_or_peer": sum(
            max(float(r["in_gain_Eh"]), float(r["peer_gain_Eh"])) * KCAL_PER_EH > 1 for r in rows
        ),
        "certified_by_internal_or_restart": sum(
            max(float(r["in_gain_Eh"]), float(r["restart_gain_Eh"] or 0)) * KCAL_PER_EH > 1 for r in rows
        ),
        "certified_by_internal_or_scrambled_peer": sum(
            max(float(r["in_gain_Eh"]), float(r["phase_gain_Eh"])) * KCAL_PER_EH > 1 for r in rows
        ),
        "contrasts": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+")
    print(json.dumps([summarize(path) for path in parser.parse_args().tables], indent=2))
