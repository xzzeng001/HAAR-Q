"""Replay the three H3 saddle support sizes using the archived endpoint trials."""

from collections import defaultdict
import math
from statistics import mean

from reliability import KCAL_PER_EH, checks, records


def lowering(row: dict[str, str]) -> float:
    gains = [float(row[f"{mode}_gain_Eh"]) for mode in ("in", "out")]
    if not all(math.isfinite(x) and x >= 0 for x in gains):
        raise ValueError("Expected finite nonnegative Ritz gains.")
    return max(gains)


def replay(size: int, rows: list[dict[str, str]]) -> list[dict]:
    grouped = defaultdict(dict)
    for row in rows:
        key = row["arm"], int(row["seed"])
        label = row["endpoint"]
        if (
            row["case"] != "h3-saddle"
            or int(row["n_support"]) != size
            or int(row["cap"]) != (size if size < 9 else 0)
            or int(row["cycle"]) != 3
            or label in grouped[key]
        ):
            raise ValueError("Unexpected or duplicate endpoint.")
        grouped[key][label] = row

    expected = {(a, seed) for a in "CD" for seed in range(5101, 5113)}
    if set(grouped) != expected or any(set(g) != {"R", "TS", "P"} for g in grouped.values()):
        raise ValueError("Incomplete paired experiment.")
    results = []
    for left in ("R", "P"):
        pairs = [(g[left], g["TS"]) for _, g in sorted(grouped.items())]
        scores = [checks(a, b) for a, b in pairs]
        # Both the selected direction and the ordering are fixed before scoring.
        shifts = [(lowering(b) - lowering(a)) * KCAL_PER_EH for a, b in pairs]
        orders = {
            m: sorted(range(len(scores)), key=lambda i: scores[i][m])
            for m in ("drift", "residual", "response", "spin", "joint", "restart")
        }
        errors = [
            ((float(b["energy_Eh"]) - float(a["energy_Eh"])) - (float(b["fci_Eh"]) - float(a["fci_Eh"]))) * KCAL_PER_EH
            for a, b in pairs
        ]
        if not all(math.isfinite(e) for e in errors):
            raise ValueError("Nonfinite energy difference.")
        after = [e - z for e, z in zip(errors, shifts, strict=True)]
        results.append(
            dict(
                size=size,
                barrier="TS-" + left,
                n=len(pairs),
                mae=mean(map(abs, errors)),
                updated_mae=mean(map(abs, after)),
                improved=sum(abs(y) < abs(x) for x, y in zip(errors, after, strict=True)),
                hits=sum(abs(e) <= 1 for e in errors),
                updated_hits=sum(abs(e) <= 1 for e in after),
                **{m + "_misses_at_12": sum(abs(errors[i]) > 1 for i in order[:12]) for m, order in orders.items()},
            )
        )
    return results


if __name__ == "__main__":
    for k in (6, 8, 9):
        for result in replay(k, records(f"h3-saddle-k{k}.csv" if k < 9 else "h3-saddle-probes.csv")):
            print(" ".join(f"{key}={v:.5f}" if isinstance(v, float) else f"{key}={v}" for key, v in result.items()))
