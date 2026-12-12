"""Replay stopping checks on archived runs. All gap thresholds are in kcal/mol."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from probe_summary import KCAL_PER_EH


DATA = Path(__file__).resolve().parent / "results"


def records(name: str | Path) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checks(left: dict[str, str], right: dict[str, str]) -> dict[str, float]:
    """All scores use only the two candidate states. Smaller values pass first."""

    def change(key: str) -> float:
        return (float(right[key]) - float(left[key])) * KCAL_PER_EH

    scores = {"response": max(abs(change(key)) for key in ("in_gain_Eh", "out_gain_Eh"))}
    if "previous_Eh" in left:
        scores["drift"] = abs(change("energy_Eh") - change("previous_Eh"))
        scores["residual"] = max(float(row["full_residual_Eh"]) for row in (left, right)) * KCAL_PER_EH
    if "spin_residual" in left:
        # Scale the dimensionless spin residual by the historical doublet tolerance.
        scores["spin"] = max(float(row["spin_residual"]) for row in (left, right)) / 0.1
        scores["joint"] = max(scores["response"], scores["spin"])
    if left["restart_gain_Eh"] and right["restart_gain_Eh"]:
        scores["restart"] = abs(change("restart_gain_Eh"))
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Nonfinite diagnostic.")
    return scores


def screen(filename: str | Path, left: str, right: str) -> None:
    groups: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in records(filename):
        group = groups[row["arm"], row["seed"]]
        if row["endpoint"] in group:
            raise ValueError("Duplicate endpoint within an arm and seed.")
        group[row["endpoint"]] = row
    if filename == "probe-h3.csv":
        for row in records("h3-transfer-roots.csv"):
            for label, state in groups[row["arm"], row["seed"]].items():
                if abs(float(state["energy_Eh"]) - float(row[label + "_energy_Eh"])) > 1e-8:
                    raise ValueError("Spin and probe tables describe different states.")
                state["spin_residual"] = row[label + "_spin_residual"]

    if not groups or any(not {left, right} <= group.keys() for group in groups.values()):
        raise ValueError(f"Missing paired endpoints in {filename}.")
    pairs = [(group[left], group[right]) for _, group in sorted(groups.items())]
    predictions = [checks(a, b) for a, b in pairs]
    if any(p.keys() != predictions[0].keys() for p in predictions):
        raise ValueError("Compare the same diagnostics across every run.")
    # FCI is first used for scoring, after all acceptance decisions can be made.
    errors = [
        abs((float(b["energy_Eh"]) - float(a["energy_Eh"])) - (float(b["fci_Eh"]) - float(a["fci_Eh"]))) * KCAL_PER_EH
        for a, b in pairs
    ]
    if not all(math.isfinite(value) for value in errors):
        raise ValueError("Nonfinite gap error.")
    print(f"{filename} {right}-{left}, {len(pairs)} runs, {sum(e > 1 for e in errors)} outside tolerance")
    k = sum(p["joint"] <= 1 for p in predictions) if "joint" in predictions[0] else 0
    for name in predictions[0]:
        values = [p[name] for p in predictions]
        accepted = [i for i, value in enumerate(values) if value <= 1]
        misses = sum(errors[i] > 1 for i in accepted)
        # Ties retain the sorted (arm, seed) order. The ranking never uses the error.
        order = sorted(range(len(values)), key=values.__getitem__)
        matched = f", {sum(errors[i] > 1 for i in order[:k])} wrong at k={k}" if k else ""
        print(f"  {name}: {len(accepted)} accepted, {misses} wrong{matched}")
    if "ground_weight" in pairs[0][0]:
        bad_root = [min(float(row["ground_weight"]) for row in pair) < 0.9 for pair in pairs]
        print(
            f"  {sum(bad_root)} below 0.90 ground weight, "
            f"{sum(bad and p['joint'] <= 1 for bad, p in zip(bad_root, predictions, strict=True))} passed joint"
        )


def budget_study(plot: Path | None) -> None:
    runs = defaultdict(dict)
    for row in records("scale-contrasts.csv"):
        group = runs[row["arm"], row["seed"]]
        cap = int(row["cap"])
        if row["status"] != "ok" or cap in group:
            raise ValueError("Expected complete runs at distinct budgets.")
        group[cap] = row
    for low, high in [(128, 512), (512, 2048)]:
        stable = [
            group[high]
            for group in runs.values()
            if abs(float(group[high]["delta_Eh"]) - float(group[low]["delta_Eh"])) * KCAL_PER_EH <= 1
        ]
        misses = sum(abs(float(row["error_Eh"])) * KCAL_PER_EH > 1 for row in stable)
        print(f"{low} to {high}: {len(stable)}/{len(runs)} stable, {misses} wrong")

    example = runs["C", "2338"]
    endpoints = {
        (int(row["cap"]), row["endpoint"]): row
        for row in records("scale-diagnostics.csv")
        if row["arm"] == "C" and row["seed"] == "2338"
    }
    caps = sorted(example)
    gaps, fits, selections = [], [], []
    reference = float(example[caps[0]]["fci_Eh"]) * KCAL_PER_EH
    for cap in caps:
        a, b = endpoints[cap, "HCN"], endpoints[cap, "HNC"]
        gaps.append(float(example[cap]["delta_Eh"]) * KCAL_PER_EH)
        fits.append((float(b["fit_error_Eh"]) - float(a["fit_error_Eh"])) * KCAL_PER_EH)
        selections.append((float(b["selection_error_Eh"]) - float(a["selection_error_Eh"])) * KCAL_PER_EH)
        if not math.isclose(gaps[-1] - reference, fits[-1] + selections[-1], abs_tol=1e-6):
            raise ValueError("Endpoint errors fail to reproduce the signed gap error.")
        print(f"C/2338, {cap}: gap {gaps[-1]:.5f}, fit {fits[-1]:+.5f}, selection {selections[-1]:+.5f}")
    if plot is None:
        return
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    x = range(len(caps))
    ax.axhline(reference, color="#14685f", linestyle="--", linewidth=1.4)
    ax.text(0.02, reference + 1.9, f"FCI  {reference:.3f}", color="#14685f", fontsize=10)
    ax.scatter(x, gaps, color="#173d69", s=44, zorder=3)
    for i, value in enumerate(gaps):
        ax.text(i, value + (2.1 if i < 2 else -4.2), f"{value:.3f}", ha="center", fontsize=10)
    ax.set(xlim=(-0.38, 2.38), ylim=(-2, 40), ylabel="HNC − HCN (kcal/mol)")
    ax.set_title("a   Calculated isomerization energy", loc="left", fontsize=11, weight="bold")
    bx.axhline(0, color="#495566", linewidth=0.8)
    for shift, data, name, color in [
        (-0.17, fits, "Coefficient fit", "#346799"),
        (0.17, selections, "Selection", "#af572b"),
    ]:
        bars = bx.bar([i + shift for i in x], data, width=0.31, label=name, color=color)
        bx.bar_label(bars, fmt="%+.2f", padding=3, fontsize=9)
    bx.set(ylabel="Signed error contribution (kcal/mol)", ylim=(-28, 14))
    bx.set_title("b   Two contributions to the error", loc="left", fontsize=11, weight="bold")
    bx.legend(loc="upper left", frameon=False, fontsize=9)
    for axis in (ax, bx):
        axis.set_xticks(list(x), [f"{n:,}" for n in caps])
        axis.set_xlabel("Determinants per geometry")
        axis.spines[["right", "top"]].set_visible(False)
    with plot.open("xb") as stream:
        fig.savefig(stream, dpi=180, format=plot.suffix.lstrip("."))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Optional new PNG or PDF file. Requires Matplotlib.")
    parser.add_argument("--saddle", type=Path, help="New H3 saddle endpoint CSV to use in place of the bundled runs.")
    args = parser.parse_args()
    saddle = args.saddle.resolve() if args.saddle else DATA / "h3-saddle-probes.csv"
    budget_study(args.figure)
    for filename, left, right in [
        ("probe-hcn128.csv", "HCN", "HNC"),
        ("cbd-probes.csv", "R", "Q"),
        ("probe-h3.csv", "P", "S"),
        (saddle, "R", "TS"),
        (saddle, "P", "TS"),
    ]:
        screen(filename, left, right)
