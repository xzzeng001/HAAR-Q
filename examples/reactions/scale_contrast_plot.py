"""Plot paired changes in endpoint energies and in absolute isomerization-energy error."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def comparisons(source: Path) -> dict[str, np.ndarray]:
    with source.open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    groups: dict[tuple[str, int], dict[int, tuple[float, float, float]]] = {}
    for row in table:
        if row["status"] != "ok":
            raise ValueError("This publication figure requires complete matched runs.")
        group = groups.setdefault((row["arm"], int(row["seed"])), {})
        cap = int(row["cap"])
        if cap in group:
            raise ValueError("Duplicate support budget for an arm and seed.")
        group[cap] = float(row["hcn_Eh"]), float(row["hnc_Eh"]), abs(float(row["error_Eh"]))
    result = {}
    for smaller, larger in [(128, 512), (512, 2048)]:
        points = []
        for group in groups.values():
            r0, p0, err0 = group[smaller]
            r1, p1, err1 = group[larger]
            points.append((min(r0 - r1, p0 - p1), err1 - err0))
        result[f"{smaller:,} → {larger:,}"] = np.asarray(points) * 627.509474
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New PNG or PDF figure.")
    args = parser.parse_args()
    values = comparisons(args.csv)
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.0), sharex=True, sharey=True, layout="constrained")
    for ax, (label, points), color in zip(axes, values.items(), ["#17716a", "#934a36"], strict=True):
        x, y = points.T
        both = x > 1e-8
        worse = y > 1e-8
        print(
            f"{label}: both endpoints lower {both.sum()}/{len(x)}, gap worse among those {(both & worse).sum()}/{both.sum()}"
        )
        ax.axhline(0, color="#929294", linewidth=0.8)
        ax.axvline(0, color="#929294", linewidth=0.8)
        ax.scatter(x, y, s=28, alpha=0.75, color=color, edgecolors="white", linewidth=0.4)
        ax.set_title(f"{label} determinants", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Change in absolute HNC−HCN error (kcal/mol)")
    fig.supxlabel("Smaller of the two endpoint energy lowerings (kcal/mol)", fontsize=10)
    with args.output.open("xb") as stream:
        fig.savefig(stream, format=args.output.suffix.lstrip("."), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
