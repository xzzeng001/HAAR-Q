"""Plot conditional ground-gap interval widths for the frozen stretch grid."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore[import-untyped]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "results" / "anchor-curve.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.data.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for ax, system, label in zip(axes, ("H3", "LiH", "BeH2"), ("H₃", "LiH", "BeH₂"), strict=True):
        for key, name, color, marker in (
            ("target_krylov5", "Five-step target Krylov", "#606873", "^"),
            ("norm4_response", "Four roots, coupling norm", "#b05a16", "s"),
            ("block4_response", "Four roots, coupling matrix", "#136486", "o"),
        ):
            series = [r for r in rows if r["system"] == system and r["method"] == key]
            ax.loglog(
                [float(r["displacement_A"]) for r in series],
                [float(r["width_kcal_mol"]) for r in series],
                label=name,
                color=color,
                marker=marker,
                markersize=5,
                markerfacecolor="none",
            )
        ax.axhline(1, linestyle=":", color="#333333", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("Bond extension (Å)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.17)
    axes[0].set_ylabel("Full energy interval width (kcal/mol)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(args.output, dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
