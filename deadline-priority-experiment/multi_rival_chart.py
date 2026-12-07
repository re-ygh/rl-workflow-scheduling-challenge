"""Plot group-wise changes against the two archived policies."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import GROUPS, METRICS, rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    table = {(r["group"], r["metric"]): r for r in rows(args.evidence / "groups.csv")}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS, ("Makespan", "Energy", "Cost", "Task tardiness")):
        for ref, label, color in (("interval", "Previous interval actor", "#995d32"),
                                  ("exposure", "Deadline exposure actor", "#226961")):
            ax.plot(GROUPS, [float(table[g, metric]["gain_vs_" + ref]) for g in GROUPS],
                    marker="o", label=label, color=color)
        ax.axhline(0, color="#505050", linewidth=.8)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Reduction in mean (%)")
        ax.tick_params(axis="x", labelrotation=18)
        ax.spines[["top", "right"]].set_visible(False)
        if metric == "sla_tardiness_s":
            ax.set_yscale("symlog", linthresh=10)
            ax.set_ylabel("Reduction in mean (%), symlog")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Reservation-aware forecasting on the course benchmark")
    fig.savefig(args.evidence / "official_comparison.png", dpi=160)


if __name__ == "__main__":
    main()

