"""Figures for the recorded replay, forecasts and training budget."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.feasibility import METRICS
from analysis.stats import csv_rows

LABELS = ("Makespan (s)", "Energy (J)", "Cost (cents)", "Tardiness (s)")
COLORS = ("#245c80", "#3b826c", "#ad6143", "#7869af")


def finish(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def outcome_plot(rows, folder):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    variants = [v for v in ("full", "current_submission", "daqtorl", "mineft") if any(r["variant"] == v for r in rows)]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    width = 0.8 / len(variants)
    for axis, key, title in zip(axs.flat, METRICS, LABELS):
        for i, method in enumerate(variants):
            data = {r["group"]: r for r in rows if r["metric"] == key and r["variant"] == method}
            labels = [g for g in groups if g in data]
            positions = [groups.index(g) + (i - (len(variants) - 1) / 2) * width for g in labels]
            axis.bar(positions, [float(data[g]["mean"]) for g in labels], width,
                     yerr=[float(data[g]["sd"] or 0) for g in labels],
                     label=method.replace("_", " "), capsize=3)
        axis.set_xticks(np.arange(len(groups)), groups, rotation=20)
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=0.25)
    axs.flat[0].legend(frameon=False, fontsize=8)
    finish(fig, folder, "physical_metrics")


def trace_plot(path, folder):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        trace = [json.loads(line) for line in file]
    fig, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
    weights = np.array([event["weights"] for event in trace])
    for i, (name, color) in enumerate(zip(LABELS, COLORS)):
        axis.plot(weights[:, i], label=name.split(" (")[0], color=color, linewidth=1)
    axis.plot([event["lambda"] for event in trace], color="#535b64", linestyle="--", label="Long-horizon mix")
    axis.set(xlabel="Decision index", ylabel="Weight", ylim=(0, 1))
    axis.legend(frameon=False, ncol=3, fontsize=8)
    finish(fig, folder, f"{path.name.split('.')[0]}_weights")


def calibration_plot(rows, folder):
    rows = [r for r in rows if r["phase"] == "all"]
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    targets = list(dict.fromkeys(row["target"] for row in rows))
    for nominal, color in [(80, COLORS[0]), (95, COLORS[2])]:
        empirical = [np.mean([float(r[f"coverage_{nominal}"]) for r in rows if r["target"] == target])
                     for target in targets]
        axis.scatter(empirical, targets, label=f"Nominal {nominal}%", color=color)
        axis.axvline(nominal / 100, color=color, alpha=0.3)
    axis.set(xlim=(0, 1.01), xlabel="Observed interval coverage")
    axis.legend(frameon=False)
    finish(fig, folder, "forecast_calibration")


def trade_off_plot(stats, budget, folder):
    points = {}
    for row in stats:
        key = (row["variant"], row["instance"], row["seed"])
        points[key] = row
    if not points:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    groups = sorted({row["group"] for row in stats})
    for group in groups:
        rows = [row for row in stats if row["group"] == group]
        axes[0].scatter([float(r["makespan_s"]) for r in rows],
                        [float(r["cost_cents"]) for r in rows], label=group, s=22, alpha=0.8)
    for variant in sorted({r["variant"] for r in budget}):
        rows = [(row, points.get((variant, row["instance"], row["seed"]))) for row in budget
                if row["variant"] == variant and row["training_wall_s"]]
        rows = [(item, outcome) for item, outcome in rows if outcome]
        if rows:
            axes[1].scatter([float(r["training_wall_s"]) for r, _ in rows],
                            [float(r["sla_tardiness_s"]) for _, r in rows], label=variant, s=24)
    axes[0].set(xlabel=LABELS[0], ylabel=LABELS[2], xscale="log", yscale="log")
    axes[1].set(xlabel="Training wall time (s)", ylabel=LABELS[3], yscale="symlog")
    for axis in axes:
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=0.2)
    finish(fig, folder, "trade_offs_and_compute")


def ablation_plot(rows, folder):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    groups = sorted({row["group"] for row in rows})
    variants = sorted({row["variant"] for row in rows})
    width = 0.8 / len(variants)
    for axis, key, title in zip(axs.flat, METRICS, LABELS):
        for i, method in enumerate(variants):
            data = {row["group"]: row for row in rows if row["metric"] == key and row["variant"] == method}
            labels = [g for g in groups if g in data]
            positions = [groups.index(g) + (i - (len(variants) - 1) / 2) * width for g in labels]
            axis.bar(positions, [float(data[g]["raw_full_reduction"]) for g in labels],
                     width, label=method.replace("_", " "))
        axis.axhline(0, color="#303842", linewidth=0.8)
        axis.set_xticks(np.arange(len(groups)), groups, rotation=20)
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=0.25)
    axs.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Outcome reduction from the full model on matched ablation inputs")
    finish(fig, folder, "matched_ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    results = folder / "results"
    out = results / "plots"
    out.mkdir(exist_ok=True)
    outcome_plot(csv_rows(results / "group_summary.csv"), out)
    trade_off_plot(csv_rows(results / "all_run_metrics.csv"), csv_rows(results / "budget.csv"), out)
    for path in sorted(folder.glob("full/evidence/*.jsonl.gz")):
        trace_plot(path, out)
    ablations = results / "ablation_comparison.csv"
    if ablations.exists():
        ablation_plot(csv_rows(ablations), out)
    forecast = results / "forecasts.csv"
    if forecast.exists():
        calibration_plot(csv_rows(forecast), out)


if __name__ == "__main__":
    main()
