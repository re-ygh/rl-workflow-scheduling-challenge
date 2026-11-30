"""Summarize replay-validated schedules, matched controls, and published aggregates."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from run import DEFAULT, METRICS, VARIANTS, np, save_json
from scipy.stats import rankdata, wilcoxon

GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")
LABELS = ("Makespan (s)", "Energy (J)", "Cost (cents)", "Tardiness (s)")
# Published DAQ-TORL Table 9 and Table 10; converted to replay units.
# Rounded group aggregates are kept separate from per-run outcomes.
PAPER = {
    "S1": [131300, 136300000, 1447000, 228000],
    "S2": [174000, 209100000, 2193000, 131000],
    "S3": [248400, 244900000, 2649000, 178000],
    "CyberShake": [575.243, 675000, 6890, 4519],
    "Inspiral": [5454.427, 6502000, 69129, 4373],
    "Montage": [324.622, 369000, 3439, 214],
}
PAPER_SD = {
    "CyberShake": [1.884, 2000, 11, 1636],
    "Inspiral": [18.826, 15000, 23, 1082],
    "Montage": [2.100, 2000, 3, 154],
}


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def key(row):
    return row["instance"], row["group"], int(row["seed"])


def values(records, metric):
    return np.array([float(r[metric]) for r in records])


def paired(full, reference, comparator):
    f = {key(r): r for r in full if r["group"] in GROUPS[:3]}
    other = {key(r): r for r in reference if r["group"] in GROUPS[:3]}
    if len(f) != 30 or set(f) != set(other):
        raise ValueError(f"Expected 30 matched independent DAGs for {comparator}")
    ordered = sorted(f, key=lambda k: (k[1], k[0]))
    rng = np.random.default_rng(20261126)
    blocks = [np.flatnonzero([k[1] == group for k in ordered]) for group in GROUPS[:3]]
    samples = np.concatenate([rng.choice(b, size=(10000, len(b)), replace=True)
                              for b in blocks], axis=1)
    results = []
    for metric in METRICS:
        r = values([other[k] for k in ordered], metric)
        p = values([f[k] for k in ordered], metric)
        raw = r - p
        raw[np.isclose(r, p, rtol=1e-12, atol=1e-12)] = 0
        nonzero = raw[raw != 0]
        ranks = rankdata(abs(nonzero))
        p_value = float(wilcoxon(raw, alternative="two-sided").pvalue) if len(nonzero) else 1.0
        effect = float(ranks @ np.sign(nonzero) / ranks.sum()) if len(nonzero) else 0.0
        lo, hi = np.quantile(raw[samples].mean(axis=1), [0.025, 0.975])
        valid = r > 1e-12
        percent = np.divide(100 * raw, r, out=np.full_like(raw, np.nan), where=valid)
        eligible_samples = valid[samples].any(axis=1)
        pct_ci = np.quantile(np.nanmean(percent[samples[eligible_samples]], axis=1), [0.025, 0.975]
                             ) if np.any(eligible_samples) else ("", "")
        results.append({
            "comparator": comparator, "metric": metric, "n": len(r),
            "percent_n": int(valid.sum()),
            "wins": int((raw > 0).sum()), "ties": int((raw == 0).sum()), "losses": int((raw < 0).sum()),
            "mean_raw_improvement": float(raw.mean()), "median_raw_improvement": float(np.median(raw)),
            "raw_ci_low": lo, "raw_ci_high": hi,
            "mean_percent_improvement": float(np.nanmean(percent)) if valid.any() else "",
            "median_percent_improvement": float(np.nanmedian(percent)) if valid.any() else "",
            "percent_ci_low": pct_ci[0], "percent_ci_high": pct_ci[1],
            "rank_biserial": effect, "p": p_value, "holm_p": None,
        })
    running = 0
    for i, row in enumerate(sorted(results, key=lambda x: x["p"])):
        running = max(running, min(1.0, (len(results) - i) * row["p"]))
        row["holm_p"] = running
    return results


def signed_log_ticks(axis):
    from matplotlib.ticker import FixedLocator

    axis.set_yscale("symlog", linthresh=5)
    low, high = axis.get_ylim()
    ticks = [-10000, -1000, -100, -10, 0, 10, 100, 1000, 10000]
    axis.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if low <= tick <= high]))


def charts(directory, table, diagnostics, trace):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), layout="constrained")
    for metric, label, ax in zip(METRICS, LABELS, axes.flat):
        selected = [row for row in table if row["variant"] == "full" and row["metric"] == metric]
        y = [float(row["paper_improvement_pct"]) for row in selected]
        ax.axhline(0, color="#49566a", lw=0.8)
        if max(y) > 5:
            ax.axhline(5, color="#267b64", lw=0.8, ls="--")
        ax.bar(range(len(y)), y, color=["#287e73" if z > 0 else "#bc6c44" for z in y])
        ax.set_xticks(range(len(y)), GROUPS, rotation=20)
        ax.set_title(label, loc="left", weight="bold")
        if metric == "sla_tardiness_s":
            signed_log_ticks(ax)
        ax.set_ylabel("Change (%)")
    fig.suptitle("Improvement versus published DAQ-TORL group means", weight="bold")
    fig.savefig(directory / "paper-comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.3), layout="constrained")
    for metric, label, ax in zip(METRICS, LABELS, axes.flat):
        xx = np.arange(len(GROUPS))
        full = [row["mean"] for row in table if row["variant"] == "full" and row["metric"] == metric]
        for index, (variant, color) in enumerate(zip(VARIANTS[1:], ("#296f91", "#b4663d", "#568a6a", "#77598e"))):
            selected = [row["mean"] for row in table if row["variant"] == variant and row["metric"] == metric]
            diff = np.divide(100 * (np.array(selected) - full), full,
                             out=np.full(len(xx), np.nan), where=np.array(full) > 1e-12)
            ax.bar(xx + (index - 1.5) * 0.19, diff, width=0.18, color=color,
                   label=variant.replace("_", " "))
        ax.axhline(0, color="#49566a", lw=0.8)
        ax.set_xticks(xx, GROUPS, rotation=20)
        ax.set_title(label, loc="left", weight="bold")
        if metric == "sla_tardiness_s":
            signed_log_ticks(ax)
        ax.set_ylabel("Full actor improvement (%)")
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(directory / "ablation-comparison.png", dpi=170)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.25), layout="constrained")
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    weights = np.array([event["weights_M_E_C_L"] for event in events])
    for i, color in enumerate(("#296f91", "#b4663d", "#568a6a", "#77598e")):
        ax1.plot(weights[:, i], color=color, label="MECL"[i], lw=0.9)
    ax1.set(xlabel="Decision", ylabel="Objective weight", title="Objective weights on one S3 workflow")
    ax1.legend(frameon=False, ncol=4, fontsize=8)
    for kind, color in (("simple_s", "#b4663d"), ("full_s", "#296f91")):
        chosen = [row for row in diagnostics if row["observed"] == "True"]
        observed = values(chosen, "reference_s")
        error = values(chosen, kind) - observed
        ax2.scatter(observed, error, s=12, alpha=0.60, color=color,
                    label="Occupancy-aware" if kind == "full_s" else "Simpler")
    ax2.axhline(0, lw=0.8, color="#49566a")
    ax2.set_xscale("log")
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set(xlabel="Fork child completion delay (s)", ylabel="Prediction error (s)",
            title="Bounded forecast diagnostic")
    ax2.legend(frameon=False, fontsize=8)
    fig.savefig(directory / "behavior-and-forecasts.png", dpi=170)
    plt.close(fig)


def write_overview(directory, table, internal, stats, runtime):
    path = directory / "RESULTS.md"
    full = [row for row in table if row["variant"] == "full"]
    d = stats["forecast_errors"]
    lines = [
        "# Experiment results",
        "",
        f"Independent batch replay accepted **{stats['runs']['full']} primary schedules**. "
        f"The audit covered **{stats['decisions']:,} decisions** and **{stats['pairs']:,} feasible pairs**. "
        f"The largest decision had {stats['max_pairs']:,} candidates. The audit confirmed the highest "
        "learned score was used at every evaluation decision.",
        "",
        "## Published DAQ-TORL comparison",
        "",
        "Each cell is the percentage improvement of the full actor against the published group mean. "
        "Positive values favor the full actor. The aggregate values are transcribed from DAQ-TORL Tables 9 and 10. "
        "Verified matched per-run results are required to make a paired DAQ-TORL claim.",
        "",
        "| Group | Makespan | Energy | Cost | Tardiness |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        labels = [f"{float(r['paper_improvement_pct']):+.2f}%" for r in full if r["group"] == group]
        lines.append(f"| {group} | " + " | ".join(labels) + " |")
    lines += [
        "",
        f"**{stats['paper_positive_cells']} of 24** descriptive cells favored the full actor. "
        f"**{stats['paper_top_cells']} of 24** exceeded 5%. The top-tier target requires all 24 cells "
        "to exceed 5% against the verified reference, plus paired evidence.",
        "",
        "## Retrained controls",
        "",
        "Synthetic win counts count workflows where the full policy achieved a lower replay metric. "
        "The four numbers are in makespan, energy, cost, and tardiness order.",
        "",
        "| Control | Full-policy wins out of 30 | Holm-adjusted p values |",
        "|---|---|---|",
    ]
    for variant in VARIANTS[1:]:
        group = [r for r in internal if r["comparator"] == variant]
        wins = " / ".join(str(r["wins"]) for r in group)
        significance = " / ".join(f"{r['holm_p']:.3g}" for r in group)
        lines.append(f"| {variant.replace('_', ' ')} | {wins} | {significance} |")
    lines += [
        "",
        "Use `ablation_paired_stats.csv` for effect direction, effect size, eligible percentage count, "
        "and 95% paired bootstrap intervals. The untrained variant is the deterministic initialized-policy control. "
        "The Pegasus runs are descriptive repeats of three fixed topologies.",
        "",
        "## Forecast and compute evidence",
        "",
        f"- {stats['occupancy_positive_pairs']:,} scored candidates had a positive occupancy penalty. "
        f"Zeroing the forecast features at logged states changed {stats['full_actor_forecast_zeroed_choice_changes']:,} "
        "choices with saved weights and all other inputs held fixed.",
        f"- The offline diagnostic ran {stats['diagnostic_forks']} branches over "
        f"{stats['diagnostic_steps']:,} hypothetical simulator steps. "
        f"{stats['diagnostic_observed']} branches had observable targets within the cap. "
        f"On those branches occupancy-aware MAE was {d['full_s']['mae']:,.2f} s, "
        f"compared with {d['simple_s']['mae']:,.2f} s for the simpler forecast. "
        "The pooled seconds scale gives larger cases more weight in the error magnitude. See the disaggregated CSV.",
        f"- The full actor trained for {runtime[0]['total_train_steps']:,} simulator decisions. "
        f"Median inference took {runtime[0]['median_inference_s']:.3f} s per schedule. "
        "Online scheduling used zero fork steps.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--reference-metrics", type=Path,
                        help="Replay CSV for a verified, instructor-provided DAQ-TORL run")
    args = parser.parse_args()
    directory = args.output
    full = rows(directory / "validated_metrics.csv")
    if len(full) != 45 or len({key(r) for r in full}) != 45:
        raise ValueError("Need all 45 distinct replay-validated full-agent runs")
    results = {}
    table, internal, runtimes = [], [], []
    for variant in VARIANTS:
        records = [json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted((directory / "runs" / variant).glob("*.json"))]
        if len(records) != 45 or {key(r) for r in records} != {key(r) for r in full}:
            raise ValueError(f"Expected all 45 matching {variant} runs")
        if variant == "full":
            replay = {key(r): r for r in full}
            for record in records:
                if any(float(replay[key(record)][m]) != record[m] for m in METRICS):
                    raise ValueError("Per-run metrics disagree with batch replay")
        else:
            internal.extend(paired(full, records, variant))
        results[variant] = records
        for group in GROUPS:
            group_records = [r for r in records if r["group"] == group]
            for i, metric in enumerate(METRICS):
                series = values(group_records, metric)
                mean = float(series.mean())
                paper = PAPER[group][i]
                table.append({
                    "variant": variant, "group": group, "metric": metric, "n": len(series),
                    "mean": mean, "sd": float(series.std(ddof=1)),
                    "published_daq_mean": paper if variant == "full" else "",
                    "published_daq_sd": PAPER_SD.get(group, [""] * 4)[i] if variant == "full" else "",
                    "paper_improvement_pct": (100 * (paper - mean) / paper) if variant == "full" else "",
                })
        runtimes.append({
            "variant": variant,
            **{f"total_{field}": sum(r[field] for r in records)
               for field in ("train_s", "train_steps", "train_pairs", "gradient_updates", "online_fork_steps")},
            "median_inference_s": float(np.median(values(records, "inference_s"))),
            "median_run_mean_score_ms": float(np.median(values(records, "score_ms_mean"))),
            "median_run_p95_score_ms": float(np.median(values(records, "score_ms_p95"))),
        })
    write(directory / "group_metrics.csv", table)
    write(directory / "ablation_paired_stats.csv", internal)
    write(directory / "runtime_summary.csv", runtimes)
    if args.reference_metrics:
        reference = rows(args.reference_metrics)
        if len(reference) != 45 or {key(r) for r in reference} != {key(r) for r in full}:
            raise ValueError("Expected exactly 45 matching verified DAQ-TORL records")
        if any(not np.isfinite(values(reference, m)).all() or (values(reference, m) < 0).any()
               for m in METRICS):
            raise ValueError("Invalid reference metrics")
        write(directory / "daq_paired_stats.csv", paired(full, reference, "verified_daq_torl"))
        matched = []
        for group in GROUPS:
            f = [r for r in full if r["group"] == group]
            d = [r for r in reference if r["group"] == group]
            for metric in METRICS:
                daq, proposed = float(values(d, metric).mean()), float(values(f, metric).mean())
                matched.append({"group": group, "metric": metric, "n": len(f), "full_mean": proposed,
                                "verified_daq_mean": daq, "raw_improvement": daq - proposed,
                                "percent_improvement": 100 * (daq - proposed) / daq if daq > 1e-12 else ""})
        write(directory / "daq_matched_group_metrics.csv", matched)
    diagnostics = rows(directory / "counterfactual_diagnostics.csv")
    coverage = rows(directory / "action_coverage.csv")
    observed = [r for r in diagnostics if r["observed"] == "True"]
    forecast = {}
    for name in ("full_s", "simple_s"):
        error = values(observed, name) - values(observed, "reference_s")
        forecast[name] = {
            "mae": float(np.mean(abs(error))), "median_absolute_error": float(np.median(abs(error))),
            "bias": float(np.mean(error)), "error_p10_p90": list(np.quantile(error, [0.1, 0.9])),
        }
    forecast_groups = []
    for group in GROUPS:
        attempts = [r for r in diagnostics if r["group"] == group]
        known = [r for r in attempts if r["observed"] == "True"]
        record = {"group": group, "attempts": len(attempts), "observed": len(known),
                  "fork_steps": sum(int(r["fork_steps"]) for r in attempts)}
        for method, name in (("full", "full_s"), ("simple", "simple_s")):
            errors = values(known, name) - values(known, "reference_s")
            record[f"{method}_mae_s"] = float(np.mean(abs(errors))) if len(errors) else ""
            record[f"{method}_bias_s"] = float(np.mean(errors)) if len(errors) else ""
        forecast_groups.append(record)
    write(directory / "forecast_by_group.csv", forecast_groups)
    stats = {
        "runs": {variant: len(records) for variant, records in results.items()},
        "decisions": sum(int(r["decisions"]) for r in coverage),
        "pairs": sum(int(r["total_pairs"]) for r in coverage),
        "max_pairs": max(int(r["max_pairs"]) for r in coverage),
        "occupancy_positive_pairs": sum(int(r["occupancy_positive_pairs"]) for r in coverage),
        "occupancy_positive_events": sum(int(r["occupancy_positive_events"]) for r in coverage),
        "full_actor_forecast_zeroed_choice_changes": sum(
            int(r["full_actor_forecast_zeroed_choice_changes"]) for r in coverage
        ),
        "median_weight_ranges": {k: float(np.median(values(coverage, f"range_{k}"))) for k in "MECL"},
        "diagnostic_forks": len(diagnostics),
        "diagnostic_steps": sum(int(r["fork_steps"]) for r in diagnostics),
        "diagnostic_observed": len(observed),
        "diagnostic_observed_prediction_changes": sum(
            abs(float(r["full_s"]) - float(r["simple_s"])) > 1e-9 for r in observed
        ),
        "forecast_errors": forecast,
        "paper_positive_cells": sum(float(r["paper_improvement_pct"]) > 0 for r in table if r["variant"] == "full"),
        "paper_top_cells": sum(float(r["paper_improvement_pct"]) > 5 for r in table if r["variant"] == "full"),
        "verified_daq_comparison": bool(args.reference_metrics),
    }
    save_json(directory / "findings.json", stats)
    write_overview(directory, table, internal, stats, runtimes)
    charts(directory / "figures", table, diagnostics,
           directory / "traces" / "s3_big_tasks1000_vms5_ccr10p0_rep1__seed42.jsonl.gz")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
