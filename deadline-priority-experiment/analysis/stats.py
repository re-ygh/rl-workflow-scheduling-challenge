"""Reporting for replayed runs, paired synthetic blocks, and forecast calibration."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import stats

from analysis.feasibility import METRICS, PAPER
from rlsched.model import FUTURE_TARGETS


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row["instance"], int(row["seed"])


def gain(reference, value):
    return 100 * (reference - value) / reference if reference > 1e-9 else None


def load_runs(root, plan):
    rows = []
    for path in sorted(root.glob("*/logs/*.result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if key(row) not in plan:
            continue
        row["group"] = plan[key(row)]
        rows.append(row)
    return rows


def group_table(grouped, paper, floors):
    output = []
    full = grouped.get("full", {})
    daq = grouped.get("daqtorl", {})
    mineft = grouped.get("mineft", {})
    archive = grouped.get("current_submission", {})
    for (group, metric), (value, deviation, count) in full.items():
        row = {"group": group, "metric": metric, "full_mean": value, "full_sd": deviation, "runs": count,
               "expected_runs": 10 if group in ("S1", "S2", "S3") else 5}
        cell = group, metric
        paper_mean = paper[group][metric]
        row.update(paper=paper_mean, paper_gain_pct=gain(paper_mean, value),
                   paper_5pct_bound=floors.get(cell, "unknown"))
        for label, other in [("daqtorl", daq), ("mineft", mineft), ("current", archive)]:
            if cell in other and count == other[cell][2]:
                reference = other[cell][0]
                row[f"{label}_mean"] = reference
                row[f"{label}_gain_pct"] = gain(reference, value)
                row[f"{label}_raw_reduction"] = reference - value
        row["over_5pct_vs_paper"] = row["paper_gain_pct"] is not None and row["paper_gain_pct"] > 5
        row["comparison_scope"] = "all expected runs" if count == row["expected_runs"] else "partial cohort"
        output.append(row)
    return output


def paired(rows, comparator, rng):
    full = {key(row): row for row in rows if row["variant"] == "full" and row["group"] in ("S1", "S2", "S3")}
    baseline = {key(row): row for row in rows if row["variant"] == comparator}
    matched = sorted(full.keys() & baseline.keys())
    if not matched:
        return []
    output = []
    for metric in METRICS:
        student = np.array([full[k][metric] for k in matched], dtype=float)
        control = np.array([baseline[k][metric] for k in matched], dtype=float)
        raw = control - student
        nonzero = np.abs(raw) > 1e-9
        positive_reference = control > 1e-9
        comparisons = 100 * raw[positive_reference] / control[positive_reference]
        intervals = rng.choice(raw, (10_000, len(raw)), replace=True).mean(axis=1)
        low, high = np.quantile(intervals, (0.025, 0.975))
        if nonzero.any():
            ranks = stats.rankdata(abs(raw[nonzero]))
            rank_biserial = (ranks * np.sign(raw[nonzero])).sum() / ranks.sum()
            p = stats.wilcoxon(np.where(nonzero, raw, 0)).pvalue
        else:
            rank_biserial, p = 0.0, 1.0
        effect = raw.mean() / raw.std(ddof=1) if len(raw) > 1 and raw.std(ddof=1) else None
        row = {"comparator": comparator, "metric": metric, "pairs": len(matched),
               "mean_raw_reduction": raw.mean(), "raw_ci_low": low, "raw_ci_high": high,
               "percent_pairs": len(comparisons), "mean_pct": comparisons.mean() if len(comparisons) else None,
               "median_pct": np.median(comparisons) if len(comparisons) else None, "p": p,
               "rank_biserial": rank_biserial, "cohens_dz": effect}
        if len(comparisons):
            interval = rng.choice(comparisons, (10_000, len(comparisons)), replace=True).mean(axis=1)
            row["pct_ci_low"], row["pct_ci_high"] = np.quantile(interval, (0.025, 0.975))
        output.append(row)
    previous = 0.0
    for i, index in enumerate(sorted(range(len(output)), key=lambda index: output[index]["p"])):
        row = output[index]
        previous = min(1.0, max(previous, (4 - i) * row["p"]))
        row["holm_p"] = previous
        row["significant_improvement"] = len(matched) == 30 and previous < 0.05 and row["raw_ci_low"] > 0
    return output


def ablation_comparison(rows):
    full = {key(row): row for row in rows if row["variant"] == "full"}
    controls = sorted({row["variant"] for row in rows if row["variant"].startswith("no_")
                       or row["variant"] in ("fixed_preferences", "untrained")})
    for variant in controls:
        control = {key(row): row for row in rows if row["variant"] == variant}
        matched = sorted(full.keys() & control.keys())
        groups = sorted({full[item]["group"] for item in matched})
        for group in groups:
            samples = [item for item in matched if full[item]["group"] == group]
            for metric in METRICS:
                primary = [float(full[k][metric]) for k in samples]
                ablation = [float(control[k][metric]) for k in samples]
                yield {"variant": variant, "group": group, "metric": metric, "matched_runs": len(samples),
                       "full_mean": mean(primary), "full_sd": stdev(primary) if len(samples) > 1 else None,
                       "ablation_mean": mean(ablation), "ablation_sd": stdev(ablation) if len(samples) > 1 else None,
                       "raw_full_reduction": mean(ablation) - mean(primary),
                       "full_gain_pct": gain(mean(ablation), mean(primary))}


def instance_table(rows):
    primary = [row for row in rows if row["variant"] == "full"]
    for instance in sorted({row["instance"] for row in primary}):
        repeated = [row for row in primary if row["instance"] == instance]
        record = {"instance": instance, "group": repeated[0]["group"], "seeds": len(repeated)}
        for metric in METRICS:
            values = [float(row[metric]) for row in repeated]
            record[f"{metric}_mean"] = mean(values)
            record[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        yield record


def forecast_stats(path):
    bins = {phase: [] for phase in ("all", "early", "middle", "late")}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["held_out_target"]:
                phase = ("early", "middle", "late")[min(2, int(item["progress"] * 3))]
                bins[phase].append(item)
                bins["all"].append(item)
    for phase, rows in bins.items():
        if not rows:
            continue
        target = np.array([item["target"] for item in rows])
        forecast = np.array([item["mean"] for item in rows])
        scale = np.exp(0.5 * np.array([item["logvar"] for item in rows]))
        residual = np.abs(target - forecast)
        for column, name in enumerate(FUTURE_TARGETS):
            real, estimate = target[:, column], forecast[:, column]
            error = residual[:, column]
            denominator = ((real - real.mean()) ** 2).sum()
            correlation = (stats.spearmanr(real, estimate).statistic
                           if len(real) > 1 and np.ptp(real) > 0 and np.ptp(estimate) > 0 else None)
            yield {"run": path.name.split(".")[0], "phase": phase, "target": name, "samples": len(rows),
                   "mae": error.mean(), "rmse": np.sqrt(np.mean(error ** 2)), "spearman": correlation,
                   "r2": 1 - (error ** 2).sum() / denominator if denominator else None,
                   "coverage_80": np.mean(error <= 1.281551566 * scale[:, column]),
                   "coverage_95": np.mean(error <= 1.959963985 * scale[:, column])}


def trace_stats(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        data = [json.loads(line) for line in file]
    weights = np.array([row["weights"] for row in data])
    mixing = np.array([row["lambda"] for row in data])
    delta = [abs(max(r[2] for r in row["scores"]) - row["score_without_future"]) for row in data]
    return {"run": path.name.split(".")[0], "decisions": len(data),
            **{f"sd_{k}": weights[:, i].std() for i, k in enumerate(METRICS)},
            "all_weights_sd_ge_0p03": bool((weights.std(axis=0) >= 0.03).all()),
            "lambda_sd": mixing.std(), "mean_abs_selected_forecast_correction": mean(delta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from benchmark.batch_validate import evaluation_plan
    plan = {(path.stem, seed): group for path, group, seed, _ in evaluation_plan("data")}
    inputs = [args.run, *args.also]
    rows = [row for item in inputs for row in load_runs(item, plan)]
    identity = [(row["variant"], key(row)) for row in rows]
    if len(set(identity)) != len(identity):
        parser.error("The inputs contain duplicate variants for the same instance and seed")
    if not rows:
        parser.error("No completed runs found")
    full_keys = {key(row) for row in rows if row["variant"] == "full"}
    archive = csv_rows(Path("pressure-results/validated_metrics.csv"))
    rows.extend({"variant": "current_submission", **row} for row in archive if key(row) in full_keys)
    full_sets = {}
    for row in rows:
        if row["variant"] == "full":
            full_sets.setdefault(row["group"], set()).add(key(row))
    paper = {row["group"]: {metric: float(row[metric]) for metric in METRICS} for row in csv_rows(PAPER)}
    floors = {(row["group"], row["metric"]): row["verdict"]
              for row in csv_rows(Path("local-runs/eacr/feasibility.csv"))}
    variants = sorted({row["variant"] for row in rows})
    grouped = {}
    for variant in variants:
        grouped[variant] = {}
        for group in paper:
            group_rows = [row for row in rows if row["variant"] == variant and row["group"] == group]
            for metric in METRICS:
                values = [float(row[metric]) for row in group_rows]
                if values:
                    grouped[variant][group, metric] = mean(values), stdev(values) if len(values) > 1 else None, len(values)
    rng = np.random.default_rng(42)
    out = args.output or args.run / "results"
    out.mkdir(exist_ok=True, parents=True)
    physical = [{k: row[k] for k in ("instance", "seed", "variant", "group", *METRICS)} for row in rows]
    write_csv(out / "per_run_metrics.csv", [row for row in physical if row["variant"] == "full"])
    write_csv(out / "all_run_metrics.csv", physical)
    write_csv(out / "per_instance_table.csv", list(instance_table(rows)))
    write_csv(out / "ablation_comparison.csv", list(ablation_comparison(rows)))
    write_csv(out / "budget.csv", [
        dict(instance=row["instance"], seed=row["seed"], variant=row["variant"], **row["budget"],
             **{field: row.get(field) for field in ("training_wall_s", "inference_wall_s", "latency_mean_s",
                                                  "latency_p95_s", "parameters", "platform", "torch", "numpy")})
        for row in rows if "budget" in row])
    write_csv(out / "group_summary.csv", [
        dict(variant=variant, group=group, metric=metric, mean=values[0], sd=values[1], runs=values[2])
        for variant, groups in grouped.items() for (group, metric), values in groups.items()])
    matched_groups = {}
    for variant, groups in grouped.items():
        matched_groups[variant] = {cell: values for cell, values in groups.items()
                                   if {key(r) for r in rows if r["variant"] == variant and r["group"] == cell[0]}
                                   == full_sets.get(cell[0])}
    comparisons = group_table(matched_groups, paper, floors)
    write_csv(out / "group_comparisons.csv", comparisons)
    if len(comparisons) == 24 and all(row["comparison_scope"] == "all expected runs" for row in comparisons):
        write_csv(out / "24_cell_table.csv", comparisons)
    write_csv(out / "stats_synthetic.csv", [
        result for variant in variants if variant != "full" for result in paired(rows, variant, rng)])
    evidence = []
    forecasts = []
    for item in inputs:
        results = {p.name for p in (item / "full" / "logs").glob("*.result.json")}
        for path in sorted(item.glob("full/logs/*.forecasts.jsonl.gz")):
            if path.name.replace(".forecasts.jsonl.gz", ".result.json") in results:
                forecasts.extend(forecast_stats(path))
        for path in sorted(item.glob("full/evidence/*.jsonl.gz")):
            if path.name.replace(".jsonl.gz", ".result.json") in results:
                evidence.append(trace_stats(path))
    write_csv(out / "forecasts.csv", forecasts)
    write_csv(out / "adaptation.csv", evidence)
    print(f"Wrote {len(rows)} matched/control records to {out}")


if __name__ == "__main__":
    main()
