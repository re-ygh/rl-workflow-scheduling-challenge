"""Replay each schedule and summarize Montage outcomes and measured times."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

from analysis.audit import audit
from benchmark.core import Workflow, replay_schedule
from rlsched.baselines import mineft


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
PAPER_TIMING = ROOT.parent / "11-eacr-montage-warm-start-only/paper-timing.json"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
SEEDS = (42, 1042, 2042, 3042, 4042)
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
TIMING = ("training", "inference", "process_total")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_output(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_output(path, result):
    with path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


def verify_baseline_artifacts():
    with (BASELINE / "SHA256SUMS.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            artifact = BASELINE / row["path"]
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed seed-42 artifact: {artifact}")


def summarize(values):
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "median": None,
                "min": None, "max": None}
    return {"n": len(values), "mean": mean(values), "sample_sd": stdev(values),
            "median": median(values), "min": min(values), "max": max(values)}


def replay_eacr(seed, folder, workflow, config):
    stem = f"Montage_1000__seed{seed}"
    full = folder / "full"
    schedule = full / "schedules" / f"{stem}.csv"
    record = read_json(full / "logs" / f"{stem}.result.json")
    timing = read_json(folder / "process-timing.json")
    if record["config"] != config or record["seed"] != seed or timing["exit_code"] != 0:
        raise ValueError(f"Unexpected run metadata for seed {seed}")
    budget = record["budget"]
    if budget["episodes"] != 20 or budget["real_training_steps"] != 20_000:
        raise ValueError(f"Incomplete training budget for seed {seed}")
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if any(record[key] != value for key, value in replayed.items()):
        raise ValueError(f"Replay differs from recorded metrics for seed {seed}")
    audited = audit(full / "evidence" / f"{stem}.jsonl.gz", schedule, workflow)
    if audited != 1_000:
        raise ValueError(f"Expected 1,000 decisions for seed {seed}, found {audited}")
    return {
        "method": "EACR", "seed": seed,
        "run_origin": "archived_serial" if seed == 42 else "new_parallel",
        **replayed, "training": record["training_wall_s"],
        "inference": record["inference_wall_s"],
        "process_total": timing["process_wall_s"],
        "audited": audited, "schedule_sha256": hashlib.sha256(schedule.read_bytes()).hexdigest(),
    }, budget


def replay_control(workflow, output):
    output.mkdir()
    rows = []
    for seed in SEEDS:
        # minimum-EFT is deterministic. Seed labels index timing repetitions.
        start = perf_counter()
        env = mineft.run(workflow)
        seconds = perf_counter() - start
        path = output / f"minimum_eft_repeat{len(rows) + 1}.csv"
        env.write_schedule(path)
        metrics = replay_schedule(INSTANCE, DEADLINES, path)
        if metrics != env.result():
            raise ValueError(f"Minimum-EFT replay mismatch: {path}")
        rows.append({
            "method": "minimum-EFT", "seed": seed, "run_origin": "new_serial_control",
            **metrics, "training": None, "inference": seconds, "process_total": None,
            "audited": None, "schedule_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    if len({row["schedule_sha256"] for row in rows}) != 1:
        raise ValueError("Expected identical schedules from the deterministic control")
    return rows


def main(runs, output):
    output.mkdir()
    verify_baseline_artifacts()
    config = read_json(runs / "config.json")
    if config != read_json(BASELINE / "config.json") or config["imitation_scale"] != 0.025:
        raise ValueError("Config differs from Experiment 08")
    workflow = Workflow(INSTANCE, DEADLINES)
    eacr_rows = []
    budgets = {}
    for seed in SEEDS:
        folder = BASELINE if seed == 42 else runs / f"seed-{seed}"
        row, budgets[str(seed)] = replay_eacr(seed, folder, workflow, config)
        eacr_rows.append(row)
        print(f"VALIDATED seed={seed}", flush=True)
    control_rows = replay_control(workflow, output / "minimum-eft-schedules")
    csv_output(output / "per-run.csv", eacr_rows + control_rows)
    paper = read_json(BASELINE / "paper-reference.json")
    paper_timing = read_json(PAPER_TIMING)
    json_output(output / "paper-reference.json", paper)
    json_output(output / "paper-timing.json", paper_timing)
    stats_rows = []
    for label, rows in (
        ("EACR_five_seeds", eacr_rows),
        ("EACR_four_parallel_runs", eacr_rows[1:]),
        ("minimum_EFT_five_serial_repeats", control_rows),
    ):
        for field in METRICS + TIMING:
            values = [row[field] for row in rows if row[field] is not None]
            stats_rows.append({"method": label, "field": field, **summarize(values)})
    csv_output(output / "statistics.csv", stats_rows)
    comparison = []
    for field in METRICS + TIMING:
        ours = next(row for row in stats_rows if row["method"] == "EACR_five_seeds" and row["field"] == field)
        control = next(row for row in stats_rows if row["method"].startswith("minimum") and row["field"] == field)
        paper_mean = paper["replay_unit_means"].get(field, paper_timing["runtime_s"].get(field))
        paper_sd = paper["replay_unit_sample_sd"].get(field)
        comparison.append({
            "field": field, "eacr_mean": ours["mean"], "eacr_sample_sd": ours["sample_sd"],
            "minimum_eft_mean": control["mean"], "minimum_eft_sample_sd": control["sample_sd"],
            "paper_mean": paper_mean, "paper_sample_sd": paper_sd,
            "eacr_gain_vs_paper_pct": (100 * (paper_mean - ours["mean"]) / paper_mean
                                      if paper_mean is not None and paper_mean != 0 else None),
        })
    csv_output(output / "comparison.csv", comparison)
    json_output(output / "summary.json", {
        "comparison": comparison,
        "budgets": budgets,
        "audited_decisions": sum(row["audited"] for row in eacr_rows),
        "minimum_eft_exact_metric_matches": [
            row["seed"] for row in eacr_rows
            if all(row[metric] == control_rows[0][metric] for metric in METRICS)
        ],
        "minimum_eft_byte_identical_seeds": [
            row["seed"] for row in eacr_rows
            if row["schedule_sha256"] == control_rows[0]["schedule_sha256"]
        ],
        "batch_wall_s": read_json(runs / "batch-timing.json")["batch_wall_s"],
    })
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    main(args.runs, args.out)
