"""Replicate frozen lookahead on paired tight and loose deadlines."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import runpy
from statistics import median, quantiles
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
FROZEN = "docs/experiments/32-lookahead-cost-guard/lookahead.py"
SOURCE_HASHES = {
    FROZEN: "5c477c2e91735765b42707fbedb039f63405637287f8f872ff17234709b388ee",
    "docs/experiments/29-transferable-cost-guard/pilot.py":
        "4d03497ae0a6a7151e372d0d46bf66eacafddb1701ede124a971fae8d196201e",
    "deadline-priority-experiment/benchmark/core.py":
        "44661d80fef95537b9fe1bfbdf1b341d6fc7d9858c96b55fab03767e4d471a9c",
    "deadline-priority-experiment/rlsched/fastfork.py":
        "a6870c46ea075cd1ad7ebc3c52ff42dd639f5ffa2f851c934378c3350b6fd1f8",
    "deadline-priority-experiment/rlsched/baselines/mineft.py":
        "191ad3dd3504a7e1b95c045779059734350f2013e5c9471fa9365c07dbc15104",
    "deadline-priority-experiment/multi_rival_trial.py":
        "457abb3b83e561a67fcce183001d5dd3ef389c6320151cd1543fb842cccd5a7e",
    "deadline-priority-experiment/run.py":
        "3b259dc1843691d248273e51093592d27a457efbd7d44186bb807cd6ecca4d5a",
}
EVALUATOR_REVISION = "34c4e3ef4676f06968529f71751263010c6d1dae"
FRACTION = .10
CONDITIONS = {"tight": .95, "loose": 1.15}
SETTINGS = tuple(enumerate(product((120, 200, 280), (2, 45), (1, 2)), 33001))
BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES = 33033, 10000


def validate_sources():
    observed = {}
    for file, digest in SOURCE_HASHES.items():
        data = (ROOT / file).read_bytes().replace(b"\r\n", b"\n")
        observed[file] = hashlib.sha256(data).hexdigest()
        if observed[file] != digest:
            raise RuntimeError(f"Pinned implementation changed: {file}")
    return observed


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deadline_values(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["task_id"]: float(row["deadline_s"]) for row in csv.DictReader(stream)}


def checked_records(output, develop, seed, size, communication):
    records = []
    for condition, factor in CONDITIONS.items():
        run_dir = output / condition
        instance, deadlines = develop(run_dir / "inputs", size, seed, communication, factor)
        records.append({
            "phase": condition, "instance": instance, "deadlines": deadlines,
            "seed": seed, "deadline_factor": factor,
        })
    tight, loose = records
    if tight["instance"].read_bytes() != loose["instance"].read_bytes():
        raise RuntimeError(f"Deadline conditions changed the topology for seed {seed}")
    x, y = (deadline_values(record["deadlines"]) for record in records)
    if x.keys() != y.keys() or any(abs(x[task] / .95 - y[task] / 1.15) > 1e-8 for task in x):
        raise RuntimeError(f"Unexpected deadline factor pairing for seed {seed}")
    return records


def metrics_rows(frozen, record, size, communication, replicate, output):
    prior = frozen["PRIOR"]
    phase = record["phase"]
    arm_dir = output / phase
    minimum = frozen["without_forks"](prior["run"](record, "minimum_eft", arm_dir))
    guard = frozen["without_forks"](prior["run"](record, "guard_0.10", arm_dir, FRACTION))
    result, checks = frozen["run"](record, "lookahead_0.10", minimum, arm_dir, FRACTION)
    for check in checks:
        check["generator_seed"] = record["seed"]
        check["deadline_factor"] = record["deadline_factor"]
    entries = []
    for row in (minimum, guard, result):
        delta = prior["compare"](row, minimum)
        entries.append({
            **delta,
            "tasks": size, "communication": communication, "replicate": replicate,
            "deadline_factor": record["deadline_factor"], "schedule": f"{phase}/{row['schedule']}",
            "instance_file": record["instance"].relative_to(output).as_posix(),
            "deadline_file": record["deadlines"].relative_to(output).as_posix(),
        })
    return entries, checks


def bootstrap(pairs, metric):
    rng = Random(BOOTSTRAP_SEED)
    values = defaultdict(list)
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = rng.choices(pairs, k=len(pairs))
        tight = [pair["tight"][metric] for pair in sample]
        loose = [pair["loose"][metric] for pair in sample]
        values["tight"].append(median(tight))
        values["loose"].append(median(loose))
        values["pooled"].append(median(tight + loose))
        values["loose_minus_tight"].append(median(b - a for a, b in zip(tight, loose, strict=True)))
    return {key: [limits[0], limits[-1]] for key, sample in values.items()
            if (limits := quantiles(sample, n=40, method="inclusive"))}


def summarize(rows, confidence, metric):
    gains = [r[metric] for r in rows]
    return {
        "cases": len(rows),
        "median_cost_gain_pct": median(gains),
        "cluster_bootstrap_95_pct_interval": confidence,
        "range_cost_gain_pct": [min(gains), max(gains)],
        "cost_wins_ties_losses": [sum(gain > 1e-9 for gain in gains),
                                   sum(abs(gain) <= 1e-9 for gain in gains),
                                   sum(gain < -1e-9 for gain in gains)],
        "quality_pass_cases": sum(row["quality_pass"] for row in rows),
        "accepts_original_gate": median(gains) > 0.1 and all(row["quality_pass"] for row in rows),
        "max_tardiness_delta_s": max(row["tardiness_delta_s"] for row in rows),
        "max_makespan_regression_pct": max(-row["makespan_gain_pct"] for row in rows),
        "max_energy_regression_pct": max(-row["energy_gain_pct"] for row in rows),
        "hypothetical_paths": sum(row["hypothetical_paths"] for row in rows),
        "hypothetical_steps": sum(row["hypothetical_steps"] for row in rows),
        "hypothetical_wall_s": sum(row["hypothetical_wall_s"] for row in rows),
        "inference_wall_s": sum(row["inference_wall_s"] for row in rows),
        "median_run_choice_ms_p95": median(row["choice_ms_p95"] for row in rows),
        "max_run_choice_ms_p95": max(row["choice_ms_p95"] for row in rows),
    }


def main(output):
    started = perf_counter()
    hashes = validate_sources()
    frozen = runpy.run_path(str(ROOT / FROZEN))
    if (frozen["MAX_PROPOSALS"], frozen["ALTERNATIVES_PER_STEP"]) != (12, 2):
        raise RuntimeError("Unexpected frozen rollout budget")
    output.mkdir()
    for condition in CONDITIONS:
        (output / condition / "schedules").mkdir(parents=True)
    records, checks = [], []
    paired = []
    for seed, (size, communication, replicate) in SETTINGS:
        pair = {}
        for record in checked_records(output, frozen["PRIOR"]["develop"], seed, size, communication):
            rows, trace = metrics_rows(frozen, record, size, communication, replicate, output)
            if rows[-1]["fork_proposals"] > 12 or rows[-1]["hypothetical_paths"] > 24:
                raise RuntimeError(f"Rollout budget violated at seed {seed}")
            records.extend(rows)
            checks.extend(trace)
            pair[record["phase"]] = rows[-1]
            print(json.dumps({key: rows[-1][key] for key in (
                "phase", "generator_seed", "cost_gain_pct", "quality_pass", "hypothetical_paths",
                "hypothetical_steps", "inference_wall_s",
            )}, allow_nan=False), flush=True)
        paired.append(pair)
    write_csv(output / "paired_metrics.csv", records)
    with (output / "rollout_decisions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for check in checks:
            stream.write(json.dumps(check, allow_nan=False) + "\n")

    estimates = bootstrap(paired, "cost_gain_pct")
    selected = [r for pair in paired for r in pair.values()]
    strata = {condition: summarize([pair[condition] for pair in paired], estimates[condition], "cost_gain_pct")
              for condition in CONDITIONS}
    guards = {}
    for condition in CONDITIONS:
        rows = [r for r in records if r["phase"] == condition and r["arm"] == "guard_0.10"]
        guards[condition] = {"median_cost_gain_pct": median(row["cost_gain_pct"] for row in rows),
                             "quality_pass_cases": sum(row["quality_pass"] for row in rows)}
    summary = {
        "topologies": len(paired), "replayed_schedules": len(records), "training_episodes": 0,
        "slack_fraction": FRACTION, "max_proposals_per_workflow": frozen["MAX_PROPOSALS"],
        "alternatives_per_step": frozen["ALTERNATIVES_PER_STEP"],
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "conditions": strata,
        "pooled": summarize(selected, estimates["pooled"], "cost_gain_pct"),
        "paired_loose_minus_tight_median_pct_points": median(
            pair["loose"]["cost_gain_pct"] - pair["tight"]["cost_gain_pct"] for pair in paired
        ),
        "paired_loose_minus_tight_cluster_bootstrap_95_pct_interval": estimates["loose_minus_tight"],
        "no_fork_controls": guards,
        "rollout_proposals": len(checks), "accepted_proposals": sum(row["chosen"] for row in checks),
        "wall_s": perf_counter() - started, "python": platform.python_version(), "numpy": np.__version__,
        "course_evaluator_reference": EVALUATOR_REVISION, "frozen_lf_sha256": hashes,
    }
    frozen["PRIOR"]["write_json"](output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
