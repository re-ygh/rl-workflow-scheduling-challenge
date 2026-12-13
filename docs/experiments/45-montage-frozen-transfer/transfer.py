"""Apply the unchanged Montage checkpoint to the five other course groups."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from statistics import mean, stdev
import sys
from time import perf_counter

import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ENGINE = REPO / "deadline-priority-experiment"
EXPERIMENTS = HERE.parent
ACTOR = EXPERIMENTS / "42-montage-causal-prior/train_frozen.py"
RUNS = EXPERIMENTS / "44-montage-frozen-policy-search/verified-runs"
CHECKPOINT = RUNS / "seed-42/checkpoint.pt"
CHECKPOINT_SHA256 = "8c9e6b7dba8ee0c218289857348ca728f3501336c67c4a1bcfa53638976caa41"
PAPER = ENGINE / "multi-rival-results/groups.csv"
GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral")
METRICS = ("cost_cents", "makespan_s", "energy_j", "sla_tardiness_s")
sys.path.insert(0, str(ENGINE))

from benchmark.batch_validate import evaluation_plan
from benchmark.core import Workflow, replay_schedule


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def expected_slots(group):
    return [row for row in evaluation_plan(ENGINE / "data") if row[1] == group]


def load_policy():
    if digest(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("The fixed Montage checkpoint changed.")
    recorded = json.loads((RUNS / "freeze.json").read_bytes())["sources"]
    paths = (ACTOR, ACTOR.with_name("idle_search.py"), ACTOR.with_name("train.py"),
             ENGINE / "benchmark/core.py")
    hashes = {path.relative_to(REPO).as_posix(): digest(path) for path in paths}
    if any(recorded.get(name) != sha for name, sha in hashes.items()):
        raise ValueError("The original actor or core evaluator has changed.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["seed"] != 42 or checkpoint["feature_version"] != "idle-aware-causal-9":
        raise ValueError("Unexpected checkpoint metadata.")
    return runpy.run_path(ACTOR), tuple(checkpoint["weights"]), hashes


def run_group(group, output):
    torch.set_num_threads(1)
    actor, weights, sources = load_policy()
    output.mkdir(parents=True, exist_ok=False)
    (output / "schedules").mkdir()
    (output / "traces").mkdir()
    trace_by_instance = {}
    first_digest = {}
    rows = []
    for instance, _, seed, filename in expected_slots(group):
        deadline = ENGINE / "deadlines" / f"{instance.stem}.csv"
        workflow = Workflow(instance, deadline)
        features = actor["IdleAware"](workflow)
        start = perf_counter()
        if instance.stem not in trace_by_instance:
            trace = output / "traces" / (Path(filename).stem + ".jsonl.gz")
            trace_by_instance[instance.stem] = trace
            env, pairs = actor["write_trace"](features, weights, trace)
        else:
            env, pairs = actor["rollout"](features, weights, audit=True)
        inference = perf_counter() - start
        schedule = output / "schedules" / filename
        env.write_schedule(schedule)
        actual = replay_schedule(instance, deadline, schedule)
        if env.result() != actual:
            raise RuntimeError(f"Official replay differs for {filename}.")
        sha = digest(schedule)
        if first_digest.setdefault(instance.stem, sha) != sha:
            raise RuntimeError(f"Repeated deterministic inference differs for {instance.stem}.")
        late = sorted((max(0.0, env.finish[key] - workflow.deadlines[key])
                       for key in workflow.task_ids), reverse=True)
        rows.append({
            "group": group, "instance": instance.stem, "seed_slot": seed, **actual,
            "late_tasks": sum(value > 0 for value in late),
            "top10_tardiness_s": sum(late[:10]), "scored_pairs": pairs,
            "inference_wall_s": inference,
            "instance_sha256": digest(instance), "deadlines_sha256": digest(deadline),
            "schedule": schedule.relative_to(output).as_posix(), "schedule_sha256": sha,
            "trace": trace_by_instance[instance.stem].relative_to(output).as_posix(),
        })
        print(f"{group} {filename} replayed ({actual['assignments']} tasks)", flush=True)
    write_csv(output / "per_run.csv", rows)
    manifest = {"group": group, "checkpoint_sha256": CHECKPOINT_SHA256, "actor_sources": sources,
                "topologies": len(first_digest), "replayed_schedules": len(rows),
                "training_episodes_on_target": 0}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def summarize(output):
    with PAPER.open(encoding="utf-8-sig", newline="") as file:
        published = {(r["group"], r["metric"]): float(r["printed"]) for r in csv.DictReader(file)}
    comparison = []
    all_runs = []
    for group in GROUPS:
        folder = output / group
        with (folder / "per_run.csv").open(encoding="utf-8", newline="") as file:
            runs = list(csv.DictReader(file))
        expected = {(path.stem, str(seed)) for path, _, seed, _ in expected_slots(group)}
        if {(r["instance"], r["seed_slot"]) for r in runs} != expected or len(runs) != len(expected):
            raise ValueError(f"{group}: official slots missing, duplicated or mislabeled.")
        manifest = json.loads((folder / "run.json").read_bytes())
        if manifest["checkpoint_sha256"] != CHECKPOINT_SHA256:
            raise ValueError(f"{group}: checkpoint mismatch.")
        all_runs.extend({**r, "schedule": f"{group}/{r['schedule']}", "trace": f"{group}/{r['trace']}"}
                        for r in runs)
        for metric in METRICS:
            values = [float(row[metric]) for row in runs]
            reference = published[group, metric]
            average = mean(values)
            comparison.append({
                "group": group, "metric": metric, "runs": len(runs),
                "topologies": len({r["instance"] for r in runs}),
                "frozen_mean": average, "sample_sd": stdev(values),
                "paper_mean": reference, "delta_frozen_minus_paper": average - reference,
                "improvement_pct": 100 * (reference - average) / reference,
                "better_than_paper_mean": average < reference,
            })
    write_csv(output / "comparison.csv", comparison)
    write_csv(output / "per_run.csv", all_runs)
    summary = {"checkpoint_sha256": CHECKPOINT_SHA256, "official_slots": len(all_runs),
               "topologies": len({r["instance"] for r in all_runs}), "training_episodes_on_target": 0,
               "better_cells": sum(r["better_than_paper_mean"] for r in comparison),
               "comparison_cells": len(comparison), "paper_table_sha256": digest(PAPER)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.summary_only and args.group:
        parser.error("--summary-only cannot be combined with --group")
    if args.group:
        run_group(args.group, args.out / args.group)
    else:
        if not args.summary_only:
            for group in GROUPS:
                run_group(group, args.out / group)
        summarize(args.out)
