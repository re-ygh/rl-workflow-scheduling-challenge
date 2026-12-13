"""Independently replay and score a frozen five-seed Montage experiment."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from batch_eval import (
    ARTIFACTS, DEADLINES, ENGINE, INSTANCE, PAPER, REPO, SEEDS, TASKS,
    actor_command, actor_environment, check_run_artifacts, read_json, sha256, verify_sources, write_json,
)

sys.path.insert(0, str(ENGINE))

from benchmark.batch_validate import REAL_SEEDS
from benchmark.core import EventDrivenEnv, Workflow, replay_schedule


METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")


def pair(candidate):
    return candidate["task_id"], candidate["vm_id"]


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def has_finite_forecast(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return bool(value) and all(finite_number(item) for item in value)
    return finite_number(value)


def audit_trace(trace, schedule, workflow):
    env = EventDrivenEnv(workflow)
    state = env.observe()
    count = scored = forecasts = teacher_decisions = teacher_disagreements = 0
    weight_rows = []
    with gzip.open(trace, "rt", encoding="utf-8") as events, schedule.open(
        encoding="utf-8-sig", newline="",
    ) as file:
        for index, (line, row) in enumerate(zip(events, csv.DictReader(file), strict=True)):
            event = json.loads(line)
            candidates = event["candidates"]
            physical = {pair(candidate) for candidate in state["candidates"]}
            logged = {pair(candidate) for candidate in candidates}
            expected = len(state["ready_tasks"]) * len(state["free_vms"])
            if logged != physical or len(candidates) != len(logged) or len(logged) != expected:
                raise ValueError(f"{trace} event {index}: scores do not cover the full physical set")
            if not all(finite_number(candidate["score"]) for candidate in candidates):
                raise ValueError(f"{trace} event {index}: nonfinite or invalid score")
            selected = pair(event["selected"])
            strongest = pair(max(candidates, key=lambda candidate: candidate["score"]))
            if not (
                selected == strongest == pair(row)
                and index + 1 == int(row["decision_order"])
                and math.isclose(env.time, float(row["event_s"]), abs_tol=1e-9)
            ):
                raise ValueError(f"{trace} event {index}: action differs from argmax or schedule")
            if "decision" in event and event["decision"] != index + 1:
                raise ValueError(f"{trace} event {index}: wrong trace number")
            if "event_s" in event and not math.isclose(event["event_s"], env.time, abs_tol=1e-9):
                raise ValueError(f"{trace} event {index}: wrong trace timestamp")
            if "decision_idx" in event and event["decision_idx"] != index:
                raise ValueError(f"{trace} event {index}: wrong trace index")
            if "event_time" in event and not math.isclose(event["event_time"], env.time, abs_tol=1e-9):
                raise ValueError(f"{trace} event {index}: wrong trace timestamp")
            if "weights" in event:
                weights = event["weights"]
                if isinstance(weights, dict):
                    weights = [weights[name] for name in sorted(weights)]
                if (
                    not isinstance(weights, list) or len(weights) != 4
                    or not all(finite_number(weight) and weight >= 0 for weight in weights)
                    or not math.isclose(sum(weights), 1.0, abs_tol=1e-6)
                ):
                    raise ValueError(f"{trace} event {index}: invalid objective weights")
                weight_rows.append(weights)
            if all("teacher_score" in candidate for candidate in candidates):
                if not all(finite_number(candidate["teacher_score"]) for candidate in candidates):
                    raise ValueError(f"{trace} event {index}: invalid teacher score")
                teacher_decisions += 1
                teacher_best = pair(max(candidates, key=lambda candidate: candidate["teacher_score"]))
                teacher_disagreements += teacher_best != selected
            for candidate in candidates:
                if "forecast" not in candidate:
                    continue
                if not has_finite_forecast(candidate["forecast"]):
                    raise ValueError(f"{trace} event {index}: invalid forecast on {pair(candidate)}")
                forecasts += 1
            state = env.step(*selected)
            count += 1
            scored += len(candidates)
    if count != TASKS or not env.done:
        raise ValueError(f"{trace}: expected {TASKS} complete scheduling decisions, got {count}")
    return {
        "audited_decisions": count,
        "scored_pairs": scored,
        "decisions_with_teacher_scores": teacher_decisions,
        "non_teacher_argmax_decisions": teacher_disagreements,
        "pairs_with_forecast": forecasts,
        "decisions_with_weights": len(weight_rows),
        "weight_ranges_in_log_order": [
            max(column) - min(column) for column in zip(*weight_rows)
        ] if weight_rows else [],
    }


def audit_training_log(path, seed, budget):
    with path.open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != budget["episodes"] or any(
        row["seed"] != seed or row["episode"] != number or row["steps"] != TASKS
        for number, row in enumerate(rows, start=1)
    ):
        raise ValueError(f"{path}: training log does not match the seed or episode budget")
    if "gradient_updates" in budget and sum(row["updates"] for row in rows) != budget["gradient_updates"]:
        raise ValueError(f"{path}: training log does not match the recorded gradient count")
    return len(rows)


def verify_run(folder, seed, workflow, config_digest, statuses):
    record = check_run_artifacts(folder, seed)
    if "config_sha256" in record and record["config_sha256"] != config_digest:
        raise ValueError(f"{folder}: trainer recorded a different frozen configuration hash")
    schedule = folder / "schedule.csv"
    replay = replay_schedule(INSTANCE, DEADLINES, schedule)
    for name in (*METRICS, "assignments"):
        if not finite_number(record[name]) or not math.isclose(
            record[name], replay[name], rel_tol=1e-12, abs_tol=1e-9,
        ):
            raise ValueError(f"{folder}: independent replay differs for {name}")
    if replay["assignments"] != TASKS:
        raise ValueError(f"{folder}: wrong assignment count")
    coverage = audit_trace(folder / "trace.jsonl.gz", schedule, workflow)
    budget = record.get("budget", record)
    status = statuses[seed]
    imitation = {}
    if (folder / "imitation_control.csv").is_file():
        control = replay_schedule(INSTANCE, DEADLINES, folder / "imitation_control.csv")
        if record.get("imitation_control") != control:
            raise ValueError(f"{folder}: replay differs from the imitation control record")
        imitation = {f"imitation_{name}": control[name] for name in METRICS}
        imitation["same_schedule_as_imitation"] = sha256(schedule) == sha256(folder / "imitation_control.csv")
    return {
        "seed": seed,
        **replay,
        "training_episodes": budget["episodes"],
        "real_training_steps": budget["real_training_steps"],
        "training_records": audit_training_log(folder / "training.jsonl", seed, budget),
        "process_wall_s": status["process_wall_s"],
        "training_wall_s": record.get("training_wall_s"),
        "inference_wall_s": record.get("inference_wall_s"),
        **coverage,
        **imitation,
        **{f"{name}_sha256": sha256(folder / name) for name in ARTIFACTS},
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def verify_reload(seed, runs, output, actor, freeze, row):
    folder = runs / f"seed-{seed}"
    reloaded = output / f"seed-{seed}"
    checkpoint = folder / freeze["reload"]["checkpoint_artifact"]
    config = runs / freeze["reload"]["config_artifact"]
    command = actor_command(actor, config, seed, reloaded, checkpoint=checkpoint)
    with (output / f"seed-{seed}.log").open("xb") as file:
        subprocess.run(
            command, cwd=ENGINE, env=actor_environment(seed), stdout=file,
            stderr=subprocess.STDOUT, check=True,
        )
    schedule_hash = sha256(reloaded / "schedule.csv")
    if row["schedule.csv_sha256"] != schedule_hash:
        raise ValueError(f"{reloaded}: checkpoint reload produced a different schedule")
    record = read_json(reloaded / "metrics.json")
    if record.get("seed") != seed or record.get("config_sha256") != freeze["config_sha256"]:
        raise ValueError(f"{reloaded}: checkpoint reload reported a different seed or configuration")
    # Some actors preserve the source training budget in checkpoint metadata.
    if record.get("trained") is True or (reloaded / "training.jsonl").exists():
        raise ValueError(f"{reloaded}: checkpoint reload must not train again")
    return {
        "seed": seed,
        "checkpoint_sha256": row["checkpoint.pt_sha256"],
        "schedule_sha256": schedule_hash,
        "byte_identical_schedule": True,
    }


def main(args):
    runs = args.runs.resolve()
    freeze = read_json(runs / "freeze.json")
    batch = read_json(runs / "batch.json")
    if (
        tuple(freeze["seeds"]) != tuple(REAL_SEEDS) or SEEDS != tuple(REAL_SEEDS)
        or batch["state"] != "completed" or not batch["sources_unchanged"]
        or not batch["config_unchanged"]
    ):
        raise ValueError("The complete set of official seeds from one frozen batch is required")
    if sha256(runs / "frozen_config.json") != freeze["config_sha256"]:
        raise ValueError("Frozen configuration bytes do not match the recorded hash")
    verify_sources(freeze["sources"])
    actor = (REPO / freeze["actor_entry"]).resolve()
    if not actor.is_relative_to(REPO) or freeze["sources"].get(freeze["actor_entry"]) != freeze["actor_sha256"]:
        raise ValueError("Frozen actor entry point does not match the recorded source")
    if freeze["reload"] != {
        "working_directory": ENGINE.relative_to(REPO).as_posix(),
        "checkpoint_flag": "--checkpoint",
        "checkpoint_artifact": "checkpoint.pt",
        "config_artifact": "frozen_config.json",
    }:
        raise ValueError("Frozen reload contract differs from the supported entry point")
    expected_dirs = {f"seed-{seed}" for seed in SEEDS}
    if {path.name for path in runs.glob("seed-*") if path.is_dir()} != expected_dirs:
        raise ValueError("Expected exactly the five official seed directories")
    statuses = {row["seed"]: row for row in batch["statuses"]}
    if len(batch["statuses"]) != len(SEEDS) or set(statuses) != set(SEEDS):
        raise ValueError("Duplicate or missing official seed status")
    if any(
        statuses[seed]["result"] != "completed" or statuses[seed]["process_exit_code"] != 0
        or statuses[seed]["directory"] != f"seed-{seed}"
        or statuses[seed] != read_json(runs / "status" / f"seed-{seed}.json")
        for seed in SEEDS
    ):
        raise ValueError("A seed is incomplete or does not match its saved status record")

    workflow = Workflow(INSTANCE, DEADLINES)
    rows = []
    budgets = {}
    for seed in SEEDS:
        folder = runs / f"seed-{seed}"
        row = verify_run(folder, seed, workflow, freeze["config_sha256"], statuses)
        record = read_json(folder / "metrics.json")
        budgets[str(seed)] = record.get("budget", record)
        rows.append(row)
        print(f"VALIDATED seed={seed} {row['assignments']} assignments, {row['scored_pairs']} scores", flush=True)

    paper = read_json(PAPER)
    comparisons = []
    for metric in METRICS:
        values = [row[metric] for row in rows]
        ours = mean(values)
        target = paper["replay_unit_means"][metric]
        comparisons.append({
            "metric": metric,
            "mean": ours,
            "sample_sd": stdev(values),
            "paper_mean": target,
            "paper_sample_sd": paper["replay_unit_sample_sd"][metric],
            "improvement_pct": 100 * (target - ours) / target,
            "strictly_better_than_paper_mean": ours < target,
        })

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reloads = []
    if args.reload:
        reload_output = output / "reload"
        reload_output.mkdir()
        for row in rows:
            reloads.append(verify_reload(row["seed"], runs, reload_output, actor, freeze, row))
            print(f"RELOADED seed={row['seed']} byte-identical", flush=True)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "comparison.csv", comparisons)
    summary = {
        "official_seeds": SEEDS,
        "config_sha256": freeze["config_sha256"],
        "actor_entry": freeze["actor_entry"],
        "actor_sha256": freeze["actor_sha256"],
        "repo_commit_at_launch": freeze["repo_commit_at_launch"],
        "per_seed_training_budgets": budgets,
        "checkpoint_reloads": reloads,
        "independent_replays": len(rows),
        "audited_decisions": sum(row["audited_decisions"] for row in rows),
        "scored_pairs": sum(row["scored_pairs"] for row in rows),
        "non_teacher_argmax_decisions": sum(row["non_teacher_argmax_decisions"] for row in rows),
        "pairs_with_forecast": sum(row["pairs_with_forecast"] for row in rows),
        "decisions_with_weights": sum(row["decisions_with_weights"] for row in rows),
        "distinct_schedule_hashes": len({row["schedule.csv_sha256"] for row in rows}),
        "all_four_strictly_better": all(row["strictly_better_than_paper_mean"] for row in comparisons),
        "reference_source": paper["source"],
        "batch_wall_s": batch["batch_wall_s"],
        "comparison": comparisons,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New independent verification directory")
    parser.add_argument("--reload", action="store_true", help="Repeat inference from each saved checkpoint")
    main(parser.parse_args())
