"""Audit a cycle from its saved inputs, schedules and traces, without loading the policy."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule


METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
TOL = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_vector(values, length):
    return (isinstance(values, list) and len(values) == length and
            all(type(x) in (int, float) and math.isfinite(x) for x in values))


def check_trace(env, schedule, trace):
    counts = Counter(assignments=0, pairs=0, forks=0, rollout_steps=0)
    state = env.observe()
    with schedule.open(newline="", encoding="utf-8") as source, gzip.open(
        trace, "rt", encoding="utf-8"
    ) as log:
        for step, (action, line) in enumerate(zip(csv.DictReader(source), log, strict=True)):
            row = json.loads(line)
            label = f"{schedule.stem}, step {step}"
            require(type(row["step"]) is int and row["step"] == step, label + ": wrong step")
            require(row["ready"] == state["ready_tasks"] and row["free"] == state["free_vms"],
                    label + ": wrong ready tasks or free VMs")
            pairs = list(product(row["ready"], row["free"]))
            actual = [(p["task_id"], p["vm_id"]) for p in state["candidates"]]
            require(pairs and pairs == actual and not row.get("mask_excluded"),
                    label + ": candidate order or coverage mismatch")
            n = len(pairs)
            weights, scores = row["weights"], row["scores"]
            require(finite_vector(weights, 4) and min(weights) >= 0 and
                    abs(math.fsum(weights) - 1) <= TOL, label + ": invalid preference weights")
            require(finite_vector(scores, n), label + ": missing or invalid scores")
            for key in ("pick", "base_pick"):
                require(type(row[key]) is int and 0 <= row[key] < n, label + ": invalid " + key)
            pick = row["pick"]
            require(pick == scores.index(max(scores)), label + ": pick is not the first argmax")
            require(pairs[pick] == (action["task_id"], action["vm_id"]),
                    label + ": chosen pair does not match the schedule")
            calls = row["rollout"]
            require(isinstance(calls, list) and len(calls) == n and
                    all(type(k) is int and 0 <= k <= len(env.w.tasks) - step for k in calls),
                    label + ": invalid rollout lengths")
            counts["assignments"] += 1
            counts["pairs"] += n
            counts["forks"] += sum(k > 0 for k in calls)
            counts["rollout_steps"] += sum(calls)
            state = env.step(*pairs[pick])
    require(env.done, f"{schedule.stem}: incomplete trace")
    return counts


def check_run(out, tasks, run):
    stem = f"{run['seed']}-{run['arm']}"
    instance = out / "inputs" / f"dev_{tasks}_{run['seed']}.json"
    deadline = instance.with_suffix(".csv")
    schedule = out / "paths" / f"{stem}.csv"
    trace = out / "paths" / f"{stem}.jsonl.gz"
    scores = replay_schedule(instance, deadline, schedule)
    require(scores["assignments"] == tasks, stem + ": task count differs from protocol")
    for key in METRICS:
        require(math.isfinite(scores[key]) and scores[key] == float(run[key]),
                stem + ": official replay mismatch for " + key)
    counts = check_trace(EventDrivenEnv(Workflow(instance, deadline)), schedule, trace)
    for key, value in counts.items():
        require(value == int(run[key]), stem + ": count mismatch for " + key)
    return scores, counts


def paired_stats(pairs):
    """Positive values mean a reduction from full. Undefined percentages stay missing."""
    result = {}
    for key in METRICS:
        diffs = [base[key] - candidate[key] for base, candidate in pairs]
        gains = [100 * delta / base[key] for delta, (base, _) in zip(diffs, pairs)
                 if base[key] != 0]
        total = math.fsum(base[key] for base, _ in pairs)
        result[key] = dict(wins=sum(d > TOL for d in diffs), ties=sum(abs(d) <= TOL for d in diffs),
                           losses=sum(d < -TOL for d in diffs), mean_delta=mean(diffs),
                           mean_pct=mean(gains) if gains else None,
                           median_pct=median(gains) if gains else None, pct_n=len(gains),
                           zero_baselines=len(diffs) - len(gains),
                           total_gain_pct=100 * math.fsum(diffs) / total if total else None)
    result["joint_wins"] = sum(
        base["cost_cents"] - candidate["cost_cents"] > TOL and
        all(base[key] - candidate[key] >= -TOL for key in METRICS)
        for base, candidate in pairs
    )
    return result


def verify(out):
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    seeds, arms, tasks = protocol["seeds"], protocol["arms"], protocol["tasks"]
    require(seeds and all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds),
            "Expected distinct integer seeds")
    require("full" in arms and len(set(arms)) == len(arms) and
            all(a and Path(a).name == a for a in arms), "Expected distinct arms including full")
    require(type(tasks) is int and tasks > 0, "Expected a positive task count")
    with (out / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    runs = {(int(r["seed"]), r["arm"]): r for r in rows}
    require(len(runs) == len(rows) and set(runs) == set(product(seeds, arms)),
            "Expected exactly one run per seed and arm")
    profiles = defaultdict(list)
    metrics = {}
    totals = Counter(runs=len(runs), metric_values=len(runs) * len(METRICS))
    for seed in seeds:
        profile = runs[seed, "full"].get("profile")
        if profile:
            profiles[profile].append(seed)
        for arm in arms:
            run = runs[seed, arm]
            require(run.get("profile") == profile, f"{seed}: inconsistent profiles")
            metrics[seed, arm], counts = check_run(out, tasks, run)
            totals.update(counts)

    def compare(block):
        return {arm: paired_stats([(metrics[s, "full"], metrics[s, arm]) for s in block])
                for arm in arms if arm != "full"}

    report = dict(checks=dict(totals), vs_full=compare(seeds),
                  by_profile={key: compare(block) for key, block in profiles.items()})
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(verify(parser.parse_args().results)["checks"])
