"""Evaluate a causal cost guard against minimum-EFT on fresh and historical DAGs."""

import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmark.core import EPS, EventDrivenEnv, Workflow, replay_schedule
from multi_rival_trial import develop
from rlsched.baselines.mineft import choose


ROOT = Path(__file__).resolve().parents[3] / "deadline-priority-experiment"
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
FRACTIONS = (0.0, 0.05, 0.10)
FRESH = (
    (90, 29001, 2), (150, 29002, 15), (210, 29003, 45),
    (90, 29004, 100), (150, 29005, 2), (210, 29006, 45),
)
SYNTHETIC = (
    "s1_big_tasks500_vms5_ccr1p0",
    "s2_big_tasks750_vms7_ccr1p0",
    "s3_big_tasks1000_vms5_ccr10p0",
)


def earliest_child_arrival(workflow, env, child, pair):
    task = pair["task_id"]
    sources = [
        (parent, pair["vm_id"], pair["eft_s"]) if parent == task
        else (parent, env.placement[parent], env.finish[parent])
        for parent in workflow.parents[child]
    ]
    return min(
        max(finish + workflow.transfer_s(parent, child, source, target)
            for parent, source, finish in sources)
        for target in workflow.vm_ids
    )


def guarded_choice(env, candidates, reference, fraction, cost_on):
    workflow = env.w
    task = reference["task_id"]
    slack = workflow.deadlines[task] - reference["eft_s"]
    if slack < -EPS:
        return reference
    finish_cap = reference["eft_s"] + fraction * max(slack, 0)
    alternatives = [
        pair for pair in candidates
        if pair["task_id"] == task and pair["eft_s"] <= finish_cap + EPS
        and pair["cost_cents"] < reference["cost_cents"]
    ]
    if not alternatives:
        return reference
    children = [child for child in workflow.children[task]
                if all(parent == task or parent in env.scheduled for parent in workflow.parents[child])]
    arrivals = {child: earliest_child_arrival(workflow, env, child, reference) for child in children}
    admitted = [reference]
    for pair in alternatives:
        if all(earliest_child_arrival(workflow, env, child, pair) <= arrival + EPS
               for child, arrival in arrivals.items()):
            admitted.append(pair)
    if cost_on:
        return min(admitted, key=lambda pair: (pair["cost_cents"], pair["eft_s"], pair["vm_id"]))
    # The control retains the original minimum-EFT winner when the costs are ignored.
    return min(admitted, key=lambda pair: pair["eft_s"])


def run(record, arm, output, fraction=None):
    instance, deadlines = record["instance"], record["deadlines"]
    env = EventDrivenEnv(Workflow(instance, deadlines))
    state = env.observe()
    latencies = []
    overrides = 0
    slacks = []
    counts = 0
    started = perf_counter()
    while not env.done:
        candidates = state["candidates"]
        counts += len(candidates)
        start = perf_counter()
        reference = candidates[choose(candidates)]
        selected = reference if fraction is None else guarded_choice(
            env, candidates, reference, fraction, cost_on=arm != "cost_off",
        )
        latencies.append(perf_counter() - start)
        if selected is not reference:
            overrides += 1
            slacks.append(env.w.deadlines[selected["task_id"]] - selected["eft_s"])
        state = env.step(selected["task_id"], selected["vm_id"])
    infer = perf_counter() - started
    schedule = output / "schedules" / f"{instance.stem}__{arm}.csv"
    env.write_schedule(schedule)
    metrics = replay_schedule(instance, deadlines, schedule)
    if metrics != env.result():
        raise RuntimeError(f"Replay mismatch: {schedule.name}")
    return {
        "phase": record["phase"], "instance": instance.stem, "generator_seed": record["seed"],
        "arm": arm, "slack_fraction": fraction, **metrics, "placement_overrides": overrides,
        "minimum_override_slack_s": min(slacks, default=None), "observed_pairs": counts,
        "inference_wall_s": infer, "choice_ms_p95": 1000 * sorted(latencies)[ceil(.95 * len(latencies)) - 1],
        "schedule": schedule.relative_to(output).as_posix(),
        "instance_sha256": hashlib.sha256(instance.read_bytes()).hexdigest(),
        "deadlines_sha256": hashlib.sha256(deadlines.read_bytes()).hexdigest(),
    }


def compare(row, control):
    relative = lambda metric: 100 * (control[metric] - row[metric]) / control[metric]
    time_gain = relative("makespan_s")
    energy_gain = relative("energy_j")
    tardiness_delta = row["sla_tardiness_s"] - control["sla_tardiness_s"]
    return {
        **row, "makespan_gain_pct": time_gain, "energy_gain_pct": energy_gain,
        "cost_gain_pct": relative("cost_cents"), "tardiness_delta_s": tardiness_delta,
        "quality_pass": time_gain >= -1 and energy_gain >= -1 and tardiness_delta <= EPS,
    }


def official(phase, names):
    return [
        {"phase": phase, "instance": ROOT / "data" / f"{name}.json",
         "deadlines": ROOT / "deadlines" / f"{name}.csv", "seed": None}
        for name in names
    ]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def experiment(output):
    (output / "schedules").mkdir(parents=True, exist_ok=False)
    development = official("development", [f"{name}_rep1" for name in SYNTHETIC])
    development_arms = [(f"guard_{fraction:.2f}", fraction) for fraction in FRACTIONS]
    evaluated = []

    def evaluate(records, arms, cost_off_fraction):
        outcomes = []
        for record in records:
            baseline = run(record, "minimum_eft", output)
            cost_off = run(record, "cost_off", output, cost_off_fraction)
            if any(cost_off[metric] != baseline[metric] for metric in METRICS) or cost_off["placement_overrides"]:
                raise RuntimeError(f"Cost-off control diverged on {baseline['instance']}")
            outcomes.extend((compare(baseline, baseline), compare(cost_off, baseline)))
            for arm, fraction in arms:
                outcomes.append(compare(run(record, arm, output, fraction), baseline))
        evaluated.extend(outcomes)
        return outcomes

    dev = evaluate(development, development_arms, max(FRACTIONS))
    gates = []
    for arm, fraction in development_arms:
        rows = [row for row in dev if row["arm"] == arm]
        gains = median(row["cost_gain_pct"] for row in rows)
        gates.append({"arm": arm, "slack_fraction": fraction, "median_cost_gain_pct": gains,
                      "qualifies": gains > EPS and all(row["quality_pass"] for row in rows)})
    frozen = max((gate for gate in gates if gate["qualifies"]),
                 key=lambda gate: (gate["median_cost_gain_pct"], -gate["slack_fraction"]), default=None)
    selection = {"development": gates, "frozen": frozen}
    write_json(output / "selection.json", selection)
    print(json.dumps(selection), flush=True)
    fresh_summary = None
    if frozen is not None:
        fresh = []
        for size, seed, communication in FRESH:
            instance, deadlines = develop(output / "new_dags", size, seed, communication, 1.1)
            fresh.append({"phase": "fresh", "instance": instance, "deadlines": deadlines, "seed": seed})
        historical = official("historical", [*(f"{name}_rep9" for name in SYNTHETIC),
                                             "CyberShake_1000", "Inspiral_1000"])
        arms = [(frozen["arm"], frozen["slack_fraction"])]
        fresh_metrics = evaluate(fresh, arms, frozen["slack_fraction"])
        evaluate(historical, arms, frozen["slack_fraction"])
        paired = [row for row in fresh_metrics if row["arm"] == frozen["arm"]]
        median_gain = median(row["cost_gain_pct"] for row in paired)
        fresh_summary = {"workflows": len(paired), "median_cost_gain_pct": median_gain,
                         "all_pass_quality": all(row["quality_pass"] for row in paired),
                         "accepts": median_gain > 0.1 and all(row["quality_pass"] for row in paired)}
    with (output / "paired_metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=evaluated[0].keys())
        writer.writeheader()
        writer.writerows(evaluated)
    result = {**selection, "fresh": fresh_summary, "replayed_schedules": len(evaluated),
              "training_episodes": 0, "hypothetical_steps": 0}
    write_json(output / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    experiment(parser.parse_args().out)
