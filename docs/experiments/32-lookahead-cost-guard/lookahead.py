"""Use a bounded number of forked minimum-EFT continuations before overriding assignments."""

import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

from benchmark.core import EPS, EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines.mineft import choose
from rlsched.fastfork import fast_fork


PRIOR = runpy.run_path(str(Path(__file__).resolve().parents[1] / "29-transferable-cost-guard/pilot.py"))
METRICS = PRIOR["METRICS"]
FRACTIONS = (0.05, 0.10)
MAX_PROPOSALS = 12
ALTERNATIVES_PER_STEP = 2


def continuation(env, first):
    branch = fast_fork(env)
    state = branch.step(first["task_id"], first["vm_id"])
    steps = 1
    while not branch.done:
        candidates = state["candidates"]
        pair = candidates[choose(candidates)]
        state = branch.step(pair["task_id"], pair["vm_id"])
        steps += 1
    return branch.result(), steps


def proposals(env, candidates, reference, fraction, limit):
    available = candidates
    for _ in range(limit):
        other = PRIOR["guarded_choice"](env, available, reference, fraction, cost_on=True)
        if other is reference:
            break
        yield other
        available = [pair for pair in available if pair is not other]


def accepted_outcome(alt, reference, initial):
    return {
        "lower_cost": alt["cost_cents"] < reference["cost_cents"] - EPS,
        "time_pass": alt["makespan_s"] <= 1.01 * initial["makespan_s"],
        "energy_pass": alt["energy_j"] <= 1.01 * initial["energy_j"],
        "tardiness_pass": alt["sla_tardiness_s"] <= reference["sla_tardiness_s"] + EPS,
    }


def run(record, arm, initial, output, fraction):
    instance, deadlines = record["instance"], record["deadlines"]
    env = EventDrivenEnv(Workflow(instance, deadlines))
    state = env.observe()
    latencies, checks, slacks = [], [], []
    pairs_seen = 0
    fork_steps = 0
    fork_paths = 0
    fork_wall = 0.0
    started = perf_counter()
    while not env.done:
        now = perf_counter()
        candidates = state["candidates"]
        pairs_seen += len(candidates)
        reference = candidates[choose(candidates)]
        selected = reference
        remaining = MAX_PROPOSALS - len(checks)
        alternatives = list(proposals(env, candidates, reference, fraction, min(remaining, ALTERNATIVES_PER_STEP)))
        if alternatives:
            fork_start = perf_counter()
            baseline, steps = continuation(env, reference)
            fork_steps += steps
            fork_paths += 1
            current = []
            for alt in alternatives:
                outcome, steps = continuation(env, alt)
                fork_steps += steps
                fork_paths += 1
                gates = accepted_outcome(outcome, baseline, initial)
                row = {
                    "phase": record["phase"], "instance": instance.stem, "arm": arm,
                    "decision": len(env.decisions) + 1, "event_s": env.time,
                    "task_id": reference["task_id"], "reference_vm": reference["vm_id"],
                    "candidate_vm": alt["vm_id"], "current_baseline": baseline,
                    "candidate_outcome": outcome,
                    "delta_candidate_minus_current_baseline": {metric: outcome[metric] - baseline[metric]
                                                               for metric in METRICS},
                    "gate": gates, "admitted": all(gates.values()), "chosen": False,
                }
                current.append((alt, row))
            chosen = min(((alt, row) for alt, row in current if row["admitted"]),
                         key=lambda item: (item[1]["candidate_outcome"]["cost_cents"], item[0]["eft_s"]),
                         default=None)
            if chosen is not None:
                selected, accepted = chosen
                accepted["chosen"] = True
                slacks.append(env.w.deadlines[selected["task_id"]] - selected["eft_s"])
            checks.extend(row for _, row in current)
            fork_wall += perf_counter() - fork_start
        latencies.append(perf_counter() - now)
        state = env.step(selected["task_id"], selected["vm_id"])
    inference = perf_counter() - started
    schedule = output / "schedules" / f"{instance.stem}__{arm}.csv"
    env.write_schedule(schedule)
    replay = replay_schedule(instance, deadlines, schedule)
    if replay != env.result():
        raise RuntimeError(f"Replay mismatch: {schedule.name}")
    return {
        "phase": record["phase"], "instance": instance.stem, "generator_seed": record["seed"],
        "arm": arm, "slack_fraction": fraction, **replay, "placement_overrides": len(slacks),
        "minimum_override_slack_s": min(slacks, default=None), "observed_pairs": pairs_seen,
        "inference_wall_s": inference, "choice_ms_p95": 1000 * sorted(latencies)[ceil(.95 * len(latencies)) - 1],
        "schedule": schedule.relative_to(output).as_posix(),
        "instance_sha256": hashlib.sha256(instance.read_bytes()).hexdigest(),
        "deadlines_sha256": hashlib.sha256(deadlines.read_bytes()).hexdigest(),
        "fork_proposals": len(checks), "hypothetical_paths": fork_paths, "hypothetical_steps": fork_steps,
        "hypothetical_wall_s": fork_wall,
    }, checks


def without_forks(row):
    return {**row, "fork_proposals": 0, "hypothetical_paths": 0, "hypothetical_steps": 0, "hypothetical_wall_s": 0.0}


def all_nonworse_and_one_better(left, right):
    return all(left[metric] <= right[metric] + EPS for metric in METRICS) and any(
        left[metric] < right[metric] - EPS for metric in METRICS
    )


def experiment(output):
    (output / "schedules").mkdir(parents=True, exist_ok=False)
    evaluated, all_checks = [], []

    def evaluate(records, fractions):
        outcomes = []
        for record in records:
            baseline = without_forks(PRIOR["run"](record, "minimum_eft", output))
            outcomes.append(PRIOR["compare"](baseline, baseline))
            for fraction in fractions:
                control = without_forks(PRIOR["run"](record, f"guard_{fraction:.2f}", output, fraction))
                alternative, checks = run(record, f"lookahead_{fraction:.2f}", baseline, output, fraction)
                outcomes.extend(PRIOR["compare"](row, baseline) for row in (control, alternative))
                all_checks.extend(checks)
        evaluated.extend(outcomes)
        return outcomes

    official = PRIOR["official"]("development", [f"{name}_rep1" for name in PRIOR["SYNTHETIC"]])
    dev = evaluate(official, FRACTIONS)
    gates = []
    for fraction in FRACTIONS:
        policy = f"lookahead_{fraction:.2f}"
        rows = [row for row in dev if row["arm"] == policy]
        matched = {row["instance"]: row for row in dev if row["arm"] == f"guard_{fraction:.2f}"}
        helpful = any(all_nonworse_and_one_better(row, matched[row["instance"]]) for row in rows) or any(
            row["arm"] == policy and not matched[row["instance"]]["quality_pass"] and not all((
                row["gate"]["time_pass"], row["gate"]["energy_pass"], row["gate"]["tardiness_pass"],
            )) for row in all_checks
        )
        gains = median(row["cost_gain_pct"] for row in rows)
        gates.append({"arm": policy, "slack_fraction": fraction, "median_cost_gain_pct": gains,
                      "planning_value_observed": helpful,
                      "qualifies": helpful and gains > EPS and all(row["quality_pass"] for row in rows)})
    frozen = max((gate for gate in gates if gate["qualifies"]),
                 key=lambda gate: (gate["median_cost_gain_pct"], -gate["slack_fraction"]), default=None)
    selection = {"development": gates, "frozen": frozen}
    PRIOR["write_json"](output / "selection.json", selection)
    print(json.dumps(selection), flush=True)
    fresh_summary = None
    if frozen is not None:
        fresh = []
        for size, seed, communication in PRIOR["FRESH"]:
            instance, deadlines = PRIOR["develop"](output / "new_dags", size, seed, communication, 1.1)
            fresh.append({"phase": "fresh", "instance": instance, "deadlines": deadlines, "seed": seed})
        paired = [row for row in evaluate(fresh, (frozen["slack_fraction"],)) if row["arm"] == frozen["arm"]]
        gain = median(row["cost_gain_pct"] for row in paired)
        quality = all(row["quality_pass"] for row in paired)
        fresh_summary = {"workflows": len(paired), "median_cost_gain_pct": gain, "all_pass_quality": quality,
                         "accepts": gain > 0.1 and quality}
    with (output / "paired_metrics.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=evaluated[0].keys())
        writer.writeheader()
        writer.writerows(evaluated)
    with (output / "fork_outcomes.jsonl").open("x", encoding="utf-8") as file:
        for row in all_checks:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    result = {**selection, "fresh": fresh_summary, "replayed_schedules": len(evaluated), "training_episodes": 0,
              "max_proposals_per_workflow": MAX_PROPOSALS, "alternatives_per_step": ALTERNATIVES_PER_STEP,
              "hypothetical_proposals": len(all_checks),
              "accepted_proposals": sum(row["chosen"] for row in all_checks),
              "hypothetical_paths": sum(row["hypothetical_paths"] for row in evaluated),
              "hypothetical_steps": sum(row["hypothetical_steps"] for row in evaluated)}
    PRIOR["write_json"](output / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    experiment(parser.parse_args().out)
