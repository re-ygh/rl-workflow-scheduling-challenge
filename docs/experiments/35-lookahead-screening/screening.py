"""Compare fixed finite-horizon screens with exact continuation judgments and schedules."""

import argparse
import csv
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

from benchmark.core import EPS, EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines.mineft import choose
from rlsched.fastfork import fast_fork


FULL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "32-lookahead-cost-guard/lookahead.py"))
PRIOR = FULL["PRIOR"]
HORIZONS = (8, 24, 64)
FRACTION = 0.10
PANEL = (
    (150, 35001, 4, .95), (240, 35002, 30, 1.10), (330, 35003, 80, 1.15),
    (150, 35004, 80, 1.15), (240, 35005, 4, .95), (330, 35006, 30, 1.10),
)


@dataclass(frozen=True)
class Prefix:
    env: EventDrivenEnv
    state: dict
    steps: int
    cost_per_mi: float
    tardiness_s: float
    finished: bool


def earliest(state):
    pairs = state["candidates"]
    return pairs[choose(pairs)]


def prefix(env, first, horizon):
    branch = fast_fork(env)
    pair = first
    cost = volume = tardiness = 0.0
    for step in range(1, horizon + 1):
        task, vm = pair["task_id"], pair["vm_id"]
        cost += pair["cost_cents"]
        volume += branch.w.tasks[branch.w.tindex[task]].mi
        tardiness += pair["immediate_tardiness_s"]
        state = branch.step(task, vm)
        if branch.done:
            break
        if step < horizon:
            pair = earliest(state)
    return Prefix(branch, state, step, cost / volume, tardiness, branch.done)


def retain(reference, alternative):
    return reference.finished or (
        alternative.cost_per_mi <= reference.cost_per_mi + EPS
        and alternative.tardiness_s <= reference.tardiness_s + EPS
    )


def complete(short):
    branch, state = short.env, short.state
    steps = 0
    while not branch.done:
        pair = earliest(state)
        state = branch.step(pair["task_id"], pair["vm_id"])
        steps += 1
    return branch.result(), steps


def select(env, state, reference, initial, horizon, budget):
    alternatives = list(FULL["proposals"](
        env, state["candidates"], reference, FRACTION, min(budget, FULL["ALTERNATIVES_PER_STEP"]),
    ))
    if not alternatives:
        return reference, [], 0, 0, 0.0
    started = perf_counter()
    reference_prefix = prefix(env, reference, horizon)
    screened = [(alt, prefix(env, alt, horizon)) for alt in alternatives]
    steps = reference_prefix.steps + sum(short.steps for _, short in screened)
    kept = [retain(reference_prefix, short) for _, short in screened]
    baseline = None
    if any(kept):
        baseline, remainder = complete(reference_prefix)
        steps += remainder
    accepted, records = [], []
    for (alt, short), keep in zip(screened, kept, strict=True):
        row = {"decision": len(env.decisions) + 1, "event_s": env.time,
               "task_id": reference["task_id"], "reference_vm": reference["vm_id"],
               "candidate_vm": alt["vm_id"], "horizon": horizon, "screen_retained": keep,
               "reference_prefix_cost_per_mi": reference_prefix.cost_per_mi,
               "candidate_prefix_cost_per_mi": short.cost_per_mi,
               "reference_prefix_tardiness_s": reference_prefix.tardiness_s,
               "candidate_prefix_tardiness_s": short.tardiness_s, "chosen": False}
        if keep:
            outcome, remainder = complete(short)
            steps += remainder
            gate = FULL["accepted_outcome"](outcome, baseline, initial)
            row.update({"baseline_outcome": baseline, "candidate_outcome": outcome, "gate": gate})
            if all(gate.values()):
                accepted.append((alt, row))
        records.append(row)
    if accepted:
        chosen, record = min(accepted, key=lambda pair: (pair[1]["candidate_outcome"]["cost_cents"], pair[0]["eft_s"]))
        record["chosen"] = True
    else:
        chosen = reference
    return chosen, records, steps, 1 + len(alternatives), perf_counter() - started


def screened_run(record, initial, output, horizon):
    instance, deadlines = record["instance"], record["deadlines"]
    env = EventDrivenEnv(Workflow(instance, deadlines))
    state = env.observe()
    arm = f"screen_{horizon}"
    latencies, checks, slacks = [], [], []
    step_count = path_count = pair_count = 0
    fork_wall = 0.0
    started = perf_counter()
    while not env.done:
        now = perf_counter()
        pair_count += len(state["candidates"])
        reference = earliest(state)
        selected, rows, steps, paths, wall = select(
            env, state, reference, initial, horizon, FULL["MAX_PROPOSALS"] - len(checks),
        )
        checks.extend({"instance": instance.stem, "arm": arm, **row} for row in rows)
        step_count += steps
        path_count += paths
        fork_wall += wall
        latencies.append(perf_counter() - now)
        if selected is not reference:
            slacks.append(env.w.deadlines[selected["task_id"]] - selected["eft_s"])
        state = env.step(selected["task_id"], selected["vm_id"])
    infer = perf_counter() - started
    schedule = output / "schedules" / f"{instance.stem}__{arm}.csv"
    env.write_schedule(schedule)
    replay = replay_schedule(instance, deadlines, schedule)
    if replay != env.result():
        raise RuntimeError(f"Replay mismatch: {schedule.name}")
    return {
        "phase": record["phase"], "instance": instance.stem, "generator_seed": record["seed"],
        "arm": arm, "slack_fraction": FRACTION, **replay, "placement_overrides": len(slacks),
        "minimum_override_slack_s": min(slacks, default=None), "observed_pairs": pair_count,
        "inference_wall_s": infer, "choice_ms_p95": 1000 * sorted(latencies)[ceil(.95 * len(latencies)) - 1],
        "schedule": schedule.relative_to(output).as_posix(), "instance_sha256": initial["instance_sha256"],
        "deadlines_sha256": initial["deadlines_sha256"], "fork_proposals": len(checks),
        "hypothetical_paths": path_count, "hypothetical_steps": step_count, "hypothetical_wall_s": fork_wall,
    }, checks


def shadow(record, exact, checks, output):
    env = EventDrivenEnv(Workflow(record["instance"], record["deadlines"]))
    state = env.observe()
    by_decision = {}
    for check in checks:
        by_decision.setdefault(check["decision"], []).append(check)
    rows = []
    diagnostic_steps = 0
    with (output / exact["schedule"]).open(encoding="utf-8", newline="") as file:
        for item in csv.DictReader(file):
            decision = int(item["decision_order"])
            same_state = by_decision.get(decision, ())
            if same_state:
                by_pair = {(pair["task_id"], pair["vm_id"]): pair for pair in state["candidates"]}
                teacher = earliest(state)
                for horizon in HORIZONS:
                    reference = prefix(env, teacher, horizon)
                    diagnostic_steps += reference.steps
                    for proposal in same_state:
                        other = prefix(env, by_pair[proposal["task_id"], proposal["candidate_vm"]], horizon)
                        diagnostic_steps += other.steps
                        rows.append({"instance": exact["instance"], "decision": decision, "horizon": horizon,
                                     "task_id": proposal["task_id"], "candidate_vm": proposal["candidate_vm"],
                                     "exact_admitted": proposal["admitted"], "exact_chosen": proposal["chosen"],
                                     "screen_retained": retain(reference, other)})
            state = env.step(item["task_id"], item["vm_id"])
    return rows, diagnostic_steps


def classifier(rows, horizon):
    items = [row for row in rows if row["horizon"] == horizon]
    counts = {(expected, actual): 0 for expected in (True, False) for actual in (True, False)}
    for row in items:
        counts[row["exact_admitted"], row["screen_retained"]] += 1
    tp, fp, tn, fn = (counts[key] for key in ((True, True), (False, True), (False, False), (True, False)))
    return {"horizon": horizon, "true_accepts": tp, "false_accepts": fp, "true_rejects": tn, "false_rejects": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


def write_rows(path, rows, columns):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def experiment(output):
    (output / "schedules").mkdir(parents=True, exist_ok=False)
    paired, shadow_rows, recorded_checks = [], [], []
    shadow_steps = 0
    for size, seed, communication, due_factor in PANEL:
        instance, deadlines = PRIOR["develop"](output / "new_dags", size, seed, communication, due_factor)
        item = {"phase": "disjoint_panel", "instance": instance, "deadlines": deadlines, "seed": seed}
        baseline = FULL["without_forks"](PRIOR["run"](item, "minimum_eft", output))
        exact, checks = FULL["run"](item, "exact", baseline, output, FRACTION)
        case_rows, case_steps = shadow(item, exact, checks, output)
        shadow_rows.extend(case_rows)
        shadow_steps += case_steps
        recorded_checks.extend(checks)
        paired.extend(PRIOR["compare"](arm, baseline) for arm in (baseline, exact))
        for horizon in HORIZONS:
            row, proposals = screened_run(item, baseline, output, horizon)
            paired.append(PRIOR["compare"](row, baseline))
            recorded_checks.extend(proposals)
    exacts = {row["instance"]: row for row in paired if row["arm"] == "exact"}
    exact_steps = sum(row["hypothetical_steps"] for row in exacts.values())
    comparisons = []
    for horizon in HORIZONS:
        rows = [row for row in paired if row["arm"] == f"screen_{horizon}"]
        steps = sum(row["hypothetical_steps"] for row in rows)
        saving = 1 - steps / exact_steps if exact_steps else 0
        cost_delta = [row["cost_cents"] - exacts[row["instance"]]["cost_cents"] for row in rows]
        late_delta = [row["sla_tardiness_s"] - exacts[row["instance"]]["sla_tardiness_s"] for row in rows]
        gate = all(row["quality_pass"] for row in rows) and max(cost_delta) <= EPS and max(late_delta) <= EPS
        comparisons.append({**classifier(shadow_rows, horizon), "paired_hypothetical_steps": steps,
                            "paired_hypothetical_wall_s": sum(row["hypothetical_wall_s"] for row in rows),
                            "step_saving_fraction": saving, "cost_delta_vs_exact_median_cents": median(cost_delta),
                            "cost_delta_vs_exact_max_cents": max(cost_delta), "late_delta_vs_exact_max_s": max(late_delta),
                            "passes_paired_quality": gate, "qualifies": gate and saving >= .20})
    winner = min((row for row in comparisons if row["qualifies"]),
                 key=lambda row: (row["paired_hypothetical_wall_s"], row["horizon"]), default=None)
    write_rows(output / "paired_metrics.csv", paired, paired[0].keys())
    write_rows(output / "same_state_predictions.csv", shadow_rows, (
        "instance", "decision", "horizon", "task_id", "candidate_vm", "exact_admitted", "exact_chosen", "screen_retained",
    ))
    with (output / "fork_outcomes.jsonl").open("x", encoding="utf-8") as file:
        for row in recorded_checks:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    result = {"panel": PANEL, "slack_fraction": FRACTION, "replayed_schedules": len(paired), "training_episodes": 0,
              "exact_hypothetical_steps": exact_steps, "diagnostic_shadow_steps": shadow_steps,
              "exact_hypothetical_wall_s": sum(row["hypothetical_wall_s"] for row in exacts.values()),
              "screens": comparisons, "chosen_horizon": winner["horizon"] if winner else None}
    PRIOR["write_json"](output / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    experiment(parser.parse_args().out)
