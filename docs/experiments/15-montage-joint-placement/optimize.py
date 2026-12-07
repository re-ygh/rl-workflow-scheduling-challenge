"""Fit groups of task assignments to machine slots, then replay each proposal."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from benchmark.core import Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "14-eacr-montage-paired-swaps/results-controlled"
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
STEM = "Montage_1000__seed42"
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
decode = runpy.run_path(str(ROOT.parent / "13-eacr-montage-cost-bias/refine.py"))["decode"]
# (max event displacement in seconds, extra modeled congestion in seconds, cents per second)
SETTINGS = ((3.0, 0.05, 0.5), (7.0, 0.25, 0.25), (14.0, 0.75, 0.12), (25.0, 1.5, 0.05))
WINDOWS = (None, *((float(start), float(start + 60)) for start in range(0, 241, 30)))


def slot_inputs(env, window):
    workflow = env.w
    vms = {vm.id: vm for vm in workflow.vms}
    bookings = {v: [row for row in env.decisions if row["vm_id"] == v] for v in vms}
    next_event = {row["task_id"]: following["event_s"]
                  for group in bookings.values() for row, following in zip(group, group[1:])}
    rows = [row for row in env.decisions
            if window is None or window[0] <= row["event_s"] < window[1]]
    tasks = [row["task_id"] for row in rows]
    start = np.array([row["event_s"] for row in rows])
    deadline = np.array([workflow.deadlines[task] for task in tasks])[:, None]
    following = np.array([next_event.get(task, float("inf")) for task in tasks])
    work = np.array([workflow.tasks[workflow.tindex[task]].mi for task in tasks])[:, None]
    cost = np.zeros((len(tasks), len(tasks)))
    finish = np.zeros_like(cost)
    child_latest = np.zeros_like(cost)
    for machine, spec in vms.items():
        ids = [i for i, row in enumerate(rows) if row["vm_id"] == machine]
        if not ids:
            continue
        earliest = np.array([max(
            (env.finish[p] + workflow.transfer_s(p, task, env.placement[p], machine)
             for p in workflow.parents[task]), default=0.0) for task in tasks])
        latest = np.array([min(
            (env.start[c] - workflow.transfer_s(task, c, machine, env.placement[c])
             for c in workflow.children[task]), default=float("inf")) for task in tasks])
        duration = work / spec.mips
        finish[:, ids] = np.maximum(earliest[:, None], start[None, ids]) + duration
        child_latest[:, ids] = latest[:, None]
        cost[:, ids] = duration * spec.price_cent_per_s
    pressure = np.maximum(0, finish - np.minimum(child_latest, following[None, :]))
    return rows, np.abs(start[:, None] - start[None, :]), deadline, finish, pressure, cost


def proposal(env, inputs, setting):
    slots, shift, deadline, finish, pressure, cost = inputs
    radius, congestion, penalty = setting
    allowed = (shift <= radius) & (pressure <= congestion) & (finish <= deadline)
    np.fill_diagonal(allowed, True)  # Keep the incumbent matching admissible.
    price = np.where(allowed, cost + penalty * pressure, np.inf)
    np.fill_diagonal(price, cost.diagonal())
    task_ids, slot_ids = linear_sum_assignment(price)
    priority = [row["task_id"] for row in env.decisions]
    placement = dict(env.placement)
    for task_i, slot_i in zip(task_ids, slot_ids, strict=True):
        task = slots[task_i]["task_id"]
        slot = slots[slot_i]
        priority[slot["decision_order"] - 1] = task
        placement[task] = slot["vm_id"]
    return priority, placement


def passes(result, minimum_cost, paper):
    return (result["cost_cents"] < minimum_cost and result["sla_tardiness_s"] == 0
            and result["makespan_s"] < 0.95 * paper["makespan_s"]
            and result["energy_j"] < 0.95 * paper["energy_j"])


def search(env, paper):
    trials = []
    seen = set()
    initial = env.result()
    for window in WINDOWS:
        for setting in SETTINGS:
            inputs = slot_inputs(env, window)
            priority, prescribed = proposal(env, inputs, setting)
            plan = tuple((task, prescribed[task]) for task in priority)
            proposed = sum(prescribed[task] != env.placement[task] for task in prescribed)
            row = {
                "solve": len(trials) + 1, "window": str(window), "radius_s": setting[0],
                "congestion_s": setting[1], "penalty_cents_per_s": setting[2],
                "slots": len(inputs[0]), "prescribed_machine_changes": proposed,
                "actual_machine_changes": None, "prescribed_machine_match": None,
                "accepted": False, "simulator_steps": 0, **dict.fromkeys(METRICS),
            }
            trials.append(row)
            if proposed < 3 or plan in seen:
                row["status"] = "insufficient_changes" if proposed < 3 else "duplicate_plan"
                continue
            seen.add(plan)
            trial = decode(env.w, priority, prescribed)
            result = trial.result()
            actual = sum(trial.placement[task] != env.placement[task] for task in prescribed)
            accepted = actual >= 3 and passes(result, env.result()["cost_cents"] - 1e-8, paper)
            row.update(
                status="accepted" if accepted else "rejected",
                actual_machine_changes=actual,
                prescribed_machine_match=sum(trial.placement[t] == v for t, v in prescribed.items()),
                accepted=accepted,
                simulator_steps=result["assignments"],
                **{name: result[name] for name in METRICS},
            )
            if accepted:
                env = trial
                print(f"Accepted solve {len(trials)} with cost {result['cost_cents']:.4f}", flush=True)
            if passes(env.result(), paper["cost_cents"], paper):
                return env, initial, trials
        print(f"Finished window {window}, {len(trials)} matching solves", flush=True)
    return env, initial, trials


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    schedule = PRIOR / f"{STEM}_paired_swaps.csv"
    with schedule.open(encoding="utf-8", newline="") as file:
        original = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    env = decode(workflow, list(original), original)
    assert env.result() == replay_schedule(INSTANCE, DEADLINES, schedule)
    assert env.placement == original and [row["task_id"] for row in env.decisions] == list(original)
    paper = json.loads((BASELINE / "paper-reference.json").read_text(encoding="utf-8"))["replay_unit_means"]
    start = perf_counter()
    best, previous, trials = search(env, paper)
    search_wall = perf_counter() - start
    best_path = output / f"{STEM}_joint.csv"
    best.write_schedule(best_path)
    result = replay_schedule(INSTANCE, DEADLINES, best_path)
    assert result == best.result()
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "joint_placement": result[name], "experiment_14": previous[name],
         "paper_mean": paper[name], "delta_vs_experiment_14": result[name] - previous[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in METRICS
    ])
    changes = [
        {"task": task, "before_vm": vm, "after_vm": best.placement[task]}
        for task, vm in original.items() if best.placement[task] != vm
    ]
    if changes:
        write_rows(output / "placement_changes.csv", changes)
    summary = {
        "seed": 42, "training_episodes": 0, "scipy": scipy.__version__,
        "target_reached": passes(result, paper["cost_cents"], paper),
        "result": result, "experiment_14": previous, "paper_mean": paper,
        "matching_solves": len(trials), "simulated_proposals": sum(t["simulator_steps"] > 0 for t in trials),
        "accepted": sum(t["accepted"] for t in trials), "trial_simulator_steps": sum(t["simulator_steps"] for t in trials),
        "final_machine_changes": len(changes), "search_wall_s": search_wall,
        "independent_replay_passed": True,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_14", schedule), ("instance", INSTANCE), ("deadlines", DEADLINES),
        )},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
