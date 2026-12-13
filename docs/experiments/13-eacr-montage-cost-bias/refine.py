"""Explore cheaper valid schedules near the seed-42 EACR schedule."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from benchmark.core import EPS, EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines import mineft


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
STEM = "Montage_1000__seed42"
LIMIT = 256
FIELDS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")


class DispatchEnv(EventDrivenEnv):
    def observe(self):
        # Offline decoding uses ready tasks and free VMs directly.
        return None


def decode(workflow, priority, placement):
    env = DispatchEnv(workflow)
    remaining = list(priority)
    while remaining:
        free = [vm for vm in workflow.vm_ids if env.available[vm] <= env.time + EPS]
        fallback = None
        selected = None
        for task in remaining:
            if not all(parent in env.completed for parent in workflow.parents[task]):
                continue
            if fallback is None:
                fallback = task
            if placement[task] in free:
                selected = (task, placement[task])
                break
        if selected is None:
            # A ready task and free VM exist at each nonterminal event.
            vm = min(free, key=lambda v: (env.pair_projection(fallback, v)["eft_s"], v))
            selected = (fallback, vm)
        env.step(*selected)
        remaining.remove(selected[0])
    return env


def proposals(env):
    workflow = env.w
    by_vm = {vm: [] for vm in workflow.vm_ids}
    for row in env.decisions:
        by_vm[row["vm_id"]].append(row)
    ranked = []
    for row in env.decisions:
        task = row["task_id"]
        work = workflow.tasks[workflow.tindex[task]].mi
        original = workflow.vms[workflow.vindex[row["vm_id"]]]
        for vm in workflow.vms:
            saving = work * (original.price_cent_per_s / original.mips - vm.price_cent_per_s / vm.mips)
            if saving <= 1e-8:
                continue
            bookings = by_vm[vm.id]
            previous = next((r["finish_s"] for r in reversed(bookings)
                             if r["decision_order"] < row["decision_order"]), 0.0)
            following = next((r["event_s"] for r in bookings
                              if r["decision_order"] > row["decision_order"]), float("inf"))
            parents = (env.finish[p] + workflow.transfer_s(p, task, env.placement[p], vm.id)
                       for p in workflow.parents[task])
            finish = max(row["event_s"], previous, max(parents, default=0.0)) + work / vm.mips
            child_limit = min(
                (env.start[c] - workflow.transfer_s(task, c, vm.id, env.placement[c])
                 for c in workflow.children[task]), default=float("inf"))
            # Try cheap relocations with less disruption first.
            pressure = max(0.0, finish - min(workflow.deadlines[task], child_limit, following))
            ranked.append((pressure, -saving, task, vm.id))
    return sorted(ranked)


def search(env, paper, limit):
    logs = []
    steps = 0
    while len(logs) < limit and env.result()["cost_cents"] >= paper["cost_cents"]:
        before = env.result()
        priority = [row["task_id"] for row in env.decisions]
        for pressure, negative_saving, task, vm in proposals(env):
            requested = dict(env.placement)
            requested[task] = vm
            trial = decode(env.w, priority, requested)
            result = trial.result()
            steps += result["assignments"]
            accepted = (
                trial.placement[task] == vm
                and result["sla_tardiness_s"] == 0
                and result["makespan_s"] < 0.95 * paper["makespan_s"]
                and result["energy_j"] < 0.95 * paper["energy_j"]
                and result["cost_cents"] < before["cost_cents"] - 1e-8
            )
            logs.append({
                "trial": len(logs) + 1, "task": task, "before_vm": env.placement[task],
                "requested_vm": vm, "actual_vm": trial.placement[task],
                "estimated_pressure_s": pressure, "estimated_saving_cents": -negative_saving,
                "before_cost_cents": before["cost_cents"], **result, "accepted": accepted,
            })
            if accepted:
                env = trial
                break
            if len(logs) == limit:
                break
        else:
            break
        if not logs[-1]["accepted"]:
            break
    return env, logs, steps


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    schedule = BASELINE / "full/schedules" / f"{STEM}.csv"
    with schedule.open(encoding="utf-8", newline="") as file:
        original = list(csv.DictReader(file))
    priority = [row["task_id"] for row in original]
    original_vm = {row["task_id"]: row["vm_id"] for row in original}
    start = perf_counter()
    env = decode(workflow, priority, original_vm)
    baseline = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert baseline == env.result()
    assert env.placement == original_vm
    assert [row["task_id"] for row in env.decisions] == priority
    paper_source = json.loads((BASELINE / "paper-reference.json").read_text(encoding="utf-8"))
    paper = paper_source["replay_unit_means"]
    search_start = perf_counter()
    candidate, trials, steps = search(env, paper, LIMIT)
    search_wall = perf_counter() - search_start
    candidate_schedule = output / f"{STEM}_offline.csv"
    candidate.write_schedule(candidate_schedule)
    result = replay_schedule(INSTANCE, DEADLINES, candidate_schedule)
    assert result == candidate.result()
    eft = mineft.run(workflow)
    eft_path = output / "minimum_eft.csv"
    eft.write_schedule(eft_path)
    control = replay_schedule(INSTANCE, DEADLINES, eft_path)
    assert control == eft.result()
    accepted = [trial for trial in trials if trial["accepted"]]
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "offline": result[name], "previous_0025": baseline[name],
         "minimum_eft": control[name], "paper_mean": paper[name],
         "delta_vs_previous": result[name] - baseline[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in FIELDS
    ])
    settings = {
        "seed_of_starting_checkpoint": 42, "training_episodes": 0, "max_full_trials": LIMIT,
        "maximum_exclusive_makespan_s": 0.95 * paper["makespan_s"],
        "maximum_exclusive_energy_j": 0.95 * paper["energy_j"],
        "maximum_exclusive_cost_cents": paper["cost_cents"], "required_tardiness_s": 0,
    }
    summary = {
        "settings": settings, "candidate": result, "previous_0025": baseline,
        "minimum_eft": control, "paper_mean": paper,
        "seed42_baseline_sha256": hashlib.sha256(schedule.read_bytes()).hexdigest(),
        "instance_sha256": hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),
        "deadlines_sha256": hashlib.sha256(DEADLINES.read_bytes()).hexdigest(),
        "full_trials": len(trials), "trial_simulator_steps": steps,
        "changed_task_to_machine_assignments": sum(candidate.placement[t] != vm for t, vm in original_vm.items()),
        "accepted_trials": accepted, "search_wall_s": search_wall,
        "total_analysis_wall_s": perf_counter() - start, "independent_replay_passed": True,
        "goal_reached": result["cost_cents"] < paper["cost_cents"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "accepted_trials"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
