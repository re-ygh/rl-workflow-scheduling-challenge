"""Re-dispatch the Montage suffix with an energy bound on every search branch."""

import argparse
from collections import Counter
from copy import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "19-montage-cost-aware-suffix"
BASELINE = PRIOR / "results/Montage_1000__seed42_suffix.csv"
REFERENCE = PRIOR / "results/summary.json"
SUFFIX = runpy.run_path(str(PRIOR / "suffix.py"))
INSTANCE, DEADLINES, PAPER = (SUFFIX[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
METRICS = SUFFIX["METRICS"]
DispatchEnv, ready_shortlist = SUFFIX["DispatchEnv"], SUFFIX["ready_shortlist"]
read_rows, write_rows, write_json = SUFFIX["read_rows"], SUFFIX["write_rows"], SUFFIX["write_json"]
PREFIXES = (996, 980, 960, 925)
EXTENDED_PREFIXES = (830, 810, 760)
WIDTH = 128
SHORTLIST = 4
ENERGY_WEIGHT = 0.0025


@dataclass(frozen=True)
class Physics:
    work: dict
    fastest_duration: dict
    dynamic_per_second: dict
    min_dynamic: dict
    reference_cost: dict
    idle_power: float
    time_cap: float
    energy_cap: float

    @classmethod
    def from_baseline(cls, workflow, baseline, paper):
        machines = {vm.id: vm for vm in workflow.vms}
        work = {task.id: task.mi for task in workflow.tasks}
        dynamic = {vm.id: vm.active_w - vm.idle_w for vm in workflow.vms}
        fastest_rate = max(vm.mips for vm in workflow.vms)
        min_dynamic_per_mi = min(dynamic[vm.id] / vm.mips for vm in workflow.vms)
        cost_per_mi = {vm.id: vm.price_cent_per_s / vm.mips for vm in workflow.vms}
        return cls(
            work, {task: mi / fastest_rate for task, mi in work.items()}, dynamic,
            {task: mi * min_dynamic_per_mi for task, mi in work.items()},
            {task: work[task] * cost_per_mi[machine] for task, machine in baseline.placement.items()},
            sum(vm.idle_w for vm in machines.values()), .95 * paper["makespan_s"], .95 * paper["energy_j"],
        )


@dataclass
class State:
    env: object
    remaining: tuple
    dynamic_j: float
    min_remaining_j: float
    reference_total_cost: float
    signature: frozenset


@dataclass
class Candidate:
    parent: State
    task: str
    machine: str
    remaining: tuple
    dynamic_j: float
    min_remaining_j: float
    reference_total_cost: float
    energy_lb: float
    signature: frozenset


def copy_env(env):
    # The benchmark appends decision rows without editing earlier rows. Only its
    # mutable state containers need copying; the fixed workflow is shared.
    fork = copy(env)
    for field in ("scheduled", "completed", "available", "busy", "placement", "start", "finish", "decisions"):
        setattr(fork, field, getattr(env, field).copy())
    return fork


def initial_state(prefix, order, physics):
    remaining = tuple(task for task in order if task not in prefix.scheduled)
    return State(
        prefix, remaining, sum(physics.dynamic_per_second[vm] * busy for vm, busy in prefix.busy.items()),
        sum(physics.min_dynamic[task] for task in remaining),
        sum(physics.reference_cost.values()), frozenset(),
    )


def bounds(state, task, projection, remaining, physics):
    earliest = state.env.finish.copy()
    earliest[task] = projection["eft_s"]
    workflow = state.env.w
    now = state.env.time
    # Remaining tasks follow the baseline's topological dispatch order.
    for future in remaining:
        parent_finish = max((earliest[p] for p in workflow.parents[future]), default=now)
        earliest[future] = max(now, parent_finish) + physics.fastest_duration[future]
    makespan = max(earliest.values())
    misses_deadline = any(earliest[t] > workflow.deadlines[t] + EPS for t in (task, *remaining))
    dynamic = state.dynamic_j + projection["execution_s"] * physics.dynamic_per_second[projection["vm_id"]]
    min_remaining = state.min_remaining_j - physics.min_dynamic[task]
    energy = dynamic + max(0.0, min_remaining) + physics.idle_power * makespan
    return makespan, misses_deadline, dynamic, min_remaining, energy


def options(state, physics, counters):
    env = state.env
    free = [vm for vm in env.w.vm_ids if env.available[vm] <= env.time + EPS]
    for task in ready_shortlist(env, state.remaining, SHORTLIST):
        remaining = tuple(other for other in state.remaining if other != task)
        for vm in free:
            counters["considered"] += 1
            projection = env.pair_projection(task, vm)
            makespan, late, dynamic, min_remaining, energy = bounds(state, task, projection, remaining, physics)
            if energy > physics.energy_cap + 1e-7:
                counters["energy_pruned"] += 1
                continue
            if late or makespan > physics.time_cap + EPS:
                counters["time_or_deadline_pruned"] += 1
                continue
            cost = state.reference_total_cost + projection["cost_cents"] - physics.reference_cost[task]
            dispatch = (task, vm, env.time, projection["est_s"], projection["eft_s"])
            signature = state.signature.union((dispatch,))
            yield Candidate(state, task, vm, remaining, dynamic, min_remaining, cost, energy, signature)


def choose_beam(candidates):
    cheapest = sorted(candidates, key=lambda p: (p.reference_total_cost, p.energy_lb))
    chosen = cheapest[:WIDTH // 2]
    balanced = sorted(cheapest[WIDTH // 2:], key=lambda p: (
        p.reference_total_cost + ENERGY_WEIGHT * p.energy_lb, p.energy_lb,
    ))
    return chosen + balanced[:WIDTH - len(chosen)]


def search_window(prefix, order, physics):
    counters = Counter()
    states = [initial_state(prefix, order, physics)]
    for _ in range(len(states[0].remaining)):
        unique = {}
        for state in states:
            for candidate in options(state, physics, counters):
                unique.setdefault(candidate.signature, candidate)
        counters["beam_discarded"] += max(0, len(unique) - WIDTH)
        states = []
        for candidate in choose_beam(unique.values()):
            env = copy_env(candidate.parent.env)
            env.step(candidate.task, candidate.machine)
            counters["simulated_steps"] += 1
            states.append(State(env, candidate.remaining, candidate.dynamic_j, candidate.min_remaining_j,
                                candidate.reference_total_cost, candidate.signature))
        if not states:
            return None, counters
    qualified = [state.env for state in states
                 if SUFFIX["meets_quality"](state.env.result(), physics.time_cap, physics.energy_cap)]
    counters["feasible_completions"] = len(qualified)
    best = min(qualified, key=lambda env: env.result()["cost_cents"], default=None)
    return best, counters


def audit_selected(best, prefix_length, order, physics):
    prefix = DispatchEnv(best.w)
    for row in best.decisions[:prefix_length]:
        prefix.step(row["task_id"], row["vm_id"])
    state = initial_state(prefix, order, physics)
    audit = []
    for row in best.decisions[prefix_length:]:
        task, vm = row["task_id"], row["vm_id"]
        projection = state.env.pair_projection(task, vm)
        remaining = tuple(other for other in state.remaining if other != task)
        makespan, late, dynamic, min_remaining, energy = bounds(state, task, projection, remaining, physics)
        assert not late and makespan <= physics.time_cap + EPS and energy <= physics.energy_cap + 1e-7
        state.env.step(task, vm)
        state.remaining, state.dynamic_j, state.min_remaining_j = remaining, dynamic, min_remaining
        audit.append({
            "decision_order": row["decision_order"], "task_id": task, "vm_id": vm,
            "event_s": row["event_s"], "lower_bound_finish_s": makespan,
            "lower_bound_energy_j": energy, "energy_headroom_at_bound_j": physics.energy_cap - energy,
        })
    assert state.env.decisions == best.decisions
    assert abs(audit[-1]["lower_bound_energy_j"] - best.result()["energy_j"]) < 1e-7
    return audit


def main(output, prefixes):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["result"]
    baseline = DispatchEnv(workflow)
    for row in read_rows(BASELINE):
        baseline.step(row["task_id"], row["vm_id"])
    before = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    assert before == baseline.result() == reference
    order = [row["task_id"] for row in baseline.decisions]
    physics = Physics.from_baseline(workflow, baseline, paper)
    best, winner = baseline, None
    windows = []
    start = perf_counter()
    for prefix_length in prefixes:
        prefix = DispatchEnv(workflow)
        for row in baseline.decisions[:prefix_length]:
            prefix.step(row["task_id"], row["vm_id"])
        candidate, counts = search_window(prefix, order, physics)
        result = candidate.result() if candidate is not None else dict.fromkeys(METRICS)
        row = {"fixed_prefix": prefix_length, **{key: counts[key] for key in (
            "considered", "energy_pruned", "time_or_deadline_pruned", "beam_discarded",
            "simulated_steps", "feasible_completions",
        )}, **{key: result[key] for key in METRICS}}
        windows.append(row)
        print(json.dumps(row), flush=True)
        if candidate is not None and result["cost_cents"] < best.result()["cost_cents"] - EPS:
            best, winner = candidate, prefix_length
        if best.result()["cost_cents"] < paper["cost_cents"]:
            break
    wall = perf_counter() - start
    schedule = output / "Montage_1000__seed42_energy_constrained.csv"
    best.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert replayed == best.result() and SUFFIX["meets_quality"](replayed, physics.time_cap, physics.energy_cap)
    if winner is not None:
        assert best.decisions[:winner] == baseline.decisions[:winner]
        write_rows(output / "selected_energy_trace.csv", audit_selected(best, winner, order, physics))
    write_rows(output / "windows.csv", windows)
    write_rows(output / "comparison.csv", [
        {"metric": name, "energy_constrained": replayed[name], "experiment_19": before[name],
         "paper_mean": paper[name], "delta_vs_experiment_19": replayed[name] - before[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - replayed[name]) / paper[name]}
        for name in METRICS
    ])
    changes = [
        {"task": t, "experiment_19_vm": baseline.placement[t], "energy_constrained_vm": best.placement[t]}
        for t in order if baseline.placement[t] != best.placement[t]
    ]
    if changes:
        write_rows(output / "changed_assignments.csv", changes)
    summary = {
        "seed": 42, "training_episodes": 0, "search_wall_s": wall, "beam_width": WIDTH,
        "ready_shortlist": SHORTLIST, "energy_cap_j": physics.energy_cap, "time_cap_s": physics.time_cap,
        "winning_prefix": winner, "changed_assignments": len(changes),
        "goal_reached": replayed["cost_cents"] < paper["cost_cents"],
        "independent_replay_passed": True, "result": replayed, "experiment_19": before, "paper_mean": paper,
        "windows": windows,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_19", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--extend-suffix", action="store_true", help="Search from earlier baseline prefixes")
    args = parser.parse_args()
    main(args.out, EXTENDED_PREFIXES if args.extend_suffix else PREFIXES)
