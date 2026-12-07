"""Joint integer optimization of a parallel wave and its four-task DAG suffix."""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "22-montage-incidental-cost/results"
BASELINE = PRIOR / "Montage_1000__seed42_incidental_cost.csv"
ENERGY = runpy.run_path(str(ROOT.parent / "20-montage-energy-constrained-suffix/energy_suffix.py"))
INSTANCE, DEADLINES, PAPER = (ENERGY[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
DispatchEnv, copy_env = ENERGY["DispatchEnv"], ENERGY["copy_env"]
read_rows, write_rows, write_json = ENERGY["read_rows"], ENERGY["write_rows"], ENERGY["write_json"]
METRICS = ENERGY["METRICS"]
PREFIXES = (982, 976, 968, 956)
FIRST_MACHINES = ("VM_C2", "VM_C1")
TIME_LIMIT_S = 12
TARGET_TRIALS = ((982, "VM_C2"), (968, "VM_C2"), (940, "VM_C2"), (925, "VM_C2"),
                 (900, "VM_C2"), (925, "VM_C1"))
TARGET_LIMIT_S = 18
MARGIN = 1e-5


@dataclass(frozen=True)
class Route:
    machines: tuple
    offsets: tuple
    dynamic_j: float
    cost: float

    @property
    def objectives(self):
        return (self.cost, self.dynamic_j, *self.offsets)


class Rows:
    def __init__(self):
        self.row_ind, self.column_ind, self.values = [], [], []
        self.lower, self.upper = [], []

    def add(self, pairs, upper, lower=-np.inf):
        for column, value in pairs:
            if value:
                self.row_ind.append(len(self.upper))
                self.column_ind.append(column)
                self.values.append(value)
        self.lower.append(lower)
        self.upper.append(upper)

    def constraint(self, size):
        matrix = coo_array(
            (self.values, (np.array(self.row_ind, dtype=np.int32), np.array(self.column_ind, dtype=np.int32))),
            shape=(len(self.upper), size),
        ).tocsc()
        return LinearConstraint(matrix, self.lower, self.upper)


def tail_routes(workflow, tail, first, duration, dynamic, cost):
    candidates = []
    for rest in product(workflow.vm_ids, repeat=len(tail) - 1):
        route = (first, *rest)
        offsets = [duration[tail[0], first]]
        for i in range(1, len(tail)):
            transfer = workflow.transfer_s(tail[i - 1], tail[i], route[i - 1], route[i])
            offsets.append(offsets[-1] + transfer + duration[tail[i], route[i]])
        pairs = list(zip(tail, route))
        candidates.append(Route(route, tuple(offsets), sum(dynamic[p] for p in pairs), sum(cost[p] for p in pairs)))
    frontier = []
    for route in sorted(candidates, key=lambda route: route.objectives):
        if not any(all(a <= b for a, b in zip(other.objectives, route.objectives)) for other in frontier):
            frontier.append(route)
    return frontier


def optimize(prefix, movable, tail, first, paper, time_limit, cost_cap):
    workflow = prefix.w
    vms = {vm.id: vm for vm in workflow.vms}
    work = {task.id: task.mi for task in workflow.tasks}
    # This window model applies only to a fully ready wave followed by one serial chain.
    assert all(set(workflow.children[t]) == {tail[0]} for t in movable)
    assert all(workflow.parents[task] == [parent] for parent, task in zip(tail, tail[1:]))
    start = {vm: max(prefix.time, prefix.available[vm]) for vm in vms}
    for task, vm in product(movable, vms):
        assert all(p in prefix.completed and prefix.finish[p] +
                   workflow.transfer_s(p, task, prefix.placement[p], vm) <= start[vm] + EPS
                   for p in workflow.parents[task])

    duration = {(task, vm): work[task] / spec.mips for task in (*movable, *tail) for vm, spec in vms.items()}
    dynamic = {(task, vm): dur * (vms[vm].active_w - vms[vm].idle_w) for (task, vm), dur in duration.items()}
    cost = {(task, vm): dur * vms[vm].price_cent_per_s for (task, vm), dur in duration.items()}
    routes = tail_routes(workflow, tail, first, duration, dynamic, cost)
    pairs = list(product(movable, vms))
    assign = {pair: index for index, pair in enumerate(pairs)}
    last = {pair: len(pairs) + index for index, pair in enumerate(pairs)}
    route_ids = list(range(2 * len(pairs), 2 * len(pairs) + len(routes)))
    dispatch_horizon, join = route_ids[-1] + 1, route_ids[-1] + 2
    size = join + 1
    objective = np.zeros(size)
    for pair, index in assign.items():
        objective[index] = cost[pair]
    objective[route_ids] = [route.cost for route in routes]
    integrality = np.ones(size, dtype=int)
    integrality[[dispatch_horizon, join]] = 0
    horizon_cap = .95 * paper["makespan_s"] - MARGIN
    energy_cap = .95 * paper["energy_j"] - MARGIN
    upper = np.ones(size)
    upper[[dispatch_horizon, join]] = horizon_cap
    lower = np.zeros(size)
    known_arrivals = (prefix.finish[p] + workflow.transfer_s(p, tail[0], prefix.placement[p], first)
                      for p in workflow.parents[tail[0]] if p in prefix.scheduled)
    lower[join] = max(max(prefix.finish.values()), max(known_arrivals, default=0.0))
    rows = Rows()
    rows.add([(index, 1) for index in route_ids], 1, 1)
    for task in movable:
        rows.add([(assign[task, vm], 1) for vm in vms], 1, 1)
    for vm in vms:
        rows.add([(last[task, vm], 1) for task in movable], 1, 1)
        load = [(assign[task, vm], duration[task, vm]) for task in movable]
        penultimate = load + [(last[task, vm], -duration[task, vm]) for task in movable]
        # A busy set can finish only once every other VM has dispatched its last task.
        rows.add([(index, -value) for index, value in load] + [(dispatch_horizon, 1)], start[vm])
        rows.add(penultimate + [(dispatch_horizon, -1)], -start[vm])
        incoming = {task: workflow.transfer_s(task, tail[0], vm, first) for task in movable}
        rows.add(load + [(last[t, vm], incoming[t]) for t in movable] + [(join, -1)], -start[vm])
        rows.add(penultimate + [(join, -1)], -start[vm] - max(incoming.values()))
        ordered = sorted(movable, key=lambda task: (workflow.deadlines[task], task))
        preceding = []
        for task in ordered:
            a, z = assign[task, vm], last[task, vm]
            rows.add([(z, 1), (a, -1)], 0)
            deadline = workflow.deadlines[task]
            big_m = max(horizon_cap - deadline, 1)
            rows.add(load + [(z, big_m)], deadline + big_m - start[vm])
            preceding += [(a, duration[task, vm]), (z, -duration[task, vm])]
            rows.add(preceding + [(a, big_m), (z, -big_m)], deadline + big_m - start[vm])
    for position, task in enumerate(tail):
        rows.add([(join, 1)] + [(idx, route.offsets[position]) for idx, route in zip(route_ids, routes)],
                 min(workflow.deadlines[task], horizon_cap))
    idle = sum(vm.idle_w for vm in workflow.vms)
    prefix_dynamic = sum(prefix.busy[vm.id] * (vm.active_w - vm.idle_w) for vm in workflow.vms)
    rows.add([(join, idle)] + [(assign[pair], dynamic[pair]) for pair in pairs] +
             [(idx, route.dynamic_j + idle * route.offsets[-1]) for idx, route in zip(route_ids, routes)],
             energy_cap - prefix_dynamic)
    if cost_cap is not None:
        prefix_cost = sum(prefix.busy[vm.id] * vm.price_cent_per_s for vm in workflow.vms)
        rows.add([(index, value) for index, value in enumerate(objective)], cost_cap - prefix_cost - MARGIN)
    solved = milp(objective, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=rows.constraint(size), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if solved.x is None:
        return solved, None, None, len(routes)
    choices = {vm: [] for vm in vms}
    finishers = {}
    for task in movable:
        for vm in vms:
            if solved.x[assign[task, vm]] > .5:
                if solved.x[last[task, vm]] > .5:
                    finishers[vm] = task
                else:
                    choices[vm].append(task)
    assert sum(map(len, choices.values())) + len(finishers) == len(movable)
    for vm, tasks in choices.items():
        tasks.sort(key=lambda t: (workflow.deadlines[t], t))
        tasks.append(finishers[vm])
    selected_route = next(route for index, route in zip(route_ids, routes) if solved.x[index] > .5)
    return solved, choices, selected_route, len(routes)


def decode(prefix, assignments, tail, route):
    env = copy_env(prefix)
    queues = {vm: deque(tasks) for vm, tasks in assignments.items()}
    while any(queues.values()):
        machine = next((vm for vm, queue in queues.items() if queue and env.available[vm] <= env.time + EPS), None)
        if machine is None:
            return None
        env.step(queues[machine].popleft(), machine)
    for task, vm in zip(tail, route.machines, strict=True):
        env.step(task, vm)
    return env


def main(output, target_only):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    reference = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))["result"]
    source_rows = read_rows(BASELINE)
    baseline = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    assert baseline == reference
    tail = [row["task_id"] for row in source_rows[-4:]]
    previous = {row["task_id"]: row["vm_id"] for row in source_rows}
    start = perf_counter()
    trials = []
    best, fastest, lowest_energy = None, None, None
    settings = TARGET_TRIALS if target_only else product(PREFIXES, FIRST_MACHINES)
    budget = TARGET_LIMIT_S if target_only else TIME_LIMIT_S
    cost_cap = paper["cost_cents"] if target_only else None
    for fixed, first in settings:
        prefix = DispatchEnv(workflow)
        for row in source_rows[:fixed]:
            prefix.step(row["task_id"], row["vm_id"])
        movable = [row["task_id"] for row in source_rows[fixed:-4]]
        started = perf_counter()
        solved, plan, route, count = optimize(prefix, movable, tail, first, paper, budget, cost_cap)
        elapsed = perf_counter() - started
        env = decode(prefix, plan, tail, route) if plan is not None else None
        metrics = env.result() if env is not None else dict.fromkeys(METRICS)
        valid = env is not None and ENERGY["SUFFIX"]["meets_quality"](
            metrics, .95 * paper["makespan_s"], .95 * paper["energy_j"],
        )
        row = {
            "trial": len(trials) + 1, "fixed_prefix": fixed, "parallel_tasks": len(movable), "first_tail_vm": first,
            "tail_routes": count, "solver_status": solved.status, "solve_wall_s": elapsed,
            "solver_gap": getattr(solved, "mip_gap", None), "decoded": env is not None, "quality_pass": valid,
            "tail_route": " ".join(route.machines) if route is not None else "",
            "changed_vm_assignments": sum(env.placement[t] != old for t, old in previous.items()) if env else None,
            **{metric: metrics[metric] for metric in METRICS},
        }
        trials.append(row)
        print(json.dumps(row), flush=True)
        if valid:
            if best is None or metrics["cost_cents"] < best[0]["cost_cents"]:
                best = row, env
            if fastest is None or metrics["makespan_s"] < fastest[0]["makespan_s"]:
                fastest = row, env
            if lowest_energy is None or metrics["energy_j"] < lowest_energy[0]["energy_j"]:
                lowest_energy = row, env

    saved = {}
    for label, candidate in (("lowest_cost", best), ("fastest", fastest), ("lowest_energy", lowest_energy)):
        if candidate is None:
            continue
        row, env = candidate
        artifact = f"Montage_1000__seed42_{label}.csv"
        schedule = output / artifact
        env.write_schedule(schedule)
        metrics = replay_schedule(INSTANCE, DEADLINES, schedule)
        assert metrics == env.result()
        saved[label] = {"trial": row["trial"], "schedule": artifact, **metrics}
    result = saved.get("lowest_cost")
    if result is None or result["cost_cents"] >= baseline["cost_cents"]:
        result = {"trial": None, "schedule": "experiment_22", **baseline}
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "joint_allocation": result[name], "experiment_22": baseline[name],
         "paper_mean": paper[name], "delta_vs_experiment_22": result[name] - baseline[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]} for name in METRICS
    ])
    if best is not None:
        selected = best[1]
        changes = [{"task_id": task, "before_last_four": task not in tail,
                    "experiment_22_vm": old, "joint_vm": selected.placement[task]}
                   for task, old in previous.items() if selected.placement[task] != old]
        if changes:
            write_rows(output / "lowest_cost_changes.csv", changes)
    summary = {
        "seed": 42, "training_episodes": 0, "wall_s": perf_counter() - start, "scipy": scipy_version,
        "solve_budget_s": budget, "trials": len(trials),
        "goal_reached": result["cost_cents"] < paper["cost_cents"], "outputs": saved, "result": result,
        "experiment_22": baseline, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_22", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--target-only", action="store_true", help="Enforce the paper cost target in a wider grid")
    args = parser.parse_args()
    main(args.out, args.target_only)
