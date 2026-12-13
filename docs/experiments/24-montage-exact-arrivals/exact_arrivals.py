"""Compare exact and conservative merge data arrivals in the experiment 23 MILP."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, milp

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "23-montage-joint-allocation"
BASELINE = PRIOR / "results/Montage_1000__seed42_lowest_cost.csv"
JOINT = runpy.run_path(str(PRIOR / "joint.py"))
INSTANCE, DEADLINES, PAPER = (JOINT[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
DispatchEnv, Rows, tail_routes = (JOINT[key] for key in ("DispatchEnv", "Rows", "tail_routes"))
read_rows, write_rows, write_json = (JOINT[key] for key in ("read_rows", "write_rows", "write_json"))
MARGIN, METRICS = JOINT["MARGIN"], JOINT["METRICS"]
IMPROVEMENT_TRIALS = ((982, "VM_C2"), (968, "VM_C2"), (900, "VM_C2"))
SOLVE_BUDGET_S = 8


def optimize(prefix, movable, tail, first, paper, time_limit, cost_cap, *, exact_arrivals):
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
        if not exact_arrivals:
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
            if exact_arrivals:
                # The EDD prefix excludes the selected finisher. When this task
                # is assigned and is not last, its transfer follows its finish.
                # Otherwise its transfer coefficient is zero and the bound is
                # already implied by the last task's arrival.
                rows.add(preceding + [(a, incoming[task]), (z, -incoming[task]), (join, -1)], -start[vm])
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

def run_trial(workflow, baseline_rows, tail, paper, fixed, first, phase, exact, output):
    prefix = DispatchEnv(workflow)
    for row in baseline_rows[:fixed]:
        prefix.step(row["task_id"], row["vm_id"])
    movable = [row["task_id"] for row in baseline_rows[fixed:-len(tail)]]
    cap = paper["cost_cents"] if phase == "target" else None
    started = perf_counter()
    solved, plan, route, routes = optimize(
        prefix, movable, tail, first, paper, SOLVE_BUDGET_S, cap, exact_arrivals=exact,
    )
    solve_wall = perf_counter() - started
    decode_error = None
    artifact = None
    metrics = dict.fromkeys(METRICS)
    if plan is not None:
        try:
            env = JOINT["decode"](prefix, plan, tail, route)
        except ValueError as exc:
            decode_error = str(exc)
            env = None
        if env is None and decode_error is None:
            decode_error = "No planned assignment is dispatchable at the current event"
        if env is not None:
            model = "exact" if exact else "conservative"
            artifact = f"{phase}-{fixed}-{first}-{model}.csv"
            schedule = output / artifact
            env.write_schedule(schedule)
            metrics = replay_schedule(INSTANCE, DEADLINES, schedule)
            if metrics != env.result():
                raise RuntimeError(f"Independent replay differs from decoded metrics in {artifact}")
    quality = (
        artifact is not None
        and metrics["sla_tardiness_s"] == 0
        and metrics["makespan_s"] < .95 * paper["makespan_s"]
        and metrics["energy_j"] < .95 * paper["energy_j"]
    )
    return {
        "phase": phase, "exact_arrivals": exact, "fixed_prefix": fixed, "first_tail_vm": first,
        "wave_tasks": len(movable), "candidate_routes": routes, "solver_status": solved.status,
        "solver_gap": getattr(solved, "mip_gap", None), "solve_wall_s": solve_wall,
        "decode_error": decode_error, "schedule": artifact, "official_quality_pass": quality,
        "official_target_pass": quality and metrics["cost_cents"] < paper["cost_cents"],
        **{metric: metrics[metric] for metric in METRICS},
    }


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    archived = json.loads((PRIOR / "results/summary.json").read_text(encoding="utf-8"))["result"]
    baseline = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    if any(baseline[metric] != archived[metric] for metric in METRICS):
        raise RuntimeError("Experiment 23 baseline did not reproduce")
    baseline_rows = read_rows(BASELINE)
    tail = [row["task_id"] for row in baseline_rows[-4:]]
    trials = []
    started = perf_counter()
    for phase, trials_in_phase in (("target", JOINT["TARGET_TRIALS"]), ("improvement", IMPROVEMENT_TRIALS)):
        for fixed, first in trials_in_phase:
            for exact in (False, True):
                row = run_trial(workflow, baseline_rows, tail, paper, fixed, first, phase, exact, output)
                row["improves_baseline"] = row["official_quality_pass"] and row["cost_cents"] < (
                    baseline["cost_cents"] - 1e-8
                )
                trials.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
    by_model = {}
    for model, exact in (("conservative", False), ("exact", True)):
        candidates = [row for row in trials if row["exact_arrivals"] == exact and row["official_quality_pass"]]
        by_model[model] = min(candidates, key=lambda row: row["cost_cents"], default=None)
    improvements = [row for row in by_model.values() if row is not None and row["improves_baseline"]]
    result = min(improvements, key=lambda row: row["cost_cents"], default=baseline)
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "best_valid": result[name], "experiment_23": baseline[name],
         "conservative": by_model["conservative"][name] if by_model["conservative"] else None,
         "exact": by_model["exact"][name] if by_model["exact"] else None, "paper_mean": paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "wall_s": perf_counter() - started,
        "scipy": scipy_version, "solve_budget_s": SOLVE_BUDGET_S, "trials": len(trials),
        "replayed_candidates": sum(row["schedule"] is not None for row in trials),
        "goal_reached": result["cost_cents"] < paper["cost_cents"], "best_by_model": by_model,
        "result": result, "experiment_23": baseline, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_23", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
