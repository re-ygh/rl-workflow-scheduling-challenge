"""Screen coordinated pre-tail VM changes under a direct energy bound."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
from itertools import chain, combinations, islice, zip_longest
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "20-montage-energy-constrained-suffix"
BASELINE = PRIOR / "results/Montage_1000__seed42_energy_constrained.csv"
ENERGY = runpy.run_path(str(PRIOR / "energy_suffix.py"))
INSTANCE, DEADLINES, PAPER = (ENERGY[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
METRICS = ENERGY["METRICS"]
DispatchEnv, copy_env = ENERGY["DispatchEnv"], ENERGY["copy_env"]
read_rows, write_rows, write_json = ENERGY["read_rows"], ENERGY["write_rows"], ENERGY["write_json"]
initial_state, bounds, options = ENERGY["initial_state"], ENERGY["bounds"], ENERGY["options"]
meets_quality = ENERGY["SUFFIX"]["meets_quality"]
FIRST_EVENT_S = 200
TAIL_LENGTH = 4
MAX_GROUPS = 160
MAX_INCIDENTAL = 8
LATE_MAX_GROUPS = 192


@dataclass(frozen=True)
class Move:
    task: str
    destination: str
    decision: int
    savings: float
    pressure: float


def possible_moves(baseline, physics, late_capacity):
    workflow = baseline.w
    vms = {vm.id: vm for vm in workflow.vms}
    available = dict.fromkeys(vms, 0.0)
    moves = []
    first_event = 260 if late_capacity else FIRST_EVENT_S
    max_wait = 2.5 if late_capacity else 0
    for row in baseline.decisions[:-TAIL_LENGTH]:
        task, old, event = row["task_id"], row["vm_id"], row["event_s"]
        if event >= first_event:
            for vm, spec in vms.items():
                duration = physics.work[task] / spec.mips
                saving = physics.reference_cost[task] - duration * spec.price_cent_per_s
                if saving <= EPS or available[vm] > event + max_wait + EPS:
                    continue
                arrival = max((baseline.finish[p] + workflow.transfer_s(p, task, baseline.placement[p], vm)
                               for p in workflow.parents[task]), default=0.0)
                finish = max(event, available[vm], arrival) + duration
                if finish > workflow.deadlines[task]:
                    continue
                child_limit = min(
                    (baseline.start[c] - workflow.transfer_s(task, c, vm, baseline.placement[c])
                     for c in workflow.children[task]), default=float("inf"),
                )
                moves.append(Move(task, vm, row["decision_order"], saving, max(0.0, finish - child_limit)))
        available[old] = row["finish_s"]
    if late_capacity:
        # Preserve alternatives across VMs instead of filling the list with one destination.
        return [
            move for machine in vms
            for move in sorted((candidate for candidate in moves if candidate.destination == machine),
                               key=lambda m: (-m.savings / (1 + m.pressure), m.decision))[:8]
        ]
    return moves


def prioritized_groups(moves, late_capacity):
    def rank(group):
        saving = sum(move.savings for move in group)
        pressure = sum(move.pressure for move in group)
        return -saving / (1 + pressure), pressure, tuple((m.decision, m.destination) for m in group)

    if late_capacity:
        groups = [group for group in combinations(moves, 2)
                  if group[0].task != group[1].task and group[0].destination != group[1].destination]
        return islice(sorted(groups, key=rank), LATE_MAX_GROUPS)
    sizes = [
        sorted((group for group in combinations(moves, size) if len({m.task for m in group}) == size), key=rank)
        for size in (2, 3)
    ]
    return islice((group for group in chain.from_iterable(zip_longest(*sizes)) if group is not None), MAX_GROUPS)


def prefix_parent(baseline, length, cache):
    if length not in cache:
        env = DispatchEnv(baseline.w)
        for row in baseline.decisions[:length]:
            env.step(row["task_id"], row["vm_id"])
        cache[length] = env
    return copy_env(cache[length])


def next_prefix_action(state, desired, requested, tail):
    env = state.env
    free = [vm for vm in env.w.vm_ids if env.available[vm] <= env.time + EPS]
    fallback = None
    for task in state.remaining:
        if task in tail or any(parent not in env.completed for parent in env.w.parents[task]):
            continue
        if desired[task] in free:
            return task, desired[task], False
        if fallback is None and task not in requested:
            fallback = task
    if fallback is not None:
        vm = min(free, key=lambda machine: (env.pair_projection(fallback, machine)["eft_s"], machine))
        return fallback, vm, True
    return None


def rebuild_prefix(baseline, group, order, physics, cache):
    requested = {move.task: move.destination for move in group}
    desired = baseline.placement | requested
    tail = set(order[-TAIL_LENGTH:])
    duration = dict(physics.fastest_duration)
    pinned_energy = dict(physics.min_dynamic)
    for task, machine in requested.items():
        duration[task] = physics.work[task] / baseline.w.vms[baseline.w.vindex[machine]].mips
        pinned_energy[task] = duration[task] * physics.dynamic_per_second[machine]
    constrained = replace(physics, fastest_duration=duration, min_dynamic=pinned_energy)
    prefix_len = min(move.decision for move in group) - 1
    state = initial_state(prefix_parent(baseline, prefix_len, cache), order, constrained)
    prefix_trace = []
    incidental = 0
    while len(state.remaining) > TAIL_LENGTH:
        action = next_prefix_action(state, desired, requested, tail)
        if action is None:
            return state, prefix_trace, incidental, "no_compatible_prefix_action"
        task, vm, is_fallback = action
        incidental += is_fallback
        if incidental > MAX_INCIDENTAL:
            return state, prefix_trace, incidental, "incidental_limit"
        projection = state.env.pair_projection(task, vm)
        remaining = tuple(other for other in state.remaining if other != task)
        time_lb, late, dynamic, min_remaining, energy_lb = bounds(state, task, projection, remaining, constrained)
        if energy_lb > physics.energy_cap + 1e-7:
            return state, prefix_trace, incidental, "prefix_energy_pruned"
        if late or time_lb > physics.time_cap + EPS:
            return state, prefix_trace, incidental, "prefix_time_or_deadline_pruned"
        state.env.step(task, vm)
        state.remaining, state.dynamic_j, state.min_remaining_j = remaining, dynamic, min_remaining
        prefix_trace.append({
            "decision_order": len(state.env.decisions), "task_id": task, "vm_id": vm,
            "requested": task in requested, "incidental": is_fallback,
            "lower_bound_finish_s": time_lb, "lower_bound_energy_j": energy_lb,
        })
    assert set(state.remaining) == tail
    assert all(state.env.placement[task] == machine for task, machine in requested.items())
    return state, prefix_trace, incidental, "prefix_completed"


def optimize_tail(prefix_state, order, physics):
    counters = Counter()
    initial = initial_state(prefix_state.env, order, physics)
    states = [(initial, [])]
    for _ in range(TAIL_LENGTH):
        following = []
        for state, history in states:
            for candidate in options(state, physics, counters):
                env = copy_env(state.env)
                env.step(candidate.task, candidate.machine)
                next_state = ENERGY["State"](env, candidate.remaining, candidate.dynamic_j,
                                             candidate.min_remaining_j, candidate.reference_total_cost,
                                             candidate.signature)
                tail_trace = history + [{
                    "decision_order": len(env.decisions), "task_id": candidate.task, "vm_id": candidate.machine,
                    "lower_bound_energy_j": candidate.energy_lb,
                }]
                following.append((next_state, tail_trace))
        states = following
    feasible = [
        (state.env, history) for state, history in states
        if meets_quality(state.env.result(), physics.time_cap, physics.energy_cap)
    ]
    best = min(feasible, key=lambda candidate: candidate[0].result()["cost_cents"], default=(None, []))
    return best, counters, len(feasible)


def search(baseline, order, physics, target_cost, late_capacity):
    cache, rows = {}, []
    moves = possible_moves(baseline, physics, late_capacity)
    best = None
    for trial, group in enumerate(prioritized_groups(moves, late_capacity), 1):
        state, trace, incidental, status = rebuild_prefix(baseline, group, order, physics, cache)
        counters = Counter()
        env, tail_trace, complete = None, [], 0
        if status == "prefix_completed":
            (env, tail_trace), counters, complete = optimize_tail(state, order, physics)
            status = "valid" if env is not None else "no_feasible_tail"
        result = env.result() if env is not None else dict.fromkeys(METRICS)
        row = {
            "trial": trial, "group_size": len(group),
            "requested_placements": " ".join(f"{move.task}:{move.destination}" for move in group),
            "fixed_prefix": min(move.decision for move in group) - 1,
            "estimated_savings_cents": sum(move.savings for move in group),
            "estimated_child_pressure_s": sum(move.pressure for move in group),
            "incidental_reassignments": incidental, "rebuilt_prefix_steps": len(trace),
            "tail_branches_checked": counters["considered"], "tail_energy_pruned": counters["energy_pruned"],
            "feasible_tail_completions": complete, "status": status, **{key: result[key] for key in METRICS},
        }
        rows.append(row)
        if env is not None and (best is None or result["cost_cents"] < best[0]["cost_cents"] - EPS):
            best = row, env, trace, tail_trace
            print(f"Trial {trial}: feasible grouped change costs {result['cost_cents']:.4f} cents", flush=True)
            if result["cost_cents"] < target_cost:
                break
        if trial % 32 == 0:
            print(f"Examined {trial} grouped changes", flush=True)
    return moves, rows, best


def export_replayed(env, schedule):
    env.write_schedule(schedule)
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert result == env.result()
    return result


def main(output, late_capacity):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    reference = json.loads((PRIOR / "results/summary.json").read_text(encoding="utf-8"))["result"]
    baseline = DispatchEnv(workflow)
    for row in read_rows(BASELINE):
        baseline.step(row["task_id"], row["vm_id"])
    before = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    assert before == baseline.result() == reference
    order = [row["task_id"] for row in baseline.decisions]
    physics = ENERGY["Physics"].from_baseline(workflow, baseline, paper)
    start = perf_counter()
    moves, trials, best = search(baseline, order, physics, paper["cost_cents"], late_capacity)
    wall = perf_counter() - start
    retained = baseline
    best_changed_result = None
    if best is not None:
        row, candidate, trace, tail_trace = best
        assert candidate.decisions[:row["fixed_prefix"]] == baseline.decisions[:row["fixed_prefix"]]
        assert len(candidate.decisions) - len(tail_trace) == len(order) - TAIL_LENGTH
        best_changed_result = export_replayed(candidate, output / "Montage_1000__seed42_grouped_candidate.csv")
        write_rows(output / "prefix_energy_trace.csv", trace)
        write_rows(output / "tail_energy_trace.csv", tail_trace)
        if best_changed_result["cost_cents"] < before["cost_cents"] - EPS:
            retained = candidate
        changes = [{
            "task": task, "before_last_four": task in order[:-TAIL_LENGTH],
            "experiment_20_vm": baseline.placement[task], "new_vm": candidate.placement[task],
        } for task in order if baseline.placement[task] != candidate.placement[task]]
        write_rows(output / "changed_assignments.csv", changes)
    selected = export_replayed(retained, output / "Montage_1000__seed42_pre_tail.csv")
    write_rows(output / "moves.csv", [vars(move) for move in moves])
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "pre_tail_reallocation": selected[name], "experiment_20": before[name],
         "best_grouped_candidate": best_changed_result[name] if best_changed_result else None,
         "paper_mean": paper[name], "delta_vs_experiment_20": selected[name] - before[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - selected[name]) / paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "search_wall_s": wall,
        "max_groups": LATE_MAX_GROUPS if late_capacity else MAX_GROUPS,
        "moves": len(moves), "groups_tested": len(trials), "status_counts": dict(Counter(r["status"] for r in trials)),
        "tail_branches_checked": sum(r["tail_branches_checked"] for r in trials),
        "tail_energy_pruned": sum(r["tail_energy_pruned"] for r in trials),
        "best_group": best[0] if best else None, "goal_reached": selected["cost_cents"] < paper["cost_cents"],
        "independent_replay_passed": True, "result": selected, "experiment_20": before, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_20", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--late-capacity", action="store_true", help="Consider VMs becoming free within 2.5 seconds")
    args = parser.parse_args()
    main(args.out, args.late_capacity)
