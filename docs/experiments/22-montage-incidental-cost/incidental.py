"""Screen groups by realized prefix cost and reduce costly incidental dispatches."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "21-montage-pre-tail-reallocation"
BASELINE = PRIOR / "results/Montage_1000__seed42_pre_tail.csv"
REFERENCE = PRIOR / "results/summary.json"
GROUPED = runpy.run_path(str(PRIOR / "reallocate.py"))
INSTANCE, DEADLINES, PAPER = (GROUPED[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
METRICS = GROUPED["METRICS"]
DispatchEnv, read_rows, write_rows, write_json = (
    GROUPED[key] for key in ("DispatchEnv", "read_rows", "write_rows", "write_json")
)
ENERGY = GROUPED["ENERGY"]
TAIL_LENGTH = GROUPED["TAIL_LENGTH"]
SHORTLIST = 6
MAX_COST_FINALISTS = 48
MAX_BALANCED_FINALISTS = 16


def choose_action(state, desired, requested, tail, baseline_rows, physics):
    env = state.env
    ready_fallback = []
    free = [vm for vm in env.w.vm_ids if env.available[vm] <= env.time + EPS]
    for task in state.remaining:
        if task in tail or any(parent not in env.completed for parent in env.w.parents[task]):
            continue
        if desired[task] in free:
            return [(task, desired[task], False, env.pair_projection(task, desired[task]))]
        if task not in requested and len(ready_fallback) < SHORTLIST:
            ready_fallback.append(task)
    if not ready_fallback:
        return []
    origin_event = baseline_rows[ready_fallback[0]]["event_s"]
    ranked = []
    for task in ready_fallback:
        for vm in free:
            projection = env.pair_projection(task, vm)
            extra_cost = projection["cost_cents"] - physics.reference_cost[task]
            finish_penalty = 0.1 * max(0.0, projection["eft_s"] - baseline_rows[task]["finish_s"])
            order_penalty = 0.15 * max(0.0, baseline_rows[task]["event_s"] - origin_event)
            key = extra_cost + finish_penalty + order_penalty, projection["eft_s"], task, vm
            ranked.append((key, (task, vm, True, projection)))
    return [action for _, action in sorted(ranked)]


def rebuild_aware(baseline, group, order, physics, cache, baseline_rows):
    requested = {move.task: move.destination for move in group}
    desired = baseline.placement | requested
    tail = set(order[-TAIL_LENGTH:])
    duration, pinned_energy = dict(physics.fastest_duration), dict(physics.min_dynamic)
    for task, machine in requested.items():
        duration[task] = physics.work[task] / baseline.w.vms[baseline.w.vindex[machine]].mips
        pinned_energy[task] = duration[task] * physics.dynamic_per_second[machine]
    constrained = replace(physics, fastest_duration=duration, min_dynamic=pinned_energy)
    first = min(move.decision for move in group) - 1
    state = GROUPED["initial_state"](GROUPED["prefix_parent"](baseline, first, cache), order, constrained)
    trace = []
    incidentals = 0
    while len(state.remaining) > TAIL_LENGTH:
        actions = choose_action(state, desired, requested, tail, baseline_rows, constrained)
        if not actions:
            return state, trace, incidentals, "no_compatible_prefix_action"
        rejection = "prefix_time_or_deadline_pruned"
        for task, vm, incidental, projection in actions:
            if incidental and incidentals == GROUPED["MAX_INCIDENTAL"]:
                rejection = "incidental_limit"
                break
            remaining = tuple(other for other in state.remaining if other != task)
            time_lb, late, dynamic, min_remaining, energy_lb = GROUPED["bounds"](
                state, task, projection, remaining, constrained,
            )
            if energy_lb > physics.energy_cap + 1e-7:
                rejection = "prefix_energy_pruned"
                continue
            if late or time_lb > physics.time_cap + EPS:
                continue
            state.env.step(task, vm)
            state.remaining, state.dynamic_j, state.min_remaining_j = remaining, dynamic, min_remaining
            incidentals += incidental
            trace.append({
                "decision_order": len(state.env.decisions), "task_id": task, "vm_id": vm,
                "requested": task in requested, "incidental": incidental,
                "lower_bound_finish_s": time_lb, "lower_bound_energy_j": energy_lb,
            })
            break
        else:
            return state, trace, incidentals, rejection
        if rejection == "incidental_limit":
            return state, trace, incidentals, rejection
    assert set(state.remaining) == tail
    assert all(state.env.placement[task] == machine for task, machine in requested.items())
    return state, trace, incidentals, "prefix_completed"


def prefix_expense(env, requested, old_placement, cost_rates, physics):
    totals = Counter()
    into_c1 = 0
    for task, vm in env.placement.items():
        old = old_placement[task]
        if old == vm:
            continue
        key = "requested" if task in requested else "incidental_c1" if vm == "VM_C1" else "other_incidental"
        totals[key] += physics.work[task] * (cost_rates[vm] - cost_rates[old])
        into_c1 += key == "incidental_c1"
    return {
        "requested_delta_cents": totals["requested"],
        "incidental_c1_delta_cents": totals["incidental_c1"],
        "other_incidental_delta_cents": totals["other_incidental"],
        "net_prefix_delta_cents": sum(totals.values()),
        "incidental_moves_into_c1": into_c1,
    }


def paired_groups(baseline, physics):
    groups = {}
    for delayed in (False, True):
        moves = GROUPED["possible_moves"](baseline, physics, delayed)
        for group in GROUPED["prioritized_groups"](moves, delayed):
            signature = tuple(sorted((move.task, move.destination) for move in group))
            groups.setdefault(signature, group)
    return list(groups.values())


def finalists(completed, tail_reference_time):
    def key(candidate):
        row, state, _ = candidate
        return row["net_prefix_delta_cents"], state.env.time, row["group"]

    cost_order = sorted(completed, key=key)
    balanced_order = sorted(completed, key=lambda item: (
        item[0]["net_prefix_delta_cents"] + 0.35 * max(0.0, item[1].env.time - tail_reference_time),
        *key(item),
    ))
    taken = set()
    for ranked, limit in ((cost_order, MAX_COST_FINALISTS), (balanced_order, MAX_BALANCED_FINALISTS)):
        count = 0
        for row, state, trace in ranked:
            signature = tuple((d["task_id"], d["vm_id"], d["event_s"]) for d in state.env.decisions)
            if signature in taken:
                continue
            taken.add(signature)
            yield row, state, trace
            count += 1
            if count == limit:
                break


def evaluate_policy(label, baseline, order, physics, groups, cache, output):
    baseline_rows = {row["task_id"]: row for row in baseline.decisions}
    rates = {vm.id: vm.price_cent_per_s / vm.mips for vm in baseline.w.vms}
    rows, completed = [], []
    for index, group in enumerate(groups, 1):
        if label == "aware":
            state, trace, incidental, status = rebuild_aware(baseline, group, order, physics, cache, baseline_rows)
        else:
            state, trace, incidental, status = GROUPED["rebuild_prefix"](baseline, group, order, physics, cache)
        plan = {move.task: move.destination for move in group}
        row = {
            "group": index, "requested_placements": " ".join(f"{task}:{vm}" for task, vm in plan.items()),
            "fixed_prefix": min(move.decision for move in group) - 1, "prefix_status": status,
            "rebuilt_prefix_steps": len(trace), "incidental_reassignments": incidental,
            "nominal_savings_cents": sum(move.savings for move in group),
            **prefix_expense(state.env, plan, baseline.placement, rates, physics),
            "finalist": None, "tail_status": "not_searched", "tail_branches_checked": 0, "tail_energy_pruned": 0,
            **dict.fromkeys(METRICS),
        }
        rows.append(row)
        if status == "prefix_completed":
            completed.append((row, state, trace))
        if index % 64 == 0:
            print(f"{label}: rebuilt {index}/{len(groups)} groups", flush=True)

    best = None
    tail_reference_time = baseline.decisions[-TAIL_LENGTH]["event_s"]
    for position, (row, state, trace) in enumerate(finalists(completed, tail_reference_time), 1):
        (env, tail_trace), counters, eligible = GROUPED["optimize_tail"](state, order, physics)
        row.update(finalist=position, tail_status="valid" if eligible else "no_feasible_tail",
                   tail_branches_checked=counters["considered"], tail_energy_pruned=counters["energy_pruned"])
        if env is None:
            continue
        result = env.result()
        row.update({name: result[name] for name in METRICS})
        if best is None or result["cost_cents"] < best[0]["cost_cents"] - EPS:
            best = row, env, trace, tail_trace
    write_rows(output / f"{label}_groups.csv", rows)
    stats = {
        "prefix_status_counts": dict(Counter(row["prefix_status"] for row in rows)),
        "prefixes_with_incidental_c1": sum(row["incidental_moves_into_c1"] > 0 for row in rows
                                          if row["prefix_status"] == "prefix_completed"),
        "tail_status_counts": dict(Counter(row["tail_status"] for row in rows)),
        "tail_energy_pruned": sum(row["tail_energy_pruned"] for row in rows),
        "best_group": best[0] if best else None,
    }
    if best is not None:
        row, env, trace, tail_trace = best
        assert env.decisions[:row["fixed_prefix"]] == baseline.decisions[:row["fixed_prefix"]]
        stats["replay"] = GROUPED["export_replayed"](env, output / f"Montage_1000__seed42_{label}.csv")
        write_rows(output / f"{label}_prefix_energy_trace.csv", trace)
        write_rows(output / f"{label}_tail_energy_trace.csv", tail_trace)
        changes = [{"task_id": task, "before_last_four": task in order[:-TAIL_LENGTH],
                    "experiment_21_vm": baseline.placement[task], "new_vm": env.placement[task]}
                   for task in order if env.placement[task] != baseline.placement[task]]
        if changes:
            write_rows(output / f"{label}_changes.csv", changes)
        print(f"{label}: best feasible cost {row['cost_cents']:.4f} cents", flush=True)
    return stats, best


def main(output):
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
    physics = ENERGY["Physics"].from_baseline(workflow, baseline, paper)
    groups = paired_groups(baseline, physics)
    cache = {}
    start = perf_counter()
    control, _ = evaluate_policy("control", baseline, order, physics, groups, cache, output)
    aware, best = evaluate_policy("aware", baseline, order, physics, groups, cache, output)
    wall = perf_counter() - start
    retained = best[1] if best is not None and best[0]["cost_cents"] < before["cost_cents"] - EPS else baseline
    result = GROUPED["export_replayed"](retained, output / "Montage_1000__seed42_incidental_cost.csv")
    write_rows(output / "comparison.csv", [
        {"metric": name, "incidental_cost": result[name], "experiment_21": before[name],
         "aware_candidate": aware.get("replay", {}).get(name), "control_candidate": control.get("replay", {}).get(name),
         "paper_mean": paper[name], "delta_vs_experiment_21": result[name] - before[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "groups_per_policy": len(groups), "search_wall_s": wall,
        "control": control, "aware": aware, "result": result, "experiment_21": before, "paper_mean": paper,
        "goal_reached": result["cost_cents"] < paper["cost_cents"], "independent_replay_passed": True,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_21", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
