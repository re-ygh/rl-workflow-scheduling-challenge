"""Re-dispatch the Montage suffix using prices and live ready/free pairs."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "18-montage-sequential-release/results"
BASELINE = PRIOR / "Montage_1000__seed42_sequential_release.csv"
PAPER = ROOT.parent / "08-eacr-montage-seed42/paper-reference.json"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
REFINE = runpy.run_path(str(ROOT.parent / "13-eacr-montage-cost-bias/refine.py"))
DispatchEnv, write_rows = REFINE["DispatchEnv"], REFINE["write_rows"]
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
CUTOFFS = (260, 237, 219, 200, 100, 0)
WIDTHS = (4, 12)
COST_WEIGHTS = (0, 0.4, 1.4, 4, 10)
SWITCH_PENALTIES = (0.25, 1.0, 3.0)
PRIMARY_GRID = CUTOFFS, WIDTHS, COST_WEIGHTS, SWITCH_PENALTIES
REFINEMENT_GRID = (259, 261, 257, 263, 255, 266, 252, 269), (4, 8), (0.2, 0.4, 0.7), (1, 2, 3)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def unit_rates(workflow):
    return {vm.id: vm.price_cent_per_s / vm.mips for vm in workflow.vms}


def diagnose(env, cost_log, chain, time_cap, energy_cap):
    workflow = env.w
    rates = unit_rates(workflow)
    work = {task.id: task.mi for task in workflow.tasks}
    free_at = dict.fromkeys(workflow.vm_ids, 0.0)
    reservations = Counter()
    idle_after_200 = Counter()
    free_cheaper_pairs = fitting_pairs = 0
    fitted_tasks = set()
    for row in env.decisions:
        task, current, event = row["task_id"], row["vm_id"], row["event_s"]
        for vm in workflow.vm_ids:
            if rates[vm] >= rates[current] or free_at[vm] > event + EPS:
                continue
            free_cheaper_pairs += 1
            arrival = max((env.finish[p] + workflow.transfer_s(p, task, env.placement[p], vm)
                           for p in workflow.parents[task]), default=0.0)
            vm_spec = workflow.vms[workflow.vindex[vm]]
            finish = max(event, arrival) + work[task] / vm_spec.mips
            child_latest = min((env.start[c] - workflow.transfer_s(task, c, vm, env.placement[c])
                                for c in workflow.children[task]), default=float("inf"))
            if finish <= min(workflow.deadlines[task], child_latest):
                fitting_pairs += 1
                fitted_tasks.add(task)
        idle_after_200[current] += max(0.0, event - max(200, free_at[current]))
        reservations[current] += row["finish_s"] - event
        free_at[current] = row["finish_s"]
    idle_after_200.update({vm: time_cap - max(200, end) for vm, end in free_at.items()})

    cuts = [
        row for row in cost_log if row["release_realized"] == "True"
        and float(row["cost_cents"]) < float(row["before_cost_cents"]) - EPS
    ]
    savings = [float(row["cost_before_cents"]) - float(row["cost_cents"]) for row in chain]
    return {
        "median_accepted_savings_cents": median(savings),
        "total_accepted_savings_cents": sum(savings),
        "top_three_accepted_savings_cents": sum(sorted(savings)[-3:]),
        "cheaper_realized_proposals": len(cuts),
        "cheaper_realized_but_late": sum(float(row["sla_tardiness_s"]) > 0 for row in cuts),
        "cheaper_realized_over_time": sum(float(row["makespan_s"]) >= time_cap for row in cuts),
        "cheaper_realized_over_energy": sum(float(row["energy_j"]) >= energy_cap for row in cuts),
        "cheaper_free_vm_pairs_at_baseline_dispatch": free_cheaper_pairs,
        "pairs_fitting_deadline_and_baseline_child_starts": fitting_pairs,
        "distinct_tasks_with_fitting_pairs": len(fitted_tasks),
        "vm": {
            vm: {"cost_cents_per_1000_mi": 1000 * rates[vm], "reserved_s": reservations[vm],
                 "free_s_until_time_cap": time_cap - reservations[vm],
                 "free_s_after_200_until_time_cap": idle_after_200[vm]}
            for vm in workflow.vm_ids
        },
    }


def ready_shortlist(env, remaining, width):
    ready = []
    for task in remaining:
        if all(parent in env.completed for parent in env.w.parents[task]):
            ready.append(task)
            if len(ready) == width:
                break
    return ready


def dispatch_suffix(prefix, reference, cash_score, time_cap, width, weight, switch_penalty):
    env = prefix.fork()
    workflow = env.w
    remaining = [task for task in reference if task not in env.scheduled]
    while remaining:
        ready = ready_shortlist(env, remaining, width)
        free = [vm for vm in workflow.vm_ids if env.available[vm] <= env.time + EPS]
        first_event = reference[ready[0]]["event_s"]
        best_key, best_pair = None, None
        for task in ready:
            old = reference[task]
            order_penalty = 0.8 * (old["event_s"] - first_event)
            latest = min(workflow.deadlines[task], time_cap)
            for vm in free:
                finish = env.pair_projection(task, vm)["eft_s"]
                delay_penalty = 0.6 * max(0.0, finish - old["finish_s"])
                score = order_penalty + delay_penalty + weight * cash_score[task, vm]
                score += switch_penalty * (vm != old["vm_id"])
                key = (max(0.0, finish - latest), score, finish, task, vm)
                if best_key is None or key < best_key:
                    best_key, best_pair = key, (task, vm)
        env.step(*best_pair)
        remaining.remove(best_pair[0])
    return env


def meets_quality(result, time_cap, energy_cap):
    return (
        result["sla_tardiness_s"] == 0
        and result["makespan_s"] < time_cap
        and result["energy_j"] < energy_cap
    )


def search(workflow, baseline, paper, grid):
    time_cap, energy_cap = 0.95 * paper["makespan_s"], 0.95 * paper["energy_j"]
    rates = unit_rates(workflow)
    mid_rate, mid_work = median(rates.values()), median(t.mi for t in workflow.tasks)
    cash_score = {(task.id, vm): (rate - mid_rate) * (task.mi - mid_work)
                  for task in workflow.tasks for vm, rate in rates.items()}
    reference = {row["task_id"]: row for row in baseline.decisions}
    base_cost = incumbent_cost = baseline.result()["cost_cents"]
    best_env, cheapest = baseline, None
    best_row = None
    rows = []
    cutoffs, widths, weights, penalties = grid
    for cutoff in cutoffs:
        prefix = DispatchEnv(workflow)
        for row in baseline.decisions:
            if row["event_s"] >= cutoff:
                break
            prefix.step(row["task_id"], row["vm_id"])
        for width, weight, penalty in product(widths, weights, penalties):
            proposal = dispatch_suffix(prefix, reference, cash_score, time_cap, width, weight, penalty)
            result = proposal.result()
            quality = meets_quality(result, time_cap, energy_cap)
            row = {
                "trial": len(rows) + 1, "prefix_cutoff_s": cutoff, "fixed_prefix_assignments": len(prefix.decisions),
                "shortlist": width, "cost_weight": weight, "switch_penalty": penalty,
                "quality_pass": quality, "improved_vs_experiment_18": result["cost_cents"] < base_cost - EPS,
                "changed_vm_assignments": sum(proposal.placement[t] != baseline.placement[t] for t in reference),
                **result,
            }
            rows.append(row)
            if cheapest is None or result["cost_cents"] < cheapest[0]["cost_cents"]:
                cheapest = row, proposal
            if quality and result["cost_cents"] < incumbent_cost - EPS:
                best_env, best_row = proposal, row
                incumbent_cost = result["cost_cents"]
                print(f"Trial {row['trial']} improved the feasible cost to {incumbent_cost:.4f}", flush=True)
                if incumbent_cost < paper["cost_cents"]:
                    return best_env, best_row, cheapest, rows
        print(f"Finished cutoff {cutoff} s ({len(rows)} proposals)", flush=True)
    return best_env, best_row, cheapest, rows


def export_replayed(env, path):
    env.write_schedule(path)
    replayed = replay_schedule(INSTANCE, DEADLINES, path)
    assert replayed == env.result()
    return replayed


def main(output, refine):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    reference = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))["result"]
    baseline = DispatchEnv(workflow)
    for row in read_rows(BASELINE):
        baseline.step(row["task_id"], row["vm_id"])
    before = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    assert before == baseline.result() == reference
    analysis = diagnose(baseline, read_rows(PRIOR / "trials.csv"), read_rows(PRIOR / "accepted_chain.csv"),
                        0.95 * paper["makespan_s"], 0.95 * paper["energy_j"])
    write_json(output / "diagnosis.json", analysis)
    start = perf_counter()
    grid = REFINEMENT_GRID if refine else PRIMARY_GRID
    best, selected, (cheapest, cheapest_env), trials = search(workflow, baseline, paper, grid)
    wall = perf_counter() - start
    result = export_replayed(best, output / "Montage_1000__seed42_suffix.csv")
    if best is not cheapest_env:
        export_replayed(cheapest_env, output / "Montage_1000__seed42_lowest_cost_trial.csv")
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "cost_aware_suffix": result[name], "experiment_18": before[name],
         "paper_mean": paper[name], "delta_vs_experiment_18": result[name] - before[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "search_wall_s": wall, "full_proposals": len(trials),
        "suffix_steps": sum(row["assignments"] - row["fixed_prefix_assignments"] for row in trials),
        "quality_passes": sum(row["quality_pass"] for row in trials),
        "proposals_below_cost_target": sum(row["cost_cents"] < paper["cost_cents"] for row in trials),
        "selected": selected, "cheapest_proposal": cheapest,
        "goal_reached": result["cost_cents"] < paper["cost_cents"],
        "independent_replay_passed": True, "result": result, "experiment_18": before, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("baseline", BASELINE), ("experiment_18_trials", PRIOR / "trials.csv"),
            ("experiment_18_chain", PRIOR / "accepted_chain.csv"),
            ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--refine-near-260", action="store_true", help="Run the follow-up grid near 260 seconds")
    args = parser.parse_args()
    main(args.out, args.refine_near_260)
