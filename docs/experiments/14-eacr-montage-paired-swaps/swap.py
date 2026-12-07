"""Explore exact pair swaps between the Montage cloud VMs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "13-eacr-montage-cost-bias"
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
STEM = "Montage_1000__seed42"
C1, C2 = "VM_C1", "VM_C2"
LIMIT = 768
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
DispatchEnv = runpy.run_path(str(PRIOR / "refine.py"))["DispatchEnv"]


def decode(workflow, priority, placement):
    env = DispatchEnv(workflow)
    remaining = list(priority)
    while remaining:
        free = {vm for vm in workflow.vm_ids if env.available[vm] <= env.time + EPS}
        task = next((task for task in remaining if placement[task] in free
                     and all(parent in env.completed for parent in workflow.parents[task])), None)
        if task is None:
            return None, len(env.decisions)
        env.step(task, placement[task])
        remaining.remove(task)
    return env, len(env.decisions)


def ranked_pairs(env, start_lane, excluded):
    workflow = env.w
    work = {task.id: task.mi for task in workflow.tasks}
    machines = {vm.id: vm for vm in workflow.vms}
    rows = {vm: [row for row in env.decisions if row["vm_id"] == vm] for vm in (C1, C2)}
    cost_gap = machines[C1].price_cent_per_s / machines[C1].mips
    cost_gap -= machines[C2].price_cent_per_s / machines[C2].mips
    next_reservation = {
        row["task_id"]: following["event_s"]
        for bookings in rows.values()
        for row, following in zip(bookings, bookings[1:])
    }

    def bounds(task, vm):
        earliest = max(
            (env.finish[p] + workflow.transfer_s(p, task, env.placement[p], vm)
             for p in workflow.parents[task]), default=0.0)
        latest = min(
            (env.start[c] - workflow.transfer_s(task, c, vm, env.placement[c])
             for c in workflow.children[task]), default=float("inf"))
        return earliest, min(latest, workflow.deadlines[task])

    limits = {(row["task_id"], destination): bounds(row["task_id"], destination)
              for src, destination in ((C1, C2), (C2, C1)) for row in rows[src]}

    def pressure(task, vm, slot):
        earliest, latest = limits[task, vm]
        finish = max(slot["event_s"], earliest) + work[task] / machines[vm].mips
        deadline = min(latest, next_reservation.get(slot["task_id"], float("inf")))
        return max(0.0, finish - deadline)

    offers = []
    for ours in rows[C1]:
        for theirs in rows[C2]:
            a, b = ours["task_id"], theirs["task_id"]
            saving = (work[a] - work[b]) * cost_gap
            if saving <= 1e-8:
                continue
            total_pressure = pressure(a, C2, theirs) + pressure(b, C1, ours)
            offers.append((total_pressure, -saving, a, b))

    lanes = (
        ("low_pressure", iter(sorted(offers))),
        ("saving_weighted", iter(sorted(offers, key=lambda x: (x[1] / (1 + x[0]), x)))),
    )
    emitted = set()
    lane = start_lane
    while True:
        label, queue = lanes[lane]
        for item in queue:
            if item[2:] not in emitted and item[2:] not in excluded:
                emitted.add(item[2:])
                yield label, item
                break
        else:
            return
        lane = 1 - lane


def explore(env, paper, limit, skip_tested_pairs):
    trials = []
    seen = set()
    while len(trials) < limit and env.result()["cost_cents"] >= paper["cost_cents"]:
        priority = [row["task_id"] for row in env.decisions]
        indices = {task: i for i, task in enumerate(priority)}
        old_cost = env.result()["cost_cents"]
        excluded = seen if skip_tested_pairs else ()
        for ranking, (pressure, minus_saving, a, b) in ranked_pairs(env, len(trials) % 2, excluded):
            seen.add((a, b))
            requested = dict(env.placement)
            requested[a], requested[b] = C2, C1
            reordered = list(priority)
            reordered[indices[a]], reordered[indices[b]] = b, a
            candidate, steps = decode(env.w, reordered, requested)
            result = candidate.result() if candidate else dict.fromkeys(METRICS)
            checks = {
                "exact_placement": candidate is not None and candidate.placement == requested,
                "better_cost": candidate is not None and result["cost_cents"] < old_cost - 1e-8,
                "zero_late": candidate is not None and result["sla_tardiness_s"] == 0,
                "time_gain_above_5pct": candidate is not None and result["makespan_s"] < 0.95 * paper["makespan_s"],
                "energy_gain_above_5pct": candidate is not None and result["energy_j"] < 0.95 * paper["energy_j"],
            }
            accepted = all(checks.values())
            trials.append({
                "trial": len(trials) + 1, "ranking": ranking, "c1_to_c2": a, "c2_to_c1": b,
                "estimated_pressure_s": pressure, "nominal_saving_cents": -minus_saving,
                "previous_cost_cents": old_cost, "simulator_steps": steps,
                **{name: result[name] for name in METRICS}, **checks, "accepted": accepted,
            })
            if len(trials) % 32 == 0:
                print(f"Trial {len(trials)}: incumbent cost {old_cost:.4f}", flush=True)
            if accepted:
                env = candidate
                break
            if len(trials) == limit:
                break
        else:
            break
        if not trials[-1]["accepted"]:
            break
    return env, trials


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output, limit, skip_tested_pairs):
    if limit < 1:
        raise ValueError("Expected a positive trial budget")
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    original = PRIOR / "results" / f"{STEM}_offline.csv"
    baseline = BASELINE / "full/schedules" / f"{STEM}.csv"
    with original.open(encoding="utf-8", newline="") as file:
        priority = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    env, _ = decode(workflow, list(priority), priority)
    previous = replay_schedule(INSTANCE, DEADLINES, original)
    assert env is not None and env.result() == previous
    assert [row["task_id"] for row in env.decisions] == list(priority)
    original_eacr = replay_schedule(INSTANCE, DEADLINES, baseline)
    paper = json.loads((BASELINE / "paper-reference.json").read_text(encoding="utf-8"))["replay_unit_means"]
    start = perf_counter()
    final, trials = explore(env, paper, limit, skip_tested_pairs)
    search_seconds = perf_counter() - start
    schedule = output / f"{STEM}_paired_swaps.csv"
    final.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert replayed == final.result()
    assert all(vm == final.placement[task] or {vm, final.placement[task]} == {C1, C2}
               for task, vm in priority.items())
    write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "paired_swaps": replayed[name], "experiment_13": previous[name],
         "eacr_0025": original_eacr[name], "paper_mean": paper[name],
         "delta_vs_experiment_13": replayed[name] - previous[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - replayed[name]) / paper[name]}
        for name in METRICS
    ])
    valid = [trial for trial in trials if trial["exact_placement"]]
    accepted = [trial for trial in trials if trial["accepted"]]
    summary = {
        "seed": 42, "training_episodes": 0, "max_trials": limit,
        "skip_tested_pairs": skip_tested_pairs,
        "result": replayed, "experiment_13": previous, "eacr_0025": original_eacr, "paper_mean": paper,
        "trials": len(trials), "complete_exact_decodes": len(valid),
        "accepted": len(accepted), "simulator_steps_in_trials": sum(t["simulator_steps"] for t in trials),
        "trials_per_ranking": {
            lane: sum(t["ranking"] == lane for t in trials)
            for lane in ("low_pressure", "saving_weighted")
        },
        "complete_candidates_below_paper_cost": sum(t["cost_cents"] < paper["cost_cents"] for t in valid),
        "rejected_constraint_counts_can_overlap": {
            key: sum(not trial[key] for trial in valid if not trial["accepted"])
            for key in ("better_cost", "zero_late", "time_gain_above_5pct", "energy_gain_above_5pct")
        },
        "changed_task_to_machine_assignments": sum(priority[t] != final.placement[t] for t in priority),
        "search_wall_s": search_seconds,
        "target_reached": (replayed["cost_cents"] < paper["cost_cents"] and replayed["sla_tardiness_s"] == 0
                           and replayed["makespan_s"] < 0.95 * paper["makespan_s"]
                           and replayed["energy_j"] < 0.95 * paper["energy_j"]),
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_13", original), ("eacr_0025", baseline), ("instance", INSTANCE), ("deadlines", DEADLINES),
        )},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--skip-tested-pairs", action="store_true")
    args = parser.parse_args()
    main(args.out, args.limit, args.skip_tested_pairs)
