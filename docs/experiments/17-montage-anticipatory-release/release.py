"""Reassign an earlier booking to open a cheaper VM for a later dispatch."""

import argparse
from bisect import bisect_left
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "16-montage-idle-slot-placement/fallback-audit/regenerated_solve32.csv"
PAPER = ROOT.parent / "08-eacr-montage-seed42/paper-reference.json"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
LIMIT = 384
REFINE = runpy.run_path(str(ROOT.parent / "13-eacr-montage-cost-bias/refine.py"))
decode, write_rows = REFINE["decode"], REFINE["write_rows"]


@dataclass(frozen=True)
class Proposal:
    target: str
    blocker: str
    cheap: str
    destination: str
    savings: float
    pressure: float

    @property
    def key(self):
        return self.target, self.blocker, self.cheap, self.destination


def proposals(env):
    workflow = env.w
    machines = {vm.id: vm for vm in workflow.vms}
    rate = {v: vm.price_cent_per_s / vm.mips for v, vm in machines.items()}
    work = {task.id: task.mi for task in workflow.tasks}
    bookings = {v: [] for v in machines}
    for row in env.decisions:
        bookings[row["vm_id"]].append(row)
    orders = {v: [row["decision_order"] for row in rows] for v, rows in bookings.items()}

    def pressure(task, vm, event, free, next_event):
        arrival = max((env.finish[p] + workflow.transfer_s(p, task, env.placement[p], vm)
                       for p in workflow.parents[task]), default=0.0)
        finish = max(event, free, arrival) + work[task] / machines[vm].mips
        child_limit = min((env.start[c] - workflow.transfer_s(task, c, vm, env.placement[c])
                           for c in workflow.children[task]), default=float("inf"))
        return max(0.0, finish - min(next_event, workflow.deadlines[task], child_limit))

    ranked = []
    for row in env.decisions:
        task, current, event = row["task_id"], row["vm_id"], row["event_s"]
        for cheap, entries in bookings.items():
            index = bisect_left(orders[cheap], row["decision_order"])
            if rate[cheap] >= rate[current] or index == 0:
                continue
            blocked_by = entries[index - 1]
            if blocked_by["finish_s"] <= event + EPS:
                continue
            blocker = blocked_by["task_id"]
            freed = entries[index - 2]["finish_s"] if index >= 2 else 0.0
            next_cheap = entries[index]["event_s"] if index < len(entries) else float("inf")
            target_pressure = pressure(task, cheap, event, freed, next_cheap)
            for destination, other_entries in bookings.items():
                if destination == cheap:
                    continue
                saving = work[task] * (rate[current] - rate[cheap])
                saving -= work[blocker] * (rate[destination] - rate[cheap])
                if saving <= EPS:
                    continue
                slot = bisect_left(orders[destination], blocked_by["decision_order"])
                release = other_entries[slot - 1]["finish_s"] if slot else 0.0
                following = other_entries[slot]["event_s"] if slot < len(other_entries) else float("inf")
                delay = pressure(blocker, destination, blocked_by["event_s"], release, following)
                ranked.append(Proposal(task, blocker, cheap, destination, saving, target_pressure + delay))
    return ranked


def meets_quality(result, paper):
    return (
        result["sla_tardiness_s"] == 0
        and result["makespan_s"] < 0.95 * paper["makespan_s"]
        and result["energy_j"] < 0.95 * paper["energy_j"]
    )


def test_proposal(env, candidate, paper):
    prior = {row["task_id"]: row for row in env.decisions}
    requested = dict(env.placement)
    requested[candidate.target] = candidate.cheap
    requested[candidate.blocker] = candidate.destination
    trial = decode(env.w, list(prior), requested)
    final = {row["task_id"]: row for row in trial.decisions}
    target, blocker = final[candidate.target], final[candidate.blocker]
    original_event = prior[candidate.target]["event_s"]
    old_finish = prior[candidate.blocker]["finish_s"]
    cheap_free = max((row["finish_s"] for row in trial.decisions
                      if row["vm_id"] == candidate.cheap
                      and row["decision_order"] < target["decision_order"]), default=0.0)
    realized = (
        target["vm_id"] == candidate.cheap
        and blocker["vm_id"] == candidate.destination
        and blocker["decision_order"] < target["decision_order"]
        and cheap_free <= original_event + EPS
        and target["event_s"] < old_finish - EPS
    )
    result = trial.result()
    before_cost = env.result()["cost_cents"]
    accepted = realized and meets_quality(result, paper) and result["cost_cents"] < before_cost - EPS
    return trial, {
        "target": candidate.target, "blocker": candidate.blocker, "cheap_vm": candidate.cheap,
        "requested_blocker_vm": candidate.destination, "actual_blocker_vm": blocker["vm_id"],
        "original_target_vm": prior[candidate.target]["vm_id"], "actual_target_vm": target["vm_id"],
        "estimated_savings_cents": candidate.savings, "estimated_pressure_s": candidate.pressure,
        "original_target_event_s": original_event, "original_blocker_finish_s": old_finish,
        "new_target_event_s": target["event_s"], "new_cheap_vm_release_s": cheap_free,
        "new_blocker_order": blocker["decision_order"], "new_target_order": target["decision_order"],
        "release_realized": realized, "before_cost_cents": before_cost, "accepted": accepted, **result,
    }


def search(env, paper):
    seen = set()
    logs = []
    while len(logs) < LIMIT and env.result()["cost_cents"] >= paper["cost_cents"]:
        ranked = [p for p in proposals(env) if p.key not in seen]
        queues = (
            iter(sorted(ranked, key=lambda p: (p.pressure, -p.savings, p.key))),
            iter(sorted(ranked, key=lambda p: (-p.savings / (1 + p.pressure), p.key))),
        )
        while len(logs) < LIMIT:
            queue = len(logs) % 2
            candidate = next((p for p in queues[queue] if p.key not in seen), None)
            if candidate is None:
                return env, logs
            seen.add(candidate.key)
            trial, row = test_proposal(env, candidate, paper)
            logs.append({"trial": len(logs) + 1, "queue": ("pressure", "saving")[queue], **row})
            if row["accepted"]:
                env = trial
                print(f"Accepted trial {len(logs)}: {row['cost_cents']:.4f} cents", flush=True)
                break
            if len(logs) % 64 == 0:
                print(f"Simulated {len(logs)} proposals", flush=True)
    return env, logs


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    with PRIOR.open(newline="", encoding="utf-8") as file:
        original = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    baseline = replay_schedule(INSTANCE, DEADLINES, PRIOR)
    initial = decode(workflow, list(original), original)
    assert initial.result() == baseline
    assert initial.placement == original and [row["task_id"] for row in initial.decisions] == list(original)
    start = perf_counter()
    best, trials = search(initial, paper)
    wall = perf_counter() - start
    schedule = output / "Montage_1000__seed42_release.csv"
    best.write_schedule(schedule)
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert result == best.result() and meets_quality(result, paper)
    if trials:
        write_rows(output / "trials.csv", trials)
    write_rows(output / "comparison.csv", [
        {"metric": name, "release": result[name], "experiment_16": baseline[name],
         "paper_mean": paper[name], "delta_vs_experiment_16": result[name] - baseline[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "max_trials": LIMIT, "trials": len(trials),
        "realized_releases": sum(row["release_realized"] for row in trials),
        "accepted_trials": [row["trial"] for row in trials if row["accepted"]],
        "changed_machine_assignments": sum(best.placement[task] != vm for task, vm in original.items()),
        "search_wall_s": wall, "trial_simulator_steps": sum(row["assignments"] for row in trials),
        "result": result, "experiment_16": baseline, "paper_mean": paper,
        "goal_reached": result["cost_cents"] < paper["cost_cents"], "independent_replay_passed": True,
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (
            ("experiment_16", PRIOR), ("instance", INSTANCE), ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
