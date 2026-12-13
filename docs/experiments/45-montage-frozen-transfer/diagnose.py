"""Locate deadline misses in recorded consecutive dispatch states, without policy changes."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[2] / "deadline-priority-experiment"
sys.path.insert(0, str(ENGINE))

from benchmark.core import EventDrivenEnv, Workflow


def diagnose(result, root):
    name = result["instance"]
    workflow = Workflow(ENGINE / "data" / f"{name}.json", ENGINE / "deadlines" / f"{name}.csv")
    env = EventDrivenEnv(workflow)
    state = env.observe()
    late = same_task_fixable = other_task_on_time = 0
    total_gap = total_late = blocked_late = ready_late = reserved_or_running_late = 0.0
    with (root / result["schedule"]).open(encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file):
            task, machine = record["task_id"], record["vm_id"]
            candidates = state["candidates"]
            selected = next(row for row in candidates if (row["task_id"], row["vm_id"]) == (task, machine))
            actual = selected["immediate_tardiness_s"]
            if actual > 0:
                late += 1
                best_machine = min(row["immediate_tardiness_s"] for row in candidates if row["task_id"] == task)
                same_task_fixable += best_machine == 0
                other_task_on_time += any(row["task_id"] != task and row["immediate_tardiness_s"] == 0
                                          for row in candidates)
                total_gap += actual - best_machine
                total_late += actual
                due = workflow.deadlines[task]
                ready_at = max((env.finish[parent] for parent in workflow.parents[task]), default=0.0)
                lag_at_readiness = max(0.0, ready_at - due)
                lag_at_dispatch = max(0.0, env.time - due)
                blocked_late += lag_at_readiness
                ready_late += lag_at_dispatch - lag_at_readiness
                reserved_or_running_late += actual - lag_at_dispatch
            state = env.step(task, machine)
    if not env.done or not math.isclose(total_late, float(result["sla_tardiness_s"]), abs_tol=1e-8):
        raise ValueError(f"{name}: late-event diagnostics do not match schedule replay.")
    return {"late_tasks": late, "fixable_same_task": same_task_fixable,
            "another_ready_task_on_time": other_task_on_time,
            "same_task_immediate_gap_s": total_gap, "total_tardiness_s": total_late,
            "late_at_readiness_s": blocked_late, "late_in_ready_queue_s": ready_late,
            "late_after_dispatch_s": reserved_or_running_late}


def main(root, output):
    with (root / "per_run.csv").open(encoding="utf-8", newline="") as file:
        runs = list(csv.DictReader(file))
    by_instance = {}
    for run in runs:
        previous = by_instance.setdefault(run["instance"], run)
        if previous["schedule_sha256"] != run["schedule_sha256"]:
            raise ValueError("This diagnostic expects deterministic repeats of each topology.")
    groups = defaultdict(list)
    for run in by_instance.values():
        groups[run["group"]].append(diagnose(run, root))

    stats = []
    for group, rows in groups.items():
        total = {field: sum(row[field] for row in rows) for field in rows[0]}
        ratio = total["same_task_immediate_gap_s"] / max(1e-15, total["total_tardiness_s"])
        if not math.isclose(sum(total[name] for name in (
            "late_at_readiness_s", "late_in_ready_queue_s", "late_after_dispatch_s",
        )), total["total_tardiness_s"], rel_tol=1e-12):
            raise ValueError(f"{group}: deadline phases do not sum to the official aggregate.")
        stats.append({"group": group, "unique_topologies": len(rows), **total,
                      "before_dispatch_share_pct": 100 * (
                          total["late_at_readiness_s"] + total["late_in_ready_queue_s"]
                      ) / max(1e-15, total["total_tardiness_s"]),
                      "same_task_immediate_share_of_tardiness_pct": 100 * ratio})
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.results, args.out)
