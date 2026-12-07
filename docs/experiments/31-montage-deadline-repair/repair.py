"""Repair the solitary deadline miss in the replayed Montage continuation offer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy

from benchmark.core import Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
ROUND_27 = ROOT.parent / "27-montage-early-continuation"
REJECTED = ROUND_27 / "rejected-trial-387/trial-387.csv"
DIAGNOSIS = ROUND_27 / "rejected-trial-387/diagnosis.json"
CONTROL = ROUND_27 / "results/Montage_1000__seed42_early_continuation.csv"
CONTROL_SUMMARY = ROUND_27 / "results/summary.json"
SWAP = runpy.run_path(str(ROOT.parent / "14-eacr-montage-paired-swaps/swap.py"))
INSTANCE, DEADLINES, METRICS = (SWAP[key] for key in ("INSTANCE", "DEADLINES", "METRICS"))
decode, write_rows = SWAP["decode"], SWAP["write_rows"]
PAPER = ROOT.parent / "08-eacr-montage-seed42/paper-reference.json"
MAX_PROPOSALS = 3


def read_schedule(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}


def move_earlier(order, task, anchor):
    priority = [item for item in order if item != task]
    priority.insert(priority.index(anchor), task)
    return priority


def swap_positions(order, task, anchor):
    priority = order.copy()
    i, j = priority.index(task), priority.index(anchor)
    priority[i], priority[j] = priority[j], priority[i]
    return priority


def meets_quality(metrics, paper):
    return (
        metrics["sla_tardiness_s"] == 0
        and metrics["makespan_s"] < 0.95 * paper["makespan_s"]
        and metrics["energy_j"] < 0.95 * paper["energy_j"]
    )


def main(output, mode):
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    diagnosis = json.loads(DIAGNOSIS.read_text(encoding="utf-8"))
    previous = json.loads(CONTROL_SUMMARY.read_text(encoding="utf-8"))
    workflow = Workflow(INSTANCE, DEADLINES)
    rejected = replay_schedule(INSTANCE, DEADLINES, REJECTED)
    control = replay_schedule(INSTANCE, DEADLINES, CONTROL)
    if rejected != diagnosis["official_replay"] or control != previous["result"] or not meets_quality(control, paper):
        raise RuntimeError("Experiment 27 inputs differ from their independently replayed summaries")
    [late] = diagnosis["late_tasks"]
    task, machine = late["task"], late["vm"]
    placements = read_schedule(REJECTED)
    order = list(placements)
    original, _ = decode(workflow, order, placements)
    if original is None or list(original.placement.items()) != list(placements.items()) or original.result() != rejected:
        raise RuntimeError("Unmodified dispatch priorities did not reproduce trial 387")
    if task != "ID00196" or machine != "VM_C2" or placements[task] != machine:
        raise RuntimeError("Unexpected target for the preregistered repair")
    blockers = [item for item in order[:order.index(task)] if placements[item] == machine]
    output.mkdir()
    rows = []
    selected = None
    change_order = move_earlier if mode == "insert" else swap_positions

    for offset, anchor in enumerate(reversed(blockers[-MAX_PROPOSALS:]), 1):
        changed, steps = decode(workflow, change_order(order, task, anchor), placements)
        metrics = dict.fromkeys(METRICS)
        schedule_name = ""
        accepted = False
        if changed is not None:
            schedule_name = f"proposal-{offset}.csv"
            schedule = output / schedule_name
            changed.write_schedule(schedule)
            metrics = replay_schedule(INSTANCE, DEADLINES, schedule)
            if metrics != changed.result() or changed.placement != placements or metrics["cost_cents"] != rejected["cost_cents"]:
                raise RuntimeError("A proposal changed VM assignment, cost or independent replay")
            accepted = meets_quality(metrics, paper) and metrics["cost_cents"] < paper["cost_cents"]
        rows.append({
            "trial": offset, "task": task, "promoted_before": anchor, "machine": machine,
            "steps": steps, "schedule": schedule_name, "accepted": accepted,
            "task_finish_s": changed.finish[task] if changed is not None else None,
            "anchor_finish_s": changed.finish[anchor] if changed is not None else None,
            "task_deadline_s": workflow.deadlines[task], "anchor_deadline_s": workflow.deadlines[anchor],
            **{metric: metrics[metric] for metric in METRICS},
        })
        if accepted:
            selected = {
                "trial": offset, "schedule": schedule_name, "metrics": metrics,
                "changed_vm_assignments_vs_rejected": sum(changed.placement[t] != old for t, old in placements.items()),
                "changed_dispatch_positions_vs_rejected": sum(a != b for a, b in zip(order, changed.placement, strict=True)),
                "changed_finish_times_vs_rejected": sum(original.finish[t] != changed.finish[t] for t in placements),
                "maximum_finish_shift_s": max(abs(original.finish[t] - changed.finish[t]) for t in placements),
            }
            break

    result = selected["metrics"] if selected is not None else control
    write_rows(output / "trials.csv", rows)
    write_rows(output / "comparison.csv", [
        {"metric": name, "repair": result[name], "valid_control": control[name], "rejected_source": rejected[name],
         "paper_mean": paper[name], "delta_vs_valid_control": result[name] - control[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]} for name in METRICS
    ])
    sources = {"trial_387": REJECTED, "trial_387_diagnosis": DIAGNOSIS, "valid_control": CONTROL,
               "control_summary": CONTROL_SUMMARY, "workflow": INSTANCE, "deadlines": DEADLINES, "paper": PAPER}
    summary = {
        "seed": 42, "training_episodes": 0, "max_proposals": MAX_PROPOSALS, "trials": len(rows), "mode": mode,
        "rejected_source_official_replay": rejected, "valid_control_official_replay": control,
        "baseline_order_reproduced": True, "goal_reached": selected is not None, "selected": selected,
        "paper_mean": paper, "result": result,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in sources.items()},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("insert", "swap"), default="insert")
    args = parser.parse_args()
    main(args.out, args.mode)
