"""Reconstruct the only continuation offer whose cost fell below the paper mean."""

import argparse
import json
from pathlib import Path
import runpy

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
TRIAL_NUMBER = 387
CONTINUATION = runpy.run_path(str(ROOT / "continue_search.py"))
EARLY = CONTINUATION["EARLY"]
Proposal = EARLY["CHAIN"]["RELEASE"]["Proposal"]
INSTANCE, DEADLINES, PAPER = (EARLY[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
BASELINE, csv_rows = CONTINUATION["BASELINE"], CONTINUATION["csv_rows"]


def main(trials_file, output):
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    placements = {row["task_id"]: row["vm_id"] for row in csv_rows(BASELINE)}
    env = EARLY["decode"](Workflow(INSTANCE, DEADLINES), list(placements), placements)
    trials = csv_rows(trials_file)
    target = next((row for row in trials if int(row["trial"]) == TRIAL_NUMBER), None)
    if target is None:
        raise ValueError(f"Trial {TRIAL_NUMBER} is absent from {trials_file}")
    target_step = int(target["incumbent_step"])
    for row in trials:
        trial_id = int(row["trial"])
        # A winner changes the incumbent only after the other offers in its batch.
        if trial_id != TRIAL_NUMBER and (row["accepted"] != "True" or int(row["incumbent_step"]) >= target_step):
            continue
        proposal = Proposal(
            row["target"], row["blocker"], row["cheap_vm"], row["requested_blocker_vm"],
            float(row["estimated_savings_cents"]), float(row["estimated_pressure_s"]),
        )
        candidate, evidence = EARLY["test_proposal"](env, proposal, paper)
        assert all(evidence[field] == float(row[field]) for field in EARLY["METRICS"])
        if trial_id == TRIAL_NUMBER:
            break
        env = candidate
    else:
        raise ValueError(f"Trial {TRIAL_NUMBER} is absent from {trials_file}")

    output.mkdir()
    schedule = output / "trial-387.csv"
    candidate.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert replayed == candidate.result()
    late = [
        {"task": t, "vm": candidate.placement[t], "original_vm": env.placement[t],
         "deadline_s": candidate.w.deadlines[t], "incumbent_finish_s": env.finish[t],
         "candidate_finish_s": candidate.finish[t],
         "late_by_s": candidate.finish[t] - candidate.w.deadlines[t]}
        for t in candidate.w.task_ids if candidate.finish[t] > candidate.w.deadlines[t] + EPS
    ]
    assert abs(sum(item["late_by_s"] for item in late) - replayed["sla_tardiness_s"]) <= EPS
    diagnosis = {"trial": TRIAL_NUMBER, "accepted": False, "official_replay": replayed,
                 "failed_gate": "zero tardiness", "late_tasks": late,
                 "cost_headroom_cents": paper["cost_cents"] - replayed["cost_cents"]}
    with (output / "diagnosis.json").open("x", encoding="utf-8") as file:
        json.dump(diagnosis, file, indent=2)
        file.write("\n")
    print(json.dumps(diagnosis, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=ROOT / "results/trials.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.trials, args.out)
