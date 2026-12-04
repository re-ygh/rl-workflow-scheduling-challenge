"""Check every logged action against every score and the emitted schedule."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from benchmark.batch_validate import evaluation_plan
from benchmark.core import EventDrivenEnv, Workflow


def audit(file, schedule, workflow):
    env = EventDrivenEnv(workflow)
    state = env.observe()
    count = 0
    with gzip.open(file, "rt", encoding="utf-8") as trace, schedule.open(newline="") as output:
        for index, (line, row) in enumerate(zip(trace, csv.DictReader(output), strict=True)):
            event = json.loads(line)
            scores = event["scores"]
            pairs = {(task, vm) for task, vm, _ in scores}
            physical_pairs = {(c["task_id"], c["vm_id"]) for c in state["candidates"]}
            if (pairs != physical_pairs or event["n_ready"] != len(state["ready_tasks"])
                    or event["n_free"] != len(state["free_vms"])
                    or event["action_mask_count"] != 0):
                raise ValueError(f"{file} event {index}: scores do not match benchmark candidates")
            expected = event["n_ready"] * event["n_free"]
            if not (len(pairs) == len(scores) == event["n_feasible"] == event["n_scored"] == expected):
                raise ValueError(f"{file} event {index}: coverage mismatch")
            if not all(math.isfinite(score) for _, _, score in scores):
                raise ValueError(f"{file} event {index}: nonfinite score")
            selected = (event["selected_task"], event["selected_vm"])
            strongest = tuple(max(scores, key=lambda score: score[2])[:2])
            if not (index == event["decision_idx"] == int(row["decision_order"]) - 1
                    and selected == strongest == (row["task_id"], row["vm_id"])
                    and math.isclose(event["event_time"], float(row["event_s"]))
                    and math.isclose(env.time, float(row["event_s"]))):
                raise ValueError(f"{file} event {index}: wrong selected action")
            if not math.isclose(sum(event["weights"]), 1.0, abs_tol=1e-6):
                raise ValueError(f"{file} event {index}: invalid preferences")
            state = env.step(*selected)
            count += 1
    if not count or not env.done:
        raise ValueError(f"Incomplete evidence: {file}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    schedules = sorted((run / "schedules").glob("*.csv"))
    if not schedules:
        parser.error("No schedules found")
    plan = {filename: path for path, _, _, filename in evaluation_plan("data")}
    decisions = 0
    for schedule in schedules:
        instance = plan[schedule.name]
        workflow = Workflow(instance, Path("deadlines") / f"{instance.stem}.csv")
        decisions += audit(run / "evidence" / f"{schedule.stem}.jsonl.gz", schedule, workflow)
    print(f"Audited {decisions} full-set greedy decisions across {len(schedules)} schedules")
