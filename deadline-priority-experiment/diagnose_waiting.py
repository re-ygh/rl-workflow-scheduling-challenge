"""Attribute baseline tardiness to time before and after VM assignment."""

import argparse
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "baseline-waiting.csv")
    args = parser.parse_args()
    baseline = ROOT / "pressure-results" / "submission-2026-11-30"

    result = []
    for run in read_rows(baseline / "validated_metrics.csv"):
        instance, group, seed = (run[key] for key in ("instance", "group", "seed"))
        stem = f"{instance}__seed{seed}"
        due = {row["task_id"]: float(row["deadline_s"])
               for row in read_rows(ROOT / "deadlines" / f"{instance}.csv")}
        first_seen_ready = {}
        with gzip.open(baseline / "traces" / f"{stem}.jsonl.gz", "rt", encoding="utf-8") as trace:
            for line in trace:
                event = json.loads(line)
                for task in event["ready_tasks"]:
                    first_seen_ready.setdefault(task, event["event_s"])
        before_seen_ready = before_assignment = total = 0.0
        for row in read_rows(baseline / "schedules" / f"{stem}.csv"):
            task = row["task_id"]
            before_seen_ready += max(0.0, first_seen_ready[task] - due[task])
            before_assignment += max(0.0, float(row["event_s"]) - due[task])
            total += max(0.0, float(row["finish_s"]) - due[task])
        result.append((instance, group, seed, before_seen_ready, before_assignment, total))

    with args.output.open("x", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        # The first decision that sees a task ready may follow its actual
        # release if all VMs were busy. Keep that distinction in the header.
        writer.writerow(("instance", "group", "seed", "before_first_ready_observation_s",
                         "before_assignment_s", "total_tardiness_s"))
        writer.writerows(result)


if __name__ == "__main__":
    main()
