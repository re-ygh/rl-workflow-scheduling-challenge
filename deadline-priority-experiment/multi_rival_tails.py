"""Identify where extra tardiness accumulates in each matched schedule."""
import argparse
import csv
import json
from pathlib import Path

from analyze import write
from benchmark.batch_validate import evaluation_plan
from run import ROOT


def breakdown(path, due, parents):
    with path.open(newline="") as stream:
        tasks = {r["task_id"]: r for r in csv.DictReader(stream)}
    result = {}
    for tid, row in tasks.items():
        ready = max((float(tasks[p]["finish_s"]) for p in parents[tid]), default=0.0)
        event, start, finish = (float(row[k]) for k in ("event_s", "start_s", "finish_s"))
        points = [max(0.0, x - due[tid]) for x in (ready, event, start, finish)]
        result[tid] = (points[-1], points[0], points[1]-points[0], points[2]-points[1],
                       points[3]-points[2])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, top = [], []
    columns = ("tardiness_s", "before_ready_s", "ready_to_assign_s", "assign_to_start_s", "execution_s")
    for instance, group, seed, name in evaluation_plan(ROOT / "data"):
        graph = json.loads(instance.read_text(encoding="utf-8"))
        parents = {t["task_id"]: [] for t in graph["tasks"]}
        for edge in graph["edges"]:
            parents[edge["dst"]].append(edge["src"])
        with (ROOT / "deadlines" / instance.with_suffix(".csv").name).open(newline="") as stream:
            due = {r["task_id"]: float(r["deadline_s"]) for r in csv.DictReader(stream)}
        path_new = args.output / "schedules" / name
        path_old = ROOT / "pressure-results" / "schedules" / name
        new = breakdown(path_new, due, parents)
        old = breakdown(path_old, due, parents)
        ids = dict(group=group, instance=instance.stem, seed=seed)
        for arm, data in (("reservation", new), ("exposure", old)):
            summary.append(dict(**ids, arm=arm, **dict(zip(columns, map(sum, zip(*data.values()))))))
        for tid in sorted(new, key=lambda t: old[t][0]-new[t][0])[:5]:
            top.append(dict(**ids, task=tid, **{"new_"+k:v for k,v in zip(columns,new[tid])},
                            **{"old_"+k:v for k,v in zip(columns,old[tid])}))
    write(args.output / "tardiness_components.csv", summary)
    write(args.output / "tasks_with_largest_regressions.csv", top)


if __name__ == "__main__":
    main()

