"""Independently replay and compare the archived Montage seed-42 schedules."""

import argparse
import csv
import hashlib
from inspect import getfile
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory

from benchmark.core import replay_schedule


ROOT = Path(__file__).resolve().parents[3]
INPUT = "deadline-priority-experiment/data/Montage_1000.json"
DEADLINES = "deadline-priority-experiment/deadlines/Montage_1000.csv"
EXACT_TRIALS = "docs/experiments/24-montage-exact-arrivals/results/"
EXPLICIT_SCHEDULES = {
    "docs/experiments/27-montage-early-continuation/rejected-trial-387/trial-387.csv",
    "docs/experiments/28-montage-root-tail/results/best_root_cost.csv",
    "docs/experiments/28-montage-root-tail/results/best_root_time.csv",
    "docs/experiments/28-montage-root-tail/results/best_root_energy.csv",
    "docs/experiments/28-montage-root-tail/results/control_exp23_rerun.csv",
    "docs/experiments/28-montage-root-tail/results/control_exp25.csv",
}
TARGET_COST = 3439.0
TIME_CAP = 308.3909
ENERGY_CAP = 350550.0
PRECISION = {"cost_cents": 8, "makespan_s": 8, "energy_j": 6, "sla_tardiness_s": 8}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def metric_vector(row):
    return tuple(round(row[metric], places) for metric, places in PRECISION.items())


def dominated(candidate, pool):
    return any(other != candidate and all(a <= b for a, b in zip(other, candidate)) for other in pool)

def main(ref, output):
    revision = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    evaluator = Path(getfile(replay_schedule))
    evaluator_repo_path = evaluator.relative_to(ROOT).as_posix()
    evaluator_bytes = git("show", f"{revision}:{evaluator_repo_path}")
    if evaluator_bytes != evaluator.read_bytes():
        raise ValueError(f"The live course evaluator does not match {revision}")
    recorded = git("ls-tree", "-r", "-z", "--name-only", revision, "docs/experiments")
    paths = []
    for path in recorded.decode("utf-8").split("\0"):
        name = PurePosixPath(path).name
        if name.endswith(".csv") and (
            name.startswith("Montage_1000__seed42")
            or path in EXPLICIT_SCHEDULES
            or (path.startswith(EXACT_TRIALS) and name.startswith("improvement-"))
        ):
            paths.append(path)
    if not paths:
        raise ValueError(f"No recorded seed-42 Montage schedules in {revision}")

    schedules = {}
    input_bytes, deadline_bytes = (git("show", f"{revision}:{path}") for path in (INPUT, DEADLINES))
    with TemporaryDirectory(prefix="montage-frontier-") as directory:
        instance, deadlines, schedule = (Path(directory) / name for name in ("data.json", "due.csv", "run.csv"))
        instance.write_bytes(input_bytes)
        deadlines.write_bytes(deadline_bytes)
        for path in paths:
            raw = git("show", f"{revision}:{path}")
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in schedules:
                schedule.write_bytes(raw)
                metrics = replay_schedule(instance, deadlines, schedule)
                schedules[digest] = {**metrics, "sha256": digest, "paths": []}
            schedules[digest]["paths"].append(path)

    results = sorted(schedules.values(), key=lambda row: (row["cost_cents"], row["makespan_s"]))
    pool = [row for row in results if row["makespan_s"] < TIME_CAP
            and row["energy_j"] < ENERGY_CAP and row["sla_tardiness_s"] == 0.0]
    vectors = [metric_vector(row) for row in pool]
    frontier = [row for row, vector in zip(pool, vectors) if not dominated(vector, vectors)]
    summary = {
        "revision": revision,
        "evaluator_sha256": hashlib.sha256(evaluator_bytes).hexdigest(),
        "instance_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "deadlines_sha256": hashlib.sha256(deadline_bytes).hexdigest(),
        "paths_replayed": len(paths),
        "unique_schedules_replayed": len(results),
        "quality_eligible": len(pool),
        "under_cost_target": sum(row["cost_cents"] < TARGET_COST for row in pool),
        "frontier_size": len(frontier),
        "best_cost": pool[0] if pool else None,
        "frontier": frontier,
    }

    output.mkdir(parents=True, exist_ok=False)
    with (output / "replayed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*results[0], "quality_eligible", "frontier"])
        writer.writeheader()
        for row in results:
            writer.writerow({
                **row, "paths": " | ".join(row["paths"]),
                "quality_eligible": row in pool, "frontier": row in frontier,
            })
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.ref, args.out)
