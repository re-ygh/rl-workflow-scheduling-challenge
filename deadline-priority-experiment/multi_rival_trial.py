"""Run paired development and held-out trials on separately generated DAGs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import multi_rival as policy
from analyze import METRICS, write
from benchmark import EventDrivenEnv, Workflow
from deadline_priority import DeadlineActor, DeadlineFeatures
from queue_pressure import PressureActor, PressureFeatures
import run

SETTINGS = (("interval", 0, 0), ("exposure", 0, 0), ("single", 1, 4), ("multi", 4, 4),
            ("multi_soft", 4, 1), ("multi_wide", 8, 4))


def develop(root, size, seed, communication, factor):
    instance, due = run.develop(root, size, seed, communication)
    env = EventDrivenEnv(Workflow(instance, due))
    state = env.observe()
    while not env.done:
        pair = min(state["candidates"], key=lambda p: p["eft_s"])
        state = env.step(pair["task_id"], pair["vm_id"])
    with due.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task_id", "deadline_s"))
        writer.writerows((task, factor * finish) for task, finish in env.finish.items())
    return instance, due


def fit(item):
    root, instance, due, seed, label, count, penalty = item
    if label == "interval":
        run.Actor, run.Features = DeadlineActor, DeadlineFeatures
    elif label == "exposure":
        run.Actor, run.Features = PressureActor, PressureFeatures
    else:
        policy.configure(count, penalty)
    record = run.execute((instance, due, "development", seed, f"{instance.stem}__seed{seed}.csv",
                          "full", 20, root / label), "interval")
    return {"arm": label, "seed": seed, "count": count, "penalty": penalty,
            **{metric: record[metric] for metric in METRICS}, "train_s": record["train_s"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", choices=[s[0] for s in SETTINGS[2:]])
    args = parser.parse_args()
    root = Path("local-runs") / ("multi-rival-holdout" if args.holdout else "multi-rival-development")
    settings = [s for s in SETTINGS if s[0] in ("interval", "exposure", args.holdout)] if args.holdout else SETTINGS
    tasks = []
    for i in range(12 if args.holdout else 8):
        seed = (19201 if args.holdout else 19101) + i
        size = (60, 120, 180, 240)[i % 4]
        communication = (2, 15, 45, 100)[(i + i // 4) % 4]
        factor = (.9, 1.05, 1.15)[i % 3]
        instance, due = develop(root, size, seed, communication, factor)
        tasks.extend((root, instance, due, seed, *s) for s in settings)
    with ProcessPoolExecutor(max_workers=9) as pool:
        rows = list(pool.map(fit, tasks))
    write(root / "metrics.csv", rows)


if __name__ == "__main__":
    main()

