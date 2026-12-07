"""Search an idle-capacity-sensitive continuation of the development actor."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np


SMALL = runpy.run_path(str(Path(__file__).with_name("train.py")))
Featurizer = SMALL["Featurizer"]
Workflow = SMALL["Workflow"]
INSTANCE = SMALL["INSTANCE"]
DEADLINES = SMALL["DEADLINES"]
METRICS = SMALL["METRICS"]
rollout = SMALL["rollout"]
score = SMALL["score"]
reference_scale = SMALL["reference_scale"]
replay_schedule = SMALL["replay_schedule"]

BASE_SCALE = (0.65, 0.85, 1.0, 1.15)
IDLE_WEIGHT = (0.0, 0.12, 0.3, 0.6, 0.9, 1.25, 1.8, 2.8)


class IdleAware(Featurizer):
    def scores(self, state, weights, step):
        values = super().scores(state, weights, step)
        influence = (
            float(weights[8]) * (len(state["free_vms"]) / len(self.w.vms)) ** 3
            / len(state["ready_tasks"])
        )
        return [
            value - influence * self.work[candidate["task_id"]] * self.opportunity_cost[candidate["vm_id"]]
            for value, candidate in zip(values, state["candidates"], strict=True)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    features = IdleAware(Workflow(INSTANCE, DEADLINES))
    reference = reference_scale(features.w)
    history = []
    best = None
    best_weights = None
    for base_scale, idle_weight in product(BASE_SCALE, IDLE_WEIGHT):
        model = [*prior["weights"], idle_weight]
        for j in (0, 1, 7):
            model[j] *= base_scale
        env, pairs = rollout(features, model)
        outcome = env.result()
        history.append({"base_cost_scale": base_scale, "idle_weight": idle_weight,
                        "pairs": pairs, **outcome})
        if best is None or score(outcome, reference) < score(best, reference):
            best, best_weights = outcome, model
            print(f"base={base_scale} idle={idle_weight} best={best}", flush=True)

    final, scored_pairs = rollout(features, best_weights, audit=True)
    name = f"Montage_1000__seed{prior['seed']}.csv"
    schedule = args.out / name
    final.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if final.result() != replayed or replayed != best:
        raise ValueError("final replay and training result differ")
    record = {
        "seed": prior["seed"], "training_episodes": len(history),
        "training_pairs": sum(row["pairs"] for row in history),
        "evaluated_pairs": scored_pairs, "weights": best_weights,
        "baseline": prior["replay"], "replay": replayed,
        "selection_objective": score(replayed, reference),
        "training_wall_s": perf_counter() - started,
    }
    (args.out / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with (args.out / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
