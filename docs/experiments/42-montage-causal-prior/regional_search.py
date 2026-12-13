"""Train a new idle-aware scoring actor inside a predeclared search region."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from analysis.audit import audit
from benchmark.core import EventDrivenEnv, Workflow, replay_schedule


IDLE = runpy.run_path(str(Path(__file__).with_name("idle_search.py")))
IdleAware = IDLE["IdleAware"]
INSTANCE, DEADLINES = IDLE["INSTANCE"], IDLE["DEADLINES"]
rollout, score = IDLE["rollout"], IDLE["score"]
reference_scale = IDLE["reference_scale"]
DEFAULT_SCALE = (0.11,) * 8 + (0.40,)


def evidence(features, weights, log):
    env = EventDrivenEnv(features.w)
    state = env.observe()
    pairs = 0
    with gzip.open(log, "wt", encoding="utf-8") as file:
        while not env.done:
            candidates = state["candidates"]
            idx = len(env.scheduled)
            scores = features.scores(state, weights, idx)
            pair = candidates[max(range(len(scores)), key=scores.__getitem__)]
            free = len(state["free_vms"])
            ready = len(state["ready_tasks"])
            influence = weights[8] * (free / len(env.w.vms)) ** 3 / ready
            coefficients = np.array([1.0, weights[2], weights[0] + weights[1] * idx / features.count + influence,
                                     weights[3] + weights[4]])
            file.write(json.dumps({
                "decision_idx": idx, "event_time": env.time, "n_ready": ready, "n_free": free,
                "n_feasible": len(candidates), "n_scored": len(scores), "action_mask_count": 0,
                "selected_task": pair["task_id"], "selected_vm": pair["vm_id"],
                "weights": (coefficients / coefficients.sum()).tolist(),
                "scores": [[p["task_id"], p["vm_id"], x] for p, x in zip(candidates, scores, strict=True)],
            }, allow_nan=False, separators=(",", ":")) + "\n")
            pairs += len(scores)
            state = env.step(pair["task_id"], pair["vm_id"])
    return env, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    center_bytes = args.center.read_bytes()
    configuration = json.loads(center_bytes)
    center = configuration["weights"]
    scale = configuration.get("log_scale", DEFAULT_SCALE)
    rng = np.random.default_rng(args.seed)
    features = IdleAware(Workflow(INSTANCE, DEADLINES))
    reference = reference_scale(features.w)
    history = []
    best = None
    best_weights = None
    policy_weights = center * np.exp(rng.normal(0.0, scale, size=(args.episodes, len(center))))
    for trial, weights in enumerate(policy_weights, 1):
        params = weights.tolist()
        env, pairs = rollout(features, params)
        outcome = env.result()
        history.append({"trial": trial, "pairs": pairs, **outcome, **{f"parameter_{j}": v for j, v in enumerate(params)}})
        if best is None or score(outcome, reference) < score(best, reference):
            best, best_weights = outcome, params
            print(f"trial={trial} best={best}", flush=True)

    schedules = args.out / "schedules"
    logs = args.out / "evidence"
    schedules.mkdir()
    logs.mkdir()
    name = f"Montage_1000__seed{args.seed}"
    log = logs / f"{name}.jsonl.gz"
    schedule = schedules / f"{name}.csv"
    final, scored_pairs = evidence(features, best_weights, log)
    final.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    decisions = audit(log, schedule, features.w)
    if final.result() != replayed or replayed != best:
        raise ValueError("final replay and training result differ")
    record = {
        "seed": args.seed, "training_episodes": len(history),
        "training_pairs": sum(row["pairs"] for row in history),
        "evaluated_pairs": scored_pairs, "audited_decisions": decisions,
        "weights": best_weights, "log_scale": list(scale),
        "center_sha256": hashlib.sha256(center_bytes).hexdigest(),
        "replay": replayed,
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
