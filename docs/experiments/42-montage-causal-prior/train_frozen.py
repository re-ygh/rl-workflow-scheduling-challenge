"""Run or restore one frozen Montage reward-trained policy search."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "deadline-priority-experiment"
sys.path.insert(0, str(ENGINE))

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule


MODEL = runpy.run_path(str(Path(__file__).with_name("idle_search.py")))
IdleAware = MODEL["IdleAware"]
rollout = MODEL["rollout"]
INSTANCE = ENGINE / MODEL["INSTANCE"]
DEADLINES = ENGINE / MODEL["DEADLINES"]
TARGETS = MODEL["TARGETS"]
METRICS = MODEL["METRICS"]
FEATURE_VERSION = "idle-aware-causal-9"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def eligible(result):
    return all(result[name] < float(TARGETS[i]) for i, name in enumerate(METRICS) if name != "cost_cents")


def write_trace(features, weights, log):
    env = EventDrivenEnv(features.w)
    state = env.observe()
    pairs = 0
    with gzip.open(log, "wt", encoding="utf-8") as file:
        while not env.done:
            candidates = state["candidates"]
            idx = len(env.scheduled)
            expected = len(state["ready_tasks"]) * len(state["free_vms"])
            scores = features.scores(state, weights, idx)
            if len(scores) != len(candidates) or len(scores) != expected:
                raise ValueError(f"unscored feasible pair at decision {idx}")
            pair = candidates[max(range(expected), key=scores.__getitem__)]
            free = len(state["free_vms"])
            ready = len(state["ready_tasks"])
            influence = weights[8] * (free / len(env.w.vms)) ** 3 / ready
            coefficients = np.array([1.0, weights[2], weights[0] + weights[1] * idx / features.count + influence,
                                     weights[3] + weights[4]])
            file.write(json.dumps({
                "decision_idx": idx, "event_time": env.time, "n_ready": ready, "n_free": free,
                "n_feasible": expected, "n_scored": expected, "action_mask_count": 0,
                "selected": {"task_id": pair["task_id"], "vm_id": pair["vm_id"]},
                "weights": (coefficients / coefficients.sum()).tolist(),
                "candidates": [{
                    "task_id": p["task_id"],
                    "vm_id": p["vm_id"],
                    "score": value,
                    # Same optimistic path-risk feature used in the actor.
                    "forecast": (p["eft_s"] - env.time) / features.duration_scale
                                * (1.0 + features.path[p["task_id"]]),
                } for p, value in zip(candidates, scores, strict=True)],
            }, allow_nan=False, separators=(",", ":")) + "\n")
            pairs += len(scores)
            state = env.step(pair["task_id"], pair["vm_id"])
    return env, pairs


def train(features, config, seed, output):
    center = np.asarray(config["weights"], dtype=float)
    scale = np.asarray(config["log_scale"], dtype=float)
    if (center.shape != (9,) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all()
            or np.any(center <= 0) or np.any(scale <= 0) or config["episodes"] < 2):
        raise ValueError("invalid frozen training region")
    random = np.random.default_rng(seed)
    trials = config["episodes"]
    new_weights = center * np.exp(random.normal(0.0, scale, size=(trials - 1, len(center))))
    weights = np.vstack((center, new_weights))
    if len(np.unique(weights, axis=0)) != trials:
        raise ValueError("expected distinct candidate parameter vectors")

    best_cost = float("inf")
    best_index = None
    best_outcome = None
    training_pairs = 0
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for index, vector in enumerate(weights, 1):
            env, pairs = rollout(features, vector.tolist())
            outcome = env.result()
            training_pairs += pairs
            qualifies = eligible(outcome)
            log.write(json.dumps({
                "seed": seed, "episode": index, "steps": outcome["assignments"], "scored_pairs": pairs,
                "updates": 0, "selection_eligible": qualifies,
                "origin": "development_incumbent" if index == 1 else "seeded_proposal",
                "parameters": vector.tolist(), **outcome,
            }, allow_nan=False) + "\n")
            if index == 1 and not qualifies:
                raise ValueError("shared development incumbent did not replay within the frozen constraints")
            if qualifies and outcome["cost_cents"] < best_cost:
                best_cost, best_index, best_outcome = outcome["cost_cents"], index, outcome

    return weights[best_index - 1].tolist(), best_outcome, {
        "episodes": trials, "real_training_steps": trials * len(features.w.tasks),
        "gradient_updates": 0, "training_scored_pairs": training_pairs,
        "evaluated_weight_vectors": trials, "fresh_proposals": trials - 1,
        "prior_development_episodes": config["prior_development_episodes"],
        "selected_episode": best_index,
        "selected_origin": "development_incumbent" if best_index == 1 else "seeded_proposal",
    }


def main(seed, config_path, output, checkpoint):
    config = json.loads(config_path.read_bytes())
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    features = IdleAware(Workflow(INSTANCE, DEADLINES))
    keys = {
        "seed": seed, "config_sha256": digest(config_path), "data_sha256": digest(INSTANCE),
        "deadlines_sha256": digest(DEADLINES), "feature_version": FEATURE_VERSION,
    }
    started = perf_counter()
    if checkpoint is None:
        weights, training_outcome, budget = train(features, config, seed, output)
        torch.save({**keys, "weights": weights, "training_outcome": training_outcome, "budget": budget},
                   output / "checkpoint.pt")
    else:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if any(saved[key] != value for key, value in keys.items()):
            raise ValueError("checkpoint differs from requested seed, config, inputs or runtime model")
        weights, training_outcome, budget = saved["weights"], saved["training_outcome"], saved["budget"]
    training_s = perf_counter() - started
    started = perf_counter()
    env, pairs = write_trace(features, weights, output / "trace.jsonl.gz")
    schedule = output / "schedule.csv"
    env.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if env.result() != replayed or replayed != training_outcome:
        raise ValueError("greedy model differs from its unmodified training replay")
    record = {
        **keys, **replayed, "budget": budget, "training_wall_s": training_s if checkpoint is None else 0.0,
        "inference_wall_s": perf_counter() - started, "evaluated_pairs": pairs,
        "trained": checkpoint is None, "forecast_kind": "optimistic_normalized_descendant_path_risk",
        "policy_kind": "episodic_parameter_search",
    }
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    main(args.seed, args.config, args.out, args.checkpoint)
