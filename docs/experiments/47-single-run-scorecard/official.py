"""Official 45-run plan: 20 training episodes per instance and seed, then greedy inference.

Episode 1 runs the development prior. Episodes 2-10 sample around it, episodes
11-20 sample around the best policy so far (a two-stage cross-entropy search).
Selection uses the same instance-relative objective as development; no printed
result enters training or selection. The chosen weights are then executed
greedily, written as a schedule and replayed by the released evaluator.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import actor as A  # noqa: E402

from benchmark.core import Workflow, replay_schedule  # noqa: E402
from rlsched.baselines import mineft  # noqa: E402

HERE = Path(__file__).resolve().parent
EPISODES, FIRST_STAGE, SIGMA = 20, 10, (0.5, 0.25)
SEEDS = (42, 1042, 2042, 3042, 4042)


def plan():
    runs = []
    for g in ("s1_big_tasks500_vms5_ccr1p0", "s2_big_tasks750_vms7_ccr1p0", "s3_big_tasks1000_vms5_ccr10p0"):
        runs += [(f"{g}_rep{k}", 42 + 1000 * (k - 1)) for k in range(1, 11)]
    runs += [(f"{name}_1000", seed) for name in ("CyberShake", "Inspiral", "Montage") for seed in SEEDS]
    return runs


def train(job):
    stem, seed, out = job
    instance, deadlines = Path(f"data/{stem}.json"), Path(f"deadlines/{stem}.csv")
    prior = json.loads((HERE / "prior.json").read_text())
    selection = prior["selection"]
    started = perf_counter()
    workflow = Workflow(instance, deadlines)
    features = A.CostAware(workflow)
    scale = A.reference(workflow, mineft.run(workflow).result())
    rng = np.random.default_rng(seed)
    center = np.log(prior["weights"])
    best, ledger, pairs = None, [], 0
    for episode in range(1, EPISODES + 1):
        if episode == 1:
            latent = center
        else:
            anchor = center if episode <= FIRST_STAGE else best[1]
            latent = rng.normal(anchor, SIGMA[episode > FIRST_STAGE])
        env, scored = A.rollout(features, np.exp(latent))
        pairs += scored
        result = env.result()
        value = A.objective(result, scale, selection)
        ledger.append(dict(episode=episode, objective=value, **result, latent=latent.tolist()))
        if best is None or value < best[0]:
            best = (value, latent.copy(), result)
    training_s = perf_counter() - started
    started = perf_counter()
    weights = np.exp(best[1])
    env, evaluated = A.rollout(features, weights)
    name = f"{stem}__seed{seed}"
    schedule = out / "schedules" / f"{name}.csv"
    env.write_schedule(schedule)
    replayed = replay_schedule(instance, deadlines, schedule)
    if replayed != env.result() or replayed != best[2]:
        raise ValueError(f"{name}: greedy inference differs from the selected training episode")
    record = dict(instance=stem, seed=seed, **replayed, weights=weights.tolist(), training_episodes=EPISODES,
                  training_steps=EPISODES * len(workflow.tasks), training_scored_pairs=pairs,
                  evaluated_pairs=evaluated, selected_episode=int(np.argmin([r["objective"] for r in ledger])) + 1,
                  training_s=training_s, inference_s=perf_counter() - started, gradient_updates=0,
                  forks=0, reference_minimum_eft_runs=1)
    (out / "records" / f"{name}.json").write_text(json.dumps(record, indent=1))
    with (out / "training" / f"{name}.jsonl").open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in ledger)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "official")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    for sub in ("schedules", "records", "training"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(stem, seed, args.out) for stem, seed in plan() if args.only in stem]
    with Pool(args.workers) as pool:
        records = pool.map(train, jobs)
    keys = ["instance", "seed", *A.METRICS, "selected_episode", "training_s", "inference_s"]
    with (args.out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
