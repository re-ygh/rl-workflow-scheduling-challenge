"""Generate independent development DAGs and fit the shared starting policy.

The development graphs are drawn from broad ranges (task size, fan-in, VM speed,
power and price); no official input, due date or printed result is read.
Due dates follow the course rule: 1.10 x the minimum-EFT finish time.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import actor as A  # noqa: E402

from benchmark.core import Workflow  # noqa: E402
from rlsched.baselines import mineft  # noqa: E402

HERE = Path(__file__).resolve().parent
# Selection weights over (makespan, energy, cost, tardiness), relative to minimum-EFT.
SELECTION = (1.0, 1.0, 4.0, 0.3)
CASES = [  # (tasks, generator seed, communication scale, size profile)
    (300, 47001, 1.0, "uniform"), (500, 47002, 1.0, "uniform"), (400, 47003, 10.0, "uniform"),
    (600, 47004, 0.5, "uniform"), (400, 47005, 1.0, "heavy_tail"), (500, 47006, 3.0, "heavy_tail"),
    (400, 47007, 1.0, "narrow"), (300, 47008, 5.0, "narrow"),
]
GENERATIONS, POPULATION, ELITE = 16, 12, 4


def generate(out, n, seed, comm, profile):
    rng = np.random.default_rng(seed)
    if profile == "uniform":
        mi = rng.uniform(5.5e6, 14.5e6, n)
    elif profile == "heavy_tail":
        mi = np.exp(rng.normal(np.log(2e4), 1.4, n))
    else:
        mi = rng.uniform(1.0e4, 1.4e4, n)
    width = int(rng.integers(8, 40))
    layer = np.sort(rng.integers(0, max(2, n // width), n))
    layer[0] = 0
    edges = {}
    for child in range(n):
        earlier = np.flatnonzero(layer < layer[child])
        if len(earlier) == 0:
            continue
        recent = earlier[layer[earlier] >= layer[child] - 2]
        pool = recent if len(recent) else earlier
        for parent in rng.choice(pool, size=min(len(pool), int(rng.integers(1, 4))), replace=False):
            edges[int(parent), child] = float(rng.uniform(500, 2000) * comm)
    n_vm = int(rng.integers(5, 8))
    n_cloud = int(rng.integers(1, 3))
    vms = []
    for j in range(n_vm):
        cloud = j < n_cloud
        mips = rng.uniform(8000, 20000) if cloud else rng.uniform(2300, 6000)
        active = rng.uniform(260, 420) if cloud else rng.uniform(60, 200)
        price = rng.uniform(1.5, 6.0) if cloud else rng.uniform(0.5, 2.0)
        vms.append(dict(vm_id=f"VM{j}", layer="cloud" if cloud else "fog", mips=mips,
                        p_active_w=active, p_idle_w=0.7 * active, price_cent_per_s=price))
    instance = out / f"dev_{n}_{seed}.json"
    instance.write_text(json.dumps(dict(
        scenario="development", vms=vms,
        tasks=[dict(task_id=f"T{i}", mi=float(m)) for i, m in enumerate(mi)],
        edges=[dict(src=f"T{u}", dst=f"T{v}", data_kb=kb) for (u, v), kb in edges.items()],
        net_profile=dict(bw_mbps=dict(fog_fog=rng.uniform(60, 300), fog_cloud=rng.uniform(50, 140),
                                      cloud_cloud=rng.uniform(600, 900))))), encoding="utf-8")
    deadlines = instance.with_suffix(".csv")
    # Placeholder due dates let the parser build the workflow for calibration.
    with deadlines.open("w", newline="") as f:
        csv.writer(f).writerows([("task_id", "deadline_s"), *((f"T{i}", 1.0) for i in range(n))])
    env = mineft.run(Workflow(instance, deadlines))
    with deadlines.open("w", newline="") as f:
        csv.writer(f).writerows([("task_id", "deadline_s"),
                                 *((f"T{i}", 1.10 * env.finish[f"T{i}"]) for i in range(n))])
    return instance, deadlines


def load(paths):
    w = Workflow(*paths)
    return A.CostAware(w), A.reference(w, mineft.run(w).result())


def evaluate(args):
    paths, latent = args
    features, scale = load(paths)
    env, _ = A.rollout(features, np.exp(latent))
    return A.objective(env.result(), scale, SELECTION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "development")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    cases = [generate(data, *case) for case in CASES]
    start = json.loads((A.ROOT / "docs/experiments/42-montage-causal-prior/frozen-causal-config.json").read_text())
    mean = np.r_[np.log(start["weights"]), -3.0, -3.0]
    sigma = np.full(A.N_WEIGHTS, 1.0)
    rng = np.random.default_rng(47100)
    best, ledger = None, []
    with Pool(args.workers) as pool:
        for generation in range(GENERATIONS):
            batch = rng.normal(mean, sigma, (POPULATION, A.N_WEIGHTS))
            batch[0] = mean if best is None else best[1]
            jobs = [(c, lat) for lat in batch for c in cases]
            values = np.array(pool.map(evaluate, jobs)).reshape(POPULATION, len(cases))
            totals = values.mean(axis=1)
            for i, lat in enumerate(batch):
                ledger.append(dict(generation=generation, candidate=i, objective=float(totals[i]),
                                   per_case=values[i].tolist(), latent=lat.tolist()))
                if best is None or totals[i] < best[0]:
                    best = (float(totals[i]), lat.copy())
            elite = batch[np.argsort(totals)[:ELITE]]
            mean = 0.3 * mean + 0.7 * elite.mean(0)
            sigma = np.maximum(0.3, 0.4 * sigma + 0.6 * elite.std(0))
            print(f"generation {generation} best {best[0]:.5f}", flush=True)
    prior = dict(weights=np.exp(best[1]).tolist(), selection=SELECTION, development_objective=best[0],
                 development_episodes=GENERATIONS * POPULATION * len(cases),
                 cases=[dict(zip(("tasks", "seed", "communication", "profile"), c)) for c in CASES])
    (HERE / "prior.json").write_text(json.dumps(prior, indent=2), encoding="utf-8")
    with (args.out / "ledger.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in ledger)


if __name__ == "__main__":
    main()
