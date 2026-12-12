"""Run from deadline-priority-experiment: python -B -m costfloor49.run --out DIR [--dev]."""
import argparse, hashlib, json, sys, platform
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from opportunity48.policy import Policy, METRICS, PRIOR
from . import core

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def job(a):
    inst, due, seed, out = a
    name = f"{inst.stem}__seed{seed}"
    w = Workflow(inst, due)
    policy = Policy(w)
    t = perf_counter()
    theta, ledger = core.train(policy, seed)
    train_s = perf_counter() - t
    env, pairs, _ = policy.run(theta, "full")
    for sub in ("schedules", "models", "training"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    sched = out / "schedules" / f"{name}.csv"
    env.write_schedule(sched)
    res = replay_schedule(inst, due, sched)
    chosen = min(ledger, key=lambda r: r["loss"])
    if any(res[k] != chosen[k] for k in METRICS):
        raise ValueError("deterministic replay mismatch " + name)
    (out / "models" / f"{name}.json").write_text(json.dumps(dict(instance=inst.stem, seed=seed,
        episode=chosen["episode"], phase=chosen["phase"], parameters=theta.tolist())))
    (out / "training" / f"{name}.json").write_text(json.dumps(ledger))
    return dict(instance=inst.stem, seed=seed, episode=chosen["episode"], phase=chosen["phase"],
                training_s=round(train_s, 2), episodes=len(ledger), **{k: res[k] for k in METRICS},
                **{"prior_" + k: ledger[0][k] for k in METRICS})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dev:
        paths = sorted((PRIOR.parent / "development/data").glob("dev_*.json"))
        cases = [(p, p.with_suffix(".csv"), 48000 + i) for i, p in enumerate(paths)]
    else:
        cases = [(p, Path("deadlines") / (p.stem + ".csv"), s) for p, _, s, _ in evaluation_plan("data")]
    (a.out / "protocol.json").write_text(json.dumps(dict(
        python=sys.version, numpy=np.__version__, host=platform.machine(), episodes=20,
        tau=core.TAU, hinge=core.HINGE, late_weight=core.LATE_WEIGHT, grid=core.GRID,
        code={p: sha(p) for p in ("costfloor49/core.py", "costfloor49/run.py", "opportunity48/policy.py",
                                  "benchmark/core.py", str(PRIOR))},
        plan=[(p.stem, s) for p, _, s in cases]), indent=2))
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, [(p, d, s, a.out) for p, d, s in cases]), 1):
            rows.append(r); print(i, len(cases), r["instance"], r["seed"], r["phase"], flush=True)
    rows.sort(key=lambda r: (r["instance"], r["seed"]))
    import csv
    with (a.out / "runs.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

if __name__ == "__main__":
    main()
