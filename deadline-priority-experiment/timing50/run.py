"""Run from deadline-priority-experiment: python -B -m timing50.run --out DIR."""
import argparse, csv, hashlib, json, platform, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from rlsched.baselines import mineft
from opportunity48.policy import Policy, METRICS
from . import core

MODES = ("assignment", "interval")

def job(a):
    inst, due, seed, mode, out = a
    name = f"{inst.stem}__seed{seed}"
    w = Workflow(inst, due)
    base = mineft.run(w).result()
    scale = np.array([base[k] for k in METRICS]); scale[3] = .01 * sum(w.deadlines.values())
    policy = Policy(w)
    theta, ledger = core.train(policy, seed, scale, mode)
    env, _, _ = policy.run(theta, "full")
    folder = out / mode
    for sub in ("schedules", "models", "training"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    sched = folder / "schedules" / f"{name}.csv"
    env.write_schedule(sched)
    res = replay_schedule(inst, due, sched)
    chosen = min(ledger, key=lambda r: r["loss"])
    if any(res[k] != chosen[k] for k in METRICS):
        raise ValueError("replay mismatch " + name)
    (folder / "models" / f"{name}.json").write_text(json.dumps(dict(parameters=theta.tolist(), episode=chosen["episode"])))
    (folder / "training" / f"{name}.json").write_text(json.dumps(ledger))
    return dict(mode=mode, instance=inst.stem, seed=seed, episode=chosen["episode"], **{k: res[k] for k in METRICS})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cases = [(p, Path("deadlines") / (p.stem + ".csv"), s) for p, _, s, _ in evaluation_plan("data")]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (a.out / "protocol.json").write_text(json.dumps(dict(python=sys.version, numpy=np.__version__,
        host=platform.machine(), gamma=core.GAMMA, episodes=20, objective=[1, 1, 6, .24], modes=MODES,
        code={p: sha(p) for p in ("timing50/core.py", "timing50/run.py", "opportunity48/policy.py", "benchmark/core.py")},
        plan=[(p.stem, s) for p, _, s in cases]), indent=2))
    jobs = [(p, d, s, m, a.out) for m in MODES for p, d, s in cases]
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.append(r); print(i, len(jobs), r["mode"], r["instance"], r["seed"], flush=True)
    rows.sort(key=lambda r: (r["mode"], r["instance"], r["seed"]))
    with (a.out / "runs.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

if __name__ == "__main__":
    main()
