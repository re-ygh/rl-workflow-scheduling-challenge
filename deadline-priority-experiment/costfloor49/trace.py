"""Replay saved experiment 49 models with decision logging.

Run from deadline-priority-experiment:
python -B -m costfloor49.trace --models ../docs/experiments/49-cost-floor/official/models --out DIR [--only Montage]

Each saved model is reloaded, executed once with the deterministic argmax actor and the
same per-decision trace format as experiment 48 (feasible pairs, learned scores, state
dependent weights, release/spill forecasts, fork probes, selected pair). The regenerated
schedule must reproduce the replay metrics stored in the training ledger, otherwise the run fails.
"""
import argparse, csv, gzip, hashlib, json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from opportunity48.policy import Policy, METRICS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def job(a):
    inst, due, seed, models, out = a
    name = f"{inst.stem}__seed{seed}"
    saved = json.loads((models / f"{name}.json").read_text())
    if saved["instance"] != inst.stem or saved["seed"] != seed:
        raise ValueError("wrong model " + name)
    ledger = json.loads((models.parent / "training" / f"{name}.json").read_text())
    chosen = next(r for r in ledger if r["episode"] == saved["episode"])
    for sub in ("schedules", "records", "traces", "models", "training"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    w = Workflow(inst, due)
    policy = Policy(w)
    theta = np.array(saved["parameters"])
    trace = out / "traces" / f"{name}.jsonl.gz"
    t = perf_counter()
    with gzip.open(trace, "wt", compresslevel=2) as log:
        env, pairs, times = policy.run(theta, "full", log)
    inference = perf_counter() - t
    sched = out / "schedules" / f"{name}.csv"
    env.write_schedule(sched)
    res = replay_schedule(inst, due, sched)
    if env.result() != res or any(res[k] != chosen[k] for k in METRICS):
        raise ValueError("deterministic replay mismatch " + name)
    model = out / "models" / f"{name}.json"
    model.write_text(json.dumps(saved))
    copy = out / "training" / f"{name}.json"
    copy.write_text(json.dumps(ledger))
    runs = {(r["instance"], int(r["seed"])): r for r in csv.DictReader((models.parent / "runs.csv").open())}
    forks = 0
    with gzip.open(trace, "rt") as log:
        for line in log:
            forks += len(json.loads(line)["probes"])
    record = dict(identity=dict(instance=inst.stem, seed=seed, arm="costfloor49", data=sha(inst), due=sha(due),
                                policy=sha(Path("opportunity48/policy.py")), episodes=len(ledger),
                                selected_episode=saved["episode"], selected_phase=saved["phase"]),
                  **res, training_s=float(runs[(inst.stem, seed)]["training_s"]), inference_with_logging_s=inference,
                  score_ms_mean=1000 * float(np.mean(times)), score_ms_p95=1000 * float(np.quantile(times, .95)),
                  reference_steps=0, training_steps=len(ledger) * policy.n, updates=len(ledger) - 1,
                  trained_episodes=len(ledger), training_pairs=sum(r["pairs"] for r in ledger), eval_pairs=pairs,
                  eval_forks=forks, eval_fork_steps=forks, model_bytes=model.stat().st_size,
                  hashes={p.name.split(".")[-1] + p.parent.name: sha(p) for p in (sched, trace, model, copy)})
    (out / "records" / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return name, pairs, round(inference, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cases = [(p, Path("deadlines") / (p.stem + ".csv"), s, a.models, a.out)
             for p, _, s, _ in evaluation_plan("data") if a.only in f"{p.stem}__seed{s}"]
    if not cases:
        raise ValueError("empty plan")
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, cases), 1):
            print(i, len(cases), *r, flush=True)


if __name__ == "__main__":
    main()
