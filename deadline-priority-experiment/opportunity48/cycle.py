"""Paired fresh-DAG studies, with a single inference intervention per arm."""
import argparse
import gzip
import json
import platform
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from . import joint53
from .audit import check, write
from .fork_ranking import GENERATOR, CASES, EPISODES, TASKS
from .policy import Policy, ROOT, PRIOR
from .run import run, sha


def evaluate(policy, theta, paths, out, seed, profile, arm, scorer):
    trace = []

    def rescore(env, state, base, full, weights, release, spill):
        scores, cash, forecasts = scorer(policy, theta, env, state, full, weights, spill, arm)
        if len(forecasts) != len(state["candidates"]):
            raise ValueError("Missing predictions")
        trace.append(dict(step=len(trace), ready=state["ready_tasks"], free=state["free_vms"],
                          weights=weights.tolist(), scores=scores.tolist(), pick=int(scores.argmax()),
                          base_pick=int(full.argmax()), cash_pick=int(cash.argmax()),
                          rollout=[x["steps"] for x in forecasts], predictions=forecasts,
                          current=full.tolist(), cash=cash.tolist(), release=release.tolist()))
        return scores

    start = perf_counter()
    env, pairs, _ = policy.continue_from(EventDrivenEnv(policy.w), theta, "full", rescore=rescore)
    elapsed = perf_counter() - start
    stem = out / "paths" / f"{seed}-{arm}"
    env.write_schedule(stem.with_suffix(".csv"))
    metrics = replay_schedule(*paths, stem.with_suffix(".csv"))
    if metrics != env.result() or len(trace) != policy.n:
        raise ValueError("Independent schedule replay failed")
    unit = float(policy.mi.mean() * policy.rate.mean())
    # Score realised placements only after the entire closed-loop run has finished.
    with gzip.open(stem.with_suffix(".jsonl.gz"), "wt", compresslevel=2) as output:
        for row in trace:
            f = row["predictions"][row["pick"]]
            rival = f["rival"]
            actual_cost = None
            if rival:
                actual_cost = joint53.money(policy, rival, f["best"], env.placement[rival])
            late = sum(max(0., env.finish[t] - env.w.deadlines[t]) for t in row["ready"])
            row.update(actual_cost=actual_cost, actual_late=late, cents_per_unit=unit)
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    calls = [n for row in trace for n in row["rollout"] if n]
    return dict(seed=seed, profile=profile, arm=arm, **metrics, pairs=pairs, forks=len(calls),
                rollout_steps=sum(calls), inference_s=elapsed,
                changed=sum(r["pick"] != r["base_pick"] for r in trace),
                changed_cash=sum(r["pick"] != r["cash_pick"] for r in trace))


def case(job):
    out, seed, profile, communication, arms, scorer = job
    generate = runpy.run_path(str(GENERATOR))["generate"]
    paths = generate(out / "inputs", TASKS, seed, communication, profile)
    run((*paths, seed, "full", out, EPISODES, None))
    stem = f"{paths[0].stem}__seed{seed}"
    folder = out / "full"
    audit = check((folder, (paths[0], profile, seed, stem + ".csv")), deadline_file=paths[1])
    theta = np.array(json.loads((folder / "models" / (stem + ".json")).read_text())["parameters"])
    policy = Policy(Workflow(*paths))
    records = [evaluate(policy, theta, paths, out, seed, profile, a, scorer) for a in arms]
    if (out / "paths" / f"{seed}-full.csv").read_bytes() != (folder / "schedules" / (stem + ".csv")).read_bytes():
        raise ValueError("Frozen baseline changed")
    print(seed, "replayed", flush=True)
    return audit, records


def main(scorer=joint53.score, extra_sources=()):
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists() or len(set(args.arms)) != len(args.arms) or "full" not in args.arms:
        parser.error("Require fresh output and distinct arms including full")
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), GENERATOR, PRIOR, GENERATOR.with_name("actor.py"),
             *[Path(__file__).with_name(n + ".py") for n in
               ("policy", "fork_ranking", "audit", "run", "horizons", "joint53", *extra_sources)],
             *[ROOT / "deadline-priority-experiment" / n for n in
               ("benchmark/core.py", "rlsched/fastfork.py", "rlsched/baselines/mineft.py")]]
    seeds = [args.number * 1000 + i for i in range(1, len(CASES) + 1)]
    protocol = dict(number=args.number, seeds=seeds, cases=CASES, arms=args.arms, tasks=TASKS,
                    episodes=EPISODES, workers=args.workers, python=platform.python_version(),
                    numpy=np.__version__, code={p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    start = perf_counter()
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "results"
        (out / "inputs").mkdir(parents=True)
        (out / "paths").mkdir()
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
        jobs = [(out, s, p, c, args.arms, scorer) for s, (p, c) in zip(seeds, CASES, strict=True)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(case, jobs))
        write(out / "audit.csv", [r[0] for r in results])
        write(out / "runs.csv", [row for _, rows in results for row in rows])
        (out / "runtime.json").write_text(json.dumps({"wall_s": perf_counter() - start}))
        out.rename(dest)


if __name__ == "__main__":
    main()
