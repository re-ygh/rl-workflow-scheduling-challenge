"""Recompute terminal forecasts from logged prefixes, then audit replanning effects."""
import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark.core import EventDrivenEnv, Workflow
from rlsched.fastfork import fast_fork
from .policy import METRICS, Policy
from .run import sha


TOL = 1e-8


def continuations(policy, theta, env, pairs):
    """One continuation per pair. Unforced full determines its own reference pair."""
    full = fast_fork(env)
    policy.continue_from(full, theta, "full")
    decision = full.decisions[len(env.decisions)]
    reference = pairs.index((decision["task_id"], decision["vm_id"]))
    terminal = []
    for index, pair in enumerate(pairs):
        branch = full
        if index != reference:
            branch = fast_fork(env)
            branch.step(*pair)
            policy.continue_from(branch, theta, "full")
        result = branch.result()
        terminal.append([result[key] for key in METRICS])
    return reference, np.array(terminal)


def summarize(counts, errors):
    mae = np.mean(errors, axis=0).tolist() if errors else [None] * len(METRICS)
    return dict(counts, mae=dict(zip(METRICS, mae, strict=True)))


def audit_seed(job):
    out, protocol, seed = job
    tasks = protocol["tasks"]
    instance = out / "inputs" / f"dev_{tasks}_{seed}.json"
    policy = Policy(Workflow(instance, instance.with_suffix(".csv")))
    runs = []
    cache = {}
    checks = Counter(unique_forks=0, simulated_steps=0, cache_hits=0, candidates=0)
    for arm in protocol["arms"]:
        start = perf_counter()
        model = out / "models" / f"{seed}-{arm}.json"
        if not model.exists():
            model = out / "full" / "models" / f"{instance.stem}__seed{seed}.json"
        theta = np.asarray(json.loads(model.read_text(encoding="utf-8"))["parameters"], dtype=float)
        model_key = theta.tobytes()
        env = EventDrivenEnv(policy.w)
        state = env.observe()
        prefix = []
        chosen = []
        counts = Counter(states=0, candidates=0, forecast_steps=0, opportunities=0, taken=0)
        stem = out / "paths" / f"{seed}-{arm}"
        with gzip.open(stem.with_suffix(".jsonl.gz"), "rt") as trace, stem.with_suffix(".csv").open(
            newline="", encoding="utf-8"
        ) as schedule:
            for step, (line, action) in enumerate(zip(trace, csv.DictReader(schedule), strict=True)):
                row = json.loads(line)
                label = f"{seed}-{arm}, step {step}"
                pairs = [(p["task_id"], p["vm_id"]) for p in state["candidates"]]
                pick = row["pick"]
                if (row["step"] != step or row["ready"] != state["ready_tasks"]
                        or row["free"] != state["free_vms"] or not 0 <= pick < len(pairs)
                        or pairs[pick] != (action["task_id"], action["vm_id"])):
                    raise ValueError(label + ": stale prefix or action")
                vectors = [f.get("terminal") for f in row["predictions"]]
                has_terminal = any(v is not None for v in vectors)
                remaining = tasks - step
                window = protocol.get("windows", {}).get(arm, 0 if arm == "full" else 17)
                if has_terminal != (remaining <= window):
                    raise ValueError(label + ": wrong terminal window")
                if has_terminal:
                    if (len(vectors) != len(pairs) or any(v is None for v in vectors)
                            or row["rollout"] != [remaining] * len(pairs)):
                        raise ValueError(label + ": incomplete terminal forecasts")
                    key = model_key, tuple(prefix)
                    if key not in cache:
                        cache[key] = continuations(policy, theta, env, pairs)
                        checks["unique_forks"] += len(pairs)
                        checks["simulated_steps"] += len(pairs) * remaining
                    else:
                        checks["cache_hits"] += 1
                    reference, terminal = cache[key]
                    forecast = np.asarray(vectors, dtype=float)
                    if (reference != row["base_pick"] or terminal.shape != forecast.shape
                            or not np.isfinite(forecast).all()
                            or not np.allclose(terminal, forecast, rtol=0, atol=TOL)):
                        raise ValueError(label + ": baseline or terminal vector mismatch")
                    gains = terminal[reference] - terminal
                    safe = (gains[:, 2] > TOL) & (gains >= 0).all(axis=1)
                    counts.update(states=1, candidates=len(pairs), forecast_steps=len(pairs) * remaining,
                                  opportunities=int(safe.any()), taken=int(safe[pick]))
                    checks["candidates"] += len(pairs)
                    chosen.append(forecast[pick])
                prefix.append(pairs[pick])
                state = env.step(*pairs[pick])
        if len(prefix) != tasks or not env.done:
            raise ValueError(f"{seed}-{arm}: incomplete trajectory")
        actual = env.result()
        final = np.array([actual[k] for k in METRICS])
        errors = [np.abs(vector - final) for vector in chosen]
        counts["chosen_different"] = sum(int((error > TOL).any()) for error in errors)
        runs.append(dict(seed=seed, arm=arm, model=model.relative_to(out).as_posix(),
                         model_sha256=sha(model), wall_s=perf_counter() - start,
                         **summarize(counts, errors)))
    return runs, checks


def verify(out, workers=4):
    start = perf_counter()
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    jobs = [(out, protocol, seed) for seed in protocol["seeds"]]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(audit_seed, jobs))
    runs = [r for rows, _ in results for r in rows]
    checks = Counter()
    for _, counts in results:
        checks.update(counts)
    if not checks["candidates"]:
        raise ValueError("No terminal vectors found")
    arms = {}
    for arm in protocol["arms"]:
        selected = [r for r in runs if r["arm"] == arm]
        totals = {k: sum(r[k] for r in selected) for k in
                  ("states", "candidates", "forecast_steps", "opportunities", "taken", "chosen_different")}
        n = totals["states"]
        mae = {k: sum(r["mae"][k] * r["states"] for r in selected if r["states"]) / n if n else None
               for k in METRICS}
        arms[arm] = dict(totals, mae=mae)
    checks.update(wall_s=perf_counter() - start, workers=workers)
    report = dict(checks=dict(checks), arms=arms, runs=runs)
    (out / "terminal_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(verify(args.results, args.workers)["checks"])
