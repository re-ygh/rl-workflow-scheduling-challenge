"""Experiment 52: bounded current-policy rollouts for every feasible pair."""
import argparse
import gzip
import json
import platform
import runpy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.fastfork import fast_fork
from .audit import check, write
from .fork_ranking import CASES, EPISODES, GENERATOR, STRIDE, TASKS, rival_forecasts
from .policy import PRIOR, ROOT, Policy
from .run import run, sha

HORIZONS = {"h4": 4, "h8": 8, "h16": 16}
CONTROLS = ("full", "zero", "simple")
METHODS = (*CONTROLS, *HORIZONS)


def lookahead(policy, theta, env, pair, rival, best, limit):
    """The candidate assignment costs one extra transition outside the horizon."""
    if rival is None:
        return 0, None, None
    branch = fast_fork(env)
    branch.step(pair["task_id"], pair["vm_id"])
    policy.continue_from(branch, theta, "full", max_steps=limit, stop_task=rival)
    depth = len(branch.decisions) - len(env.decisions) - 1
    if rival not in branch.placement:
        if depth != limit:
            raise ValueError("Unresolved rival before horizon")
        return depth + 1, None, None
    placement = branch.placement[rival]
    price = policy.price[env.w.vindex[placement]]
    delta = (price - policy.price[best]) * policy.size[env.w.tindex[rival]]
    return depth + 1, placement, float(delta)


def evaluate(policy, theta, env, state, base, full, weights, release, spill, horizons):
    rivals = rival_forecasts(policy, env, state)
    simple = np.array([r[2] for r in rivals])
    factor = weights[2] * np.exp(theta[12])
    scores = dict(full=full, zero=base, simple=full + factor * (spill - simple))
    predictions = dict(full=spill, zero=np.zeros(len(spill)), simple=simple)
    probes = []
    if horizons:
        limit = max(HORIZONS[h] for h in horizons)
        for pair, (rival, best, _) in zip(state["candidates"], rivals, strict=True):
            probes.append(lookahead(policy, theta, env, pair, rival, best, limit))
        for arm in horizons:
            # One common prefix can be reused for shorter horizons. Never use
            # a placement that was first observed beyond the requested depth.
            predictions[arm] = np.array([
                value if vm is not None and steps - 1 <= HORIZONS[arm] else fallback
                for (steps, vm, value), fallback in zip(probes, spill, strict=True)
            ])
            scores[arm] = full + factor * (spill - predictions[arm])
    return dict(
        step=len(env.decisions), time=env.time, ready=state["ready_tasks"], free=state["free_vms"],
        weights=weights.tolist(), release=release.tolist(), rivals=rivals, probes=probes,
        forecasts={arm: x.tolist() for arm, x in predictions.items()},
        scores={arm: x.tolist() for arm, x in scores.items()},
        picks={arm: int(x.argmax()) for arm, x in scores.items()},
    )


def trajectory(policy, theta, paths, seed, arm, folder):
    shadow = arm == "shared"
    chosen = "full" if shadow else arm
    horizons = tuple(HORIZONS) if shadow else ((arm,) if arm in HORIZONS else ())
    trace = []
    unit = float(policy.mi.mean() * policy.rate.mean())

    def rescore(env, state, base, full, weights, release, spill):
        tick = perf_counter()
        row = evaluate(policy, theta, env, state, base, full, weights, release, spill, horizons)
        row["rescore_s"] = perf_counter() - tick
        trace.append(row)
        return np.array(row["scores"][chosen])

    tick = perf_counter()
    env, pairs, _ = policy.continue_from(EventDrivenEnv(policy.w), theta, "full", rescore=rescore)
    seconds = perf_counter() - tick
    name = f"{seed}-{arm}"
    schedule = folder / (name + ".csv")
    env.write_schedule(schedule)
    metrics = replay_schedule(*paths, schedule)
    if metrics != env.result() or len(trace) != TASKS:
        raise ValueError("Failed closed-loop replay")
    # Only now read actual placements to audit predictions under this method's own actions.
    errors = []
    for decision, row in zip(env.decisions, trace, strict=True):
        k = row["picks"][chosen]
        if (row["ready"][k // len(row["free"])], row["free"][k % len(row["free"])]) != (
            decision["task_id"], decision["vm_id"]
        ):
            raise ValueError("Chosen pair differs from argmax")
        rival, best, _ = row["rivals"][k]
        if rival:
            price = policy.price[env.w.vindex[env.placement[rival]]]
            actual = (price - policy.price[best]) * policy.size[env.w.tindex[rival]]
            errors.append(abs(actual - row["forecasts"][chosen][k]) * unit)
    with gzip.open(folder / (name + ".jsonl.gz"), "wt", compresslevel=2) as log:
        for row in trace:
            log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    probes = [probe for row in trace for probe in row["probes"] if probe[0]]
    record = dict(seed=seed, arm=arm, **metrics, pairs=pairs, forks=len(probes),
                  rollout_steps=sum(x[0] for x in probes), resolved=sum(x[1] is not None for x in probes),
                  changed_from_full=sum(r["picks"][chosen] != r["picks"]["full"] for r in trace),
                  chosen_rivals=len(errors), chosen_mae_cents=float(np.mean(errors)),
                  inference_s=seconds, rescore_s=sum(r["rescore_s"] for r in trace))
    return record, trace if shadow else None


def interventions(policy, theta, paths, seed, trace, out, original):
    rng = np.random.default_rng(seed + 100000)
    env = EventDrivenEnv(policy.w)
    state = env.observe()
    rows = []
    unit = float(policy.mi.mean() * policy.rate.mean())
    with TemporaryDirectory(dir=out) as temp, ZipFile(out / f"{seed}.zip", "w", ZIP_DEFLATED) as archive:
        for r in trace:
            step = r["step"]
            if state["ready_tasks"] != r["ready"] or state["free_vms"] != r["free"] or env.time != r["time"]:
                raise ValueError("Misaligned shared trajectory")
            candidates = state["candidates"]
            winners = set(r["picks"].values())
            selected = set(winners) if len(winners) > 1 else set()
            grid = step % STRIDE == 0 and len(candidates) >= 2
            if grid:
                selected.update(winners)
                selected.add(int(np.argsort(-np.array(r["scores"]["zero"]), kind="stable")[1]))
                rest = sorted(set(range(len(candidates))) - selected)
                if rest:
                    selected.add(int(rng.choice(rest)))
            for index in sorted(selected):
                pair = candidates[index]
                tick = perf_counter()
                branch = env.fork()
                branch.step(pair["task_id"], pair["vm_id"])
                policy.continue_from(branch, theta, "full")
                elapsed = perf_counter() - tick
                schedule = Path(temp) / f"{step:03d}-{index}.csv"
                branch.write_schedule(schedule)
                metrics = replay_schedule(*paths, schedule)
                if branch.result() != metrics or branch.decisions[:step] != env.decisions:
                    raise ValueError("Invalid intervention")
                if index == r["picks"]["full"] and schedule.read_bytes() != original:
                    raise ValueError("Actual decision did not reproduce original trajectory")
                archive.write(schedule, schedule.name)
                rival, best, _ = r["rivals"][index]
                actual = None
                if rival:
                    price = policy.price[env.w.vindex[branch.placement[rival]]]
                    actual = (price - policy.price[best]) * policy.size[env.w.tindex[rival]]
                calls, vm, _ = r["probes"][index]
                if vm is not None and vm != branch.placement[rival]:
                    raise ValueError("Rollout disagrees with deterministic continuation")
                rows.append(dict(seed=seed, step=step, grid=int(grid), candidate=index,
                                 task=pair["task_id"], vm=pair["vm_id"], schedule=schedule.name,
                                 rival=rival, actual_spill=actual, cents_per_unit=unit,
                                 resolved_at=calls-1 if vm else None,
                                 **{f"score_{a}": r["scores"][a][index] for a in METHODS},
                                 **{f"pick_{a}": int(r["picks"][a] == index) for a in METHODS},
                                 **{f"forecast_{a}": r["forecasts"][a][index] for a in METHODS},
                                 steps=policy.n-step, fork_s=elapsed, **metrics))
            pick = candidates[r["picks"]["full"]]
            state = env.step(pick["task_id"], pick["vm_id"])
    return rows

def run_case(job):
    out, seed, profile, communication = job
    paths = runpy.run_path(str(GENERATOR))["generate"](out / "inputs", TASKS, seed, communication, profile)
    run((*paths, seed, "full", out, EPISODES, None))
    folder = out / "full"
    stem = f"{paths[0].stem}__seed{seed}"
    audit = check((folder, (paths[0], profile, seed, stem + ".csv")), deadline_file=paths[1])
    theta = np.array(json.loads((folder / "models" / f"{stem}.json").read_text())["parameters"])
    policy = Policy(Workflow(*paths))
    original = (folder / "schedules" / f"{stem}.csv").read_bytes()
    runs = out / "trajectories"
    records = []
    for arm in (*METHODS, "shared"):
        record, trace = trajectory(policy, theta, paths, seed, arm, runs)
        records.append(record)
        if arm in ("full", "shared") and (runs / f"{seed}-{arm}.csv").read_bytes() != original:
            raise ValueError("Current actor mismatch")
    forks = interventions(policy, theta, paths, seed, trace, out, original)
    print(seed, len(forks), "replayed", flush=True)
    return audit, records, forks


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the actor audit enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists():
        parser.error("Choose a fresh output folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), GENERATOR, PRIOR, GENERATOR.with_name("actor.py"),
             *[Path(__file__).with_name(n + ".py") for n in ("policy", "fork_ranking", "audit", "run")],
             *[ROOT / "deadline-priority-experiment" / n for n in
               ("benchmark/core.py", "rlsched/fastfork.py", "rlsched/baselines/mineft.py")]]
    protocol = dict(python=platform.python_version(), numpy=np.__version__, processor=platform.processor(),
                    workers=args.workers, horizons=HORIZONS, controls=CONTROLS, episodes=EPISODES,
                    tasks=TASKS, stride=STRIDE, sampling_seed_offset=100000,
                    code={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
                    cases=[dict(seed=52001+i, profile=p, communication=c) for i, (p, c) in enumerate(CASES)])
    start = perf_counter()
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "results"
        (out / "inputs").mkdir(parents=True)
        (out / "trajectories").mkdir()
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
        jobs = [(out, c["seed"], c["profile"], c["communication"]) for c in protocol["cases"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_case, jobs))
        write(out / "audit.csv", [r[0] for r in results])
        write(out / "trajectories.csv", [row for _, records, _ in results for row in records])
        write(out / "forks.csv", [row for _, _, rows in results for row in rows])
        (out / "runtime.json").write_text(json.dumps({"wall_s": perf_counter() - start}))
        out.rename(dest)


if __name__ == "__main__":
    main()
