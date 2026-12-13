"""Experiment 51: paired first-action interventions followed by the same trained actor."""
import argparse
import gzip
import json
import platform
import runpy
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from .audit import check, write
from .policy import PRIOR, ROOT, Policy
from .run import run, sha


GENERATOR = PRIOR.parent / "develop.py"
CASES = list(product(("uniform", "heavy_tail", "narrow"), (0.5, 3, 10)))
ARMS = ("full", "zero", "simple", "release_only")
STRIDE = 8
TASKS = 200
EPISODES = 20


def rival_forecasts(policy, env, state):
    """Reference EFT includes transfers. The simple post-reservation EFT omits them."""
    workflow = env.w
    ready = state["ready_tasks"]
    if len(ready) < 2:
        return [(None, None, 0.)] * len(state["candidates"])
    largest = sorted(ready, key=lambda t: -policy.mi[workflow.tindex[t]])[:2]
    free_at = np.maximum(env.time, [env.available[v] for v in workflow.vm_ids])
    reference = {}
    for rival in largest:
        start = free_at.copy()
        for parent in workflow.parents[rival]:
            arrivals = [env.finish[parent] + workflow.transfer_s(
                parent, rival, env.placement[parent], vm) for vm in workflow.vm_ids]
            start = np.maximum(start, arrivals)
        reference[rival] = int(np.argmin(start + policy.dur[workflow.tindex[rival]]))

    forecasts = []
    for pair in state["candidates"]:
        rival = largest[1] if pair["task_id"] == largest[0] else largest[0]
        index = workflow.tindex[rival]
        after = free_at.copy()
        after[workflow.vindex[pair["vm_id"]]] = pair["eft_s"]
        simple_vm = int(np.argmin(after + policy.dur[index]))
        best = reference[rival]
        delta = (policy.price[simple_vm] - policy.price[best]) * policy.size[index]
        forecasts.append((rival, best, float(delta)))
    return forecasts


def candidate_scores(policy, theta, trace, rivals):
    # Undo exactly the two terms in Policy.run. Check the logged base argmax.
    full = np.array(trace["scores"])
    time_weight = trace["weights"][0] * np.exp(theta[11])
    spill_weight = trace["weights"][2] * np.exp(theta[12])
    release_only = full + spill_weight * np.array(trace["spill"])
    zero = release_only + time_weight * np.array(trace["release"]) / policy.scale
    simple = release_only - spill_weight * np.array([r[2] for r in rivals])
    if zero.argmax() != trace["without_forecast"]:
        raise ValueError("Reconstructed zero control differs from the recorded choice")
    return dict(full=full, zero=zero, simple=simple, release_only=release_only)


def probe_state(policy, theta, env, state, trace, rng, paths, archive, scratch):
    rivals = rival_forecasts(policy, env, state)
    scores = candidate_scores(policy, theta, trace, rivals)
    winners = {arm: int(scores[arm].argmax()) for arm in ARMS}
    selected = set(winners.values())
    selected.add(int(np.argsort(-scores["zero"], kind="stable")[1]))
    remaining = sorted(set(range(trace["count"])) - selected)
    if remaining:
        selected.add(int(rng.choice(remaining)))

    workflow = env.w
    unit = float(policy.mi.mean() * policy.rate.mean())
    rows = []
    for index in sorted(selected):
        pair = state["candidates"][index]
        task, vm = pair["task_id"], pair["vm_id"]
        start = perf_counter()
        branch = env.fork()
        branch.step(task, vm)
        next_delay = None if branch.done else branch.time - env.time
        policy.continue_from(branch, theta, "full")
        duration = perf_counter() - start
        if env.decisions != branch.decisions[:trace["step"]]:
            raise ValueError("The intervention changed the shared prefix")
        filename = f'{trace["step"]:03d}-{index}.csv'
        schedule = scratch / filename
        branch.write_schedule(schedule)
        metrics = replay_schedule(*paths, schedule)
        if metrics != branch.result():
            raise ValueError("Fork failed independent replay")
        archive.write(schedule, filename)
        rival, best, simple = rivals[index]
        actual = None
        if rival is not None:
            placed = workflow.vindex[branch.placement[rival]]
            actual = (policy.price[placed] - policy.price[best]) * policy.size[workflow.tindex[rival]]
        rows.append(dict(
            step=trace["step"], grid=int(trace["step"] % STRIDE == 0),
            candidate=index, task=task, vm=vm, feasible=trace["count"], schedule=filename,
            **{f"score_{arm}": scores[arm][index] for arm in ARMS},
            **{f"pick_{arm}": int(winners[arm] == index) for arm in ARMS},
            estimated_delay_s=trace["release"][index], actual_delay_s=next_delay,
            rival=rival, reference_vm=workflow.vm_ids[best] if rival is not None else None,
            spill=trace["spill"][index], simple_spill=simple, actual_spill=actual,
            cents_per_unit=unit, steps=policy.n - trace["step"], fork_runtime_s=duration,
            **metrics,
        ))
    return rows


def run_case(job):
    out, seed, profile, communication = job
    generate = runpy.run_path(str(GENERATOR))["generate"]
    paths = generate(out / "inputs", TASKS, seed, communication, profile)
    run((*paths, seed, "full", out, EPISODES, None))
    folder = out / "full"
    stem = f"{paths[0].stem}__seed{seed}"
    audit = check((folder, (paths[0], profile, seed, stem + ".csv")), deadline_file=paths[1])
    theta = np.array(json.loads((folder / "models" / f"{stem}.json").read_text())["parameters"])
    workflow = Workflow(*paths)
    policy = Policy(workflow)
    env = EventDrivenEnv(workflow)
    state = env.observe()
    rng = np.random.default_rng(seed + 100000)
    rows = []
    with TemporaryDirectory(dir=out) as temp, ZipFile(
        out / f"{seed}.zip", "w", ZIP_DEFLATED
    ) as archive, gzip.open(folder / "traces" / f"{stem}.jsonl.gz", "rt") as log:
        for trace in map(json.loads, log):
            changed = int(np.argmax(trace["scores"])) != trace["without_forecast"]
            if trace["count"] > 1 and (trace["step"] % STRIDE == 0 or changed):
                if state["time_s"] != trace["time"] or state["ready_tasks"] != trace["ready"]:
                    raise ValueError("Fork origin differs from recorded state")
                rows.extend(probe_state(policy, theta, env, state, trace, rng, paths, archive, Path(temp)))
            state = env.step(*trace["chosen"])
        original = (folder / "schedules" / f"{stem}.csv").read_bytes()
        for row in rows:
            if row["pick_full"] and archive.read(row["schedule"]) != original:
                raise ValueError("Resuming the actual action changed the actor trajectory")
    if not env.done:
        raise ValueError("Incomplete trajectory")
    print(seed, len(rows), "forks replayed", flush=True)
    return audit, [dict(seed=seed, **row) for row in rows]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the experiment 48 audit is active")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists():
        parser.error("Choose a new output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    files = [source, GENERATOR, PRIOR, source.with_name("policy.py"), source.with_name("run.py"),
             source.with_name("audit.py"), ROOT / "deadline-priority-experiment/benchmark/core.py",
             ROOT / "deadline-priority-experiment/rlsched/baselines/mineft.py",
             ROOT / "deadline-priority-experiment/rlsched/fastfork.py"]
    protocol = dict(
        base="408c8bddc516b108355460c01bd01ea66245f0b7", python=platform.python_version(),
        numpy=np.__version__, processor=platform.processor(), workers=args.workers,
        code={str(p.relative_to(ROOT).as_posix()): sha(p) for p in files},
        tasks=TASKS, episodes=EPISODES, stride=STRIDE, sampling_seed_offset=100000,
        cases=[dict(seed=51001+i, profile=p, communication=c) for i, (p, c) in enumerate(CASES)],
    )
    start = perf_counter()
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "results"
        (out / "inputs").mkdir(parents=True)
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
        jobs = [(out, c["seed"], c["profile"], c["communication"]) for c in protocol["cases"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_case, jobs))
        write(out / "audit.csv", [audit for audit, _ in results])
        write(out / "forks.csv", [row for _, rows in results for row in rows])
        (out / "runtime.json").write_text(json.dumps({"wall_s": perf_counter() - start}))
        out.rename(dest)


if __name__ == "__main__":
    main()
