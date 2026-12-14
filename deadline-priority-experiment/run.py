"""Train, export, and replay per-instance policies using the released benchmark."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import gzip
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark import EventDrivenEnv, Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from scheduler import Actor, Features, METRICS, VARIANTS, softmax

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "pressure-results" / "submission-2026-11-30"


def episode(env, features, actor, training, trace=None, diagnostics=None, *, tardiness_reward="assignment"):
    state = env.reset()
    features.reset()
    rewards, contexts, head_gradients, gate_gradients = [], [], [], []
    interval_reward = training and tardiness_reward == "interval"
    interval_tardiness = 0.0
    scores_ns = []
    max_pairs = 0
    all_pairs = 0
    while not env.done:
        start_ns = time.perf_counter_ns()
        candidates, tasks, vms, finishes, forecasts, x, g = features.encode(state, actor.variant)
        logits, weights, simplex = actor.score(x, g)
        if training:
            probabilities = softmax(logits)
            choice = int(actor.rng.choice(len(logits), p=probabilities))
            head, gate = actor.remember(x, g, probabilities, choice, simplex)
            head_gradients.append(head)
            gate_gradients.append(gate)
            contexts.append(g)
        else:
            choice = int(logits.argmax())
        scores_ns.append(time.perf_counter_ns() - start_ns)
        max_pairs = max(max_pairs, len(logits))
        all_pairs += len(logits)
        pair = candidates[choice]
        if diagnostics:
            diagnostics(env, state, features, forecasts, choice)
        if trace:
            compact_pairs = [
                [p["task_id"], p["vm_id"], float(score), *prediction.tolist()]
                for p, score, prediction in zip(candidates, logits, forecasts)
            ]
            trace.write(json.dumps({
                "decision": len(env.decisions) + 1,
                "event_s": state["time_s"],
                "ready_tasks": state["ready_tasks"],
                "free_vms": state["free_vms"],
                "feasible": len(candidates),
                "scored": len(logits),
                "masked": 0,
                "weights_M_E_C_L": weights.tolist(),
                "selected_index": choice,
                "selected_pair": [pair["task_id"], pair["vm_id"]],
                "pairs": compact_pairs,
            }, separators=(",", ":")) + "\n")
        delta = features.update(tasks[choice], vms[choice], finishes[choice])
        decision_time = state["time_s"]
        state = env.step(pair["task_id"], pair["vm_id"])
        if interval_reward:
            # The final transition includes the time after the last assignment.
            end = features.max_finish if env.done else state["time_s"]
            delta[3] = features.interval_tardiness(decision_time, end)
            interval_tardiness += delta[3]
        if training:
            rewards.append(-float(np.mean(delta / features.scales)))
    observed = env.result()
    incremental = [
        features.max_finish, features.idle * features.max_finish + features.extra_energy,
        features.spent, features.tardy,
    ]
    np.testing.assert_allclose(incremental, [observed[m] for m in METRICS], rtol=1e-10)
    if interval_reward:
        np.testing.assert_allclose(interval_tardiness, observed["sla_tardiness_s"], rtol=1e-10, atol=1e-7)
    if training:
        actor.learn(rewards, np.stack(contexts), (np.stack(head_gradients), np.stack(gate_gradients)))
    return observed, {
        "steps": len(scores_ns),
        "pairs": all_pairs,
        "max_pairs": max_pairs,
        "score_ms_mean": float(np.mean(scores_ns) / 1e6),
        "score_ms_p95": float(np.percentile(scores_ns, 95) / 1e6),
    }


def save_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def execute(job, tardiness_reward="assignment"):
    instance, deadline, group, seed, name, variant, episodes, out = job
    stem = Path(name).stem
    result_dir = out / "runs" / variant
    summary_path = result_dir / (stem + ".json")
    if summary_path.exists():
        record = json.loads(summary_path.read_text(encoding="utf-8"))
        if record["episodes"] == episodes and record.get("tardiness_reward", "assignment") == tardiness_reward:
            return record
        raise ValueError(f"Existing result has a different training budget or tardiness reward: {summary_path}")
    schedule_dir = out / "schedules" if variant == "full" else out / "ablations" / variant
    model_dir = out / "models" / variant
    trace_dir = out / "traces"
    for directory in (result_dir, schedule_dir, model_dir, trace_dir):
        directory.mkdir(parents=True, exist_ok=True)
    workflow = Workflow(instance, deadline)
    env, features, actor = EventDrivenEnv(workflow), Features(workflow), Actor(seed, variant)
    training_start = time.perf_counter()
    learning_curve = []
    training_pairs = 0
    for _ in range(episodes):
        metrics, work = episode(env, features, actor, training=True, tardiness_reward=tardiness_reward)
        learning_curve.append(metrics)
        training_pairs += work["pairs"]
    training_s = time.perf_counter() - training_start
    checkpoint = model_dir / (stem + ".npz")
    np.savez(checkpoint, heads=actor.heads, gate=actor.gate, seed=seed, variant=variant)
    scoring_start = time.perf_counter()
    metrics, work = episode(env, features, actor, training=False)
    inference_s = time.perf_counter() - scoring_start
    env.write_schedule(schedule_dir / name)
    recorded = replay_schedule(instance, deadline, schedule_dir / name)
    if recorded != metrics:
        raise RuntimeError("Replay disagreed with measured metrics")
    if variant == "full":
        with gzip.open(trace_dir / (stem + ".jsonl.gz"), "wt", encoding="utf-8", compresslevel=3) as stream:
            traced, _ = episode(env, features, actor, training=False, trace=stream)
        if traced != metrics:
            raise RuntimeError("Traced rerun disagreed with deterministic inference")
    summary = {
        "instance": instance.stem,
        "group": group,
        "seed": seed,
        "variant": variant,
        "episodes": episodes,
        "tardiness_reward": tardiness_reward,
        "train_steps": len(workflow.tasks) * episodes,
        "train_pairs": training_pairs,
        "gradient_updates": actor.updates,
        "selection_parameters": actor.heads.size + (0 if variant == "fixed_weights" else actor.gate.size),
        "critic_parameters": actor.value.size,
        "train_s": training_s,
        "inference_s": inference_s,
        "online_fork_steps": 0,
        "learning_curve": learning_curve,
        **work, **recorded,
    }
    save_json(summary_path, summary)
    return summary


def develop(out, n, seed, communication):
    """Independent layered DAG reserved for mechanical checks and pilot runs."""
    rng = np.random.default_rng(seed)
    directory = out / "development_data"
    directory.mkdir(parents=True, exist_ok=True)
    instance = directory / f"dev_{n}_{seed}.json"
    deadline = instance.with_suffix(".csv")
    tasks = [{"task_id": str(i), "mi": float(rng.uniform(500, 4000))} for i in range(n)]
    edges = []
    for child in range(6, n):
        start = max(0, (child // 6 - 1) * 6)
        for parent in rng.choice(np.arange(start, child // 6 * 6), 2, replace=False):
            edges.append({"src": str(parent), "dst": str(child),
                          "data_kb": float(rng.uniform(50, 1500) * communication)})
    vms = [
        dict(vm_id=str(i), layer="fog" if i < 2 else "cloud", mips=mips,
             p_active_w=active, p_idle_w=idle, price_cent_per_s=price)
        for i, (mips, active, idle, price) in enumerate(
            [(40, 35, 7, 0.6), (58, 55, 17, 0.9), (80, 66, 21, 1.2), (125, 100, 24, 2.4)]
        )
    ]
    save_json(instance, dict(tasks=tasks, edges=edges, vms=vms, scenario="development",
                             net_profile={"bw_mbps": {"fog_fog": 5, "cloud_cloud": 9, "fog_cloud": 2}}))
    with deadline.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_id", "deadline_s"])
        writer.writerows((i, 145 * (1 + i // 6)) for i in range(n))
    return instance, deadline


def infer(args):
    with np.load(args.model, allow_pickle=False) as saved:
        actor = Actor(int(saved["seed"]), str(saved["variant"]))
        actor.heads[:] = saved["heads"]
        actor.gate[:] = saved["gate"]
    workflow = Workflow(args.instance, args.deadlines)
    env = EventDrivenEnv(workflow)
    result, _ = episode(env, Features(workflow), actor, False)
    args.schedule.parent.mkdir(parents=True, exist_ok=True)
    env.write_schedule(args.schedule)
    assert result == replay_schedule(args.instance, args.deadlines, args.schedule)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--episodes", type=int, default=20)
    run.add_argument("--tardiness-reward", choices=("assignment", "interval"), default="assignment",
                     help="Charge tardiness at assignment or as it accrues between decisions")
    run.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    run.add_argument("--groups", nargs="+")
    run.add_argument("--pilot", action="store_true")
    inference = commands.add_parser("infer")
    for name in ("model", "instance", "deadlines", "schedule"):
        inference.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "infer":
        infer(args)
        return
    default_output = DEFAULT
    if args.tardiness_reward == "interval":
        default_output = DEFAULT.with_name(DEFAULT.name + "-interval")
    out = (args.output or default_output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    hardware_path = out / "hardware.json"
    if hardware_path.exists():
        previous = json.loads(hardware_path.read_text(encoding="utf-8"))
        if previous.get("tardiness_reward", "assignment") != args.tardiness_reward:
            parser.error(f"Output directory contains a different tardiness reward: {out}")
    save_json(hardware_path, {
        "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpus": os.cpu_count(), "workers": args.workers,
        "python": platform.python_version(), "numpy": np.__version__, "accelerator": "none",
        "tardiness_reward": args.tardiness_reward,
    })
    if args.pilot:
        plan = []
        for n, seed, communication in ((30, 7211, 1), (120, 7212, 60)):
            instance, deadline = develop(out, n, seed, communication)
            plan.append((instance, deadline, "development", seed, f"{instance.stem}__seed{seed}.csv"))
    else:
        group_order = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")
        ordered = sorted(evaluation_plan(ROOT / "data"),
                         key=lambda row: (row[2], group_order.index(row[1])))
        plan = [
            (instance, ROOT / "deadlines" / (instance.stem + ".csv"), group, seed, name)
            for instance, group, seed, name in ordered
            if args.groups is None or group in args.groups
        ]
    jobs = [
        (*item, variant, 0 if variant == "untrained" else args.episodes, out)
        for variant in args.variants for item in plan
    ]
    if not jobs:
        parser.error("No matching jobs")
    print(f"Running {len(jobs)} jobs with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, job, args.tardiness_reward) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            print(f"{i}/{len(jobs)} {record['variant']} {record['instance']} "
                  f"seed={record['seed']} training={record['train_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
