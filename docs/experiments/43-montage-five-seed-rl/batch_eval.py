"""Launch five independently trained Montage runs from one frozen configuration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[2]
ENGINE = REPO / "deadline-priority-experiment"
ACTOR = EXPERIMENT / "train_actor.py"
INSTANCE = ENGINE / "data/Montage_1000.json"
DEADLINES = ENGINE / "deadlines/Montage_1000.csv"
PAPER = REPO / "docs/experiments/08-eacr-montage-seed42/paper-reference.json"
SEEDS = (42, 1042, 2042, 3042, 4042)
EPISODES = 20
TASKS = 1000
ARTIFACTS = ("schedule.csv", "checkpoint.pt", "trace.jsonl.gz", "training.jsonl", "metrics.json")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(actor, extra):
    code_paths = [*EXPERIMENT.glob("*.py")]
    for package in ("benchmark", "rlsched"):
        code_paths.extend((ENGINE / package).rglob("*.py"))
    paths = {path.resolve() for path in [*code_paths, actor, INSTANCE, DEADLINES, PAPER, *extra]}
    outside = [str(path) for path in paths if not path.is_relative_to(REPO)]
    if outside:
        raise ValueError(f"Frozen source files must be inside the repository: {outside}")
    return {path.relative_to(REPO).as_posix(): sha256(path) for path in sorted(paths)}


def verify_sources(sources):
    changed = []
    for name, digest in sources.items():
        path = (REPO / name).resolve()
        if not path.is_relative_to(REPO) or not path.is_file() or sha256(path) != digest:
            changed.append(name)
    if changed:
        raise ValueError(f"Frozen source changed or disappeared: {changed}")


def check_run_artifacts(folder, seed):
    for name in ARTIFACTS:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty run artifact: {path}")
    row = read_json(folder / "metrics.json")
    if row["seed"] != seed:
        raise ValueError(f"{folder}: expected seed {seed}, found {row['seed']}")
    budget = row.get("budget", row)
    if budget.get("episodes") != EPISODES or budget.get("real_training_steps") != EPISODES * TASKS:
        raise ValueError(f"{folder}: expected {EPISODES} RL episodes and {EPISODES * TASKS} RL steps")
    return row


def actor_command(actor, config, seed, output, checkpoint=None):
    entry = "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    command = [
        sys.executable, "-u", "-X", "utf8", "-B", "-c", entry, str(actor),
        "--seed", str(seed), "--config", str(config), "--out", str(output),
    ]
    if checkpoint is not None:
        command.extend(("--checkpoint", str(checkpoint)))
    return command


def actor_environment(seed):
    return {**os.environ, **dict.fromkeys(THREAD_VARIABLES, "1"), "PYTHONHASHSEED": str(seed)}


def run_seed(seed, output, config, actor, freeze):
    staging = output / "staging" / f"seed-{seed}"
    final = output / f"seed-{seed}"
    console = output / "console" / f"seed-{seed}.log"
    status = {
        "seed": seed,
        "started_at": datetime.now().astimezone().isoformat(),
        "result": "failed",
        "process_exit_code": None,
        "directory": staging.relative_to(output).as_posix(),
        "console": console.relative_to(output).as_posix(),
    }
    start = perf_counter()
    print(f"START seed={seed}", flush=True)
    command = actor_command(actor, config, seed, staging)
    try:
        verify_sources(freeze["sources"])
        if sha256(config) != freeze["config_sha256"]:
            raise ValueError("Frozen configuration changed before launch")
        with console.open("xb") as file:
            finished = subprocess.run(
                command, cwd=ENGINE, env=actor_environment(seed), stdout=file, stderr=subprocess.STDOUT, check=False,
            )
        status["process_exit_code"] = finished.returncode
        if finished.returncode:
            raise RuntimeError(f"Trainer exited {finished.returncode}; inspect {console}")
        check_run_artifacts(staging, seed)
        if sha256(config) != freeze["config_sha256"]:
            raise ValueError("Frozen configuration changed during training")
        if not (staging.resolve().is_relative_to(output) and final.resolve().parent == output):
            raise ValueError("Seed directories must remain inside the batch directory")
        if final.exists():
            raise FileExistsError(final)
        staging.rename(final)
        status["directory"] = final.relative_to(output).as_posix()
        status["result"] = "completed"
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        status["error"] = str(error)
    status["finished_at"] = datetime.now().astimezone().isoformat()
    status["process_wall_s"] = perf_counter() - start
    write_json(output / "status" / f"seed-{seed}.json", status)
    print(f"FINISH seed={seed} {status['result']} wall_s={status['process_wall_s']:.2f}", flush=True)
    return status


def main(args):
    config_contents = args.config.read_bytes()
    settings = json.loads(config_contents.decode("utf-8-sig"))
    if settings["episodes"] != EPISODES or settings["threads"] != 1:
        raise ValueError(f"Expected {EPISODES} RL episodes and one thread in the frozen configuration")
    output = args.out.resolve()
    actor = args.actor.resolve()
    sources = source_manifest(actor, args.source)
    actor_path = actor.relative_to(REPO).as_posix()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("staging", "status", "console"):
        (output / folder).mkdir()
    config = output / "frozen_config.json"
    config.write_bytes(config_contents)
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    freeze = {
        "seeds": SEEDS,
        "workers": args.workers,
        "threads_per_worker": 1,
        "episodes": EPISODES,
        "repo_commit_at_launch": head,
        "config_sha256": sha256(config),
        "actor_entry": actor_path,
        "actor_sha256": sources[actor_path],
        "reload": {
            "working_directory": ENGINE.relative_to(REPO).as_posix(),
            "checkpoint_flag": "--checkpoint",
            "checkpoint_artifact": "checkpoint.pt",
            "config_artifact": "frozen_config.json",
        },
        "sources": sources,
        "frozen_at": datetime.now().astimezone().isoformat(),
    }
    write_json(output / "freeze.json", freeze)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, seed, output, config, actor, freeze) for seed in SEEDS]
        statuses = [future.result() for future in futures]

    sources_unchanged = source_manifest(actor, args.source) == sources
    config_unchanged = sha256(config) == freeze["config_sha256"]
    complete = sources_unchanged and config_unchanged and all(s["result"] == "completed" for s in statuses)
    write_json(output / "batch.json", {
        "state": "completed" if complete else "incomplete",
        "sources_unchanged": sources_unchanged,
        "config_unchanged": config_unchanged,
        "batch_wall_s": perf_counter() - start,
        "statuses": statuses,
    })
    return 0 if complete else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--actor", type=Path, default=ACTOR, help="Repository training entry point")
    parser.add_argument("--out", type=Path, required=True, help="New batch directory")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--source", type=Path, action="append", default=[], help="Extra repository file to freeze")
    raise SystemExit(main(parser.parse_args()))
