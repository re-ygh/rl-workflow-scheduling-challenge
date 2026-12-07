"""Run four remaining Montage seeds with the exact Experiment 08 configuration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
SEEDS = (1042, 2042, 3042, 4042)
INPUT = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")


def run_seed(seed, output):
    folder = output / f"seed-{seed}"
    folder.mkdir()
    command = [
        sys.executable, "-u", "-X", "utf8", "-B", "-m", "rlsched.infer",
        "--instance", str(INPUT), "--deadlines", str(DEADLINES), "--seed", str(seed),
        "--config", str(output / "config.json"),
        "--out", str(folder / "full/schedules" / f"Montage_1000__seed{seed}.csv"),
    ]
    started_at = datetime.now().astimezone().isoformat()
    print(f"START seed={seed}", flush=True)
    with (folder / "train-console.log").open("xb") as file:
        start = perf_counter()
        completed = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=False)
        seconds = perf_counter() - start
    timing = {
        "seed": seed,
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(),
        "process_wall_s": seconds,
        "exit_code": completed.returncode,
    }
    (folder / "process-timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"FINISH seed={seed} exit={completed.returncode} wall_s={seconds:.2f}", flush=True)
    return timing


def main(output):
    # Keep launch preflight in a separate process, so the four workers own their CPU threads.
    output.mkdir()
    config = (BASELINE / "config.json").read_bytes()
    parsed = json.loads(config)
    if parsed["imitation_scale"] != 0.025 or parsed["episodes"] != 20 or parsed["threads"] != 1:
        raise ValueError("Expected the frozen 0.025 Montage setup")
    if "post_warm_start_imitation_scale" in parsed:
        raise ValueError("Expected the persistent imitation configuration")
    (output / "config.json").write_bytes(config)
    run_args = {
        "seeds": SEEDS,
        "workers": len(SEEDS),
        "config_sha256": hashlib.sha256(config).hexdigest(),
    }
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        futures = [pool.submit(run_seed, seed, output) for seed in SEEDS]
        timings = [future.result() for future in futures]
    run_args["batch_wall_s"] = perf_counter() - start
    run_args["timings"] = timings
    (output / "batch-timing.json").write_text(json.dumps(run_args, indent=2), encoding="utf-8")
    if any(row["exit_code"] for row in timings):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    main(parser.parse_args().out)
