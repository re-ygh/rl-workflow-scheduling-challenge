"""Train the frozen reservation policy on official instances with spawn-safe settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import platform
from pathlib import Path
import os

import multi_rival as policy
import run
from benchmark.batch_validate import evaluation_plan


def fit(item):
    job, count, penalty = item
    policy.configure(count, penalty)
    return run.execute(job, "interval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--penalty", type=float, default=4.0)
    parser.add_argument("--variants", nargs="+", choices=policy.VARIANTS,
                        default=["full", "no_reservation"])
    args = parser.parse_args()
    if args.count < 1 or args.penalty < 0:
        parser.error("count must be positive and penalty nonnegative")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = out / "settings.json"
    settings = dict(count=args.count, penalty=args.penalty, episodes=20, tardiness_reward="interval")
    if config.exists() and json.loads(config.read_text()) != settings:
        parser.error("existing output has different settings")
    if not config.exists() and (out / "runs").exists():
        parser.error("existing runs have no configuration record")
    run.save_json(config, settings)
    run.save_json(out / "hardware.json", dict(platform=platform.platform(), cpu=os.environ.get("PROCESSOR_IDENTIFIER"),
                  logical_cpus=os.cpu_count(), workers=args.workers, python=platform.python_version(),
                  numpy=run.np.__version__))
    jobs = []
    for arm in args.variants:
        for instance, group, seed, name in evaluation_plan(run.ROOT / "data"):
            due = run.ROOT / "deadlines" / instance.with_suffix(".csv").name
            job = (instance, due, group, seed, name, arm, 0 if arm == "untrained" else 20, out)
            jobs.append((job, args.count, args.penalty))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit, job) for job in jobs]
        for index, future in enumerate(run.as_completed(futures), 1):
            record = future.result()
            print(f"{index}/{len(jobs)} {record['variant']} {record['instance']} {record['seed']}", flush=True)


if __name__ == "__main__":
    main()

