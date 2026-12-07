"""Run independent development or the frozen official evaluation."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

from benchmark.batch_validate import evaluation_plan
from run import develop
from .training import SETUP, VARIANTS, digest, fit_run

ENGINE = Path(__file__).resolve().parents[1]
EXP = ENGINE.parent / "docs/experiments/46-honest-rl"
DEVELOPMENT = ((72, 46201, 0.5), (144, 46202, 1.0), (240, 46203, 3.0))


def dev(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    from benchmark import Workflow
    from rlsched.baselines import mineft
    from scheduler import METRICS
    from .features import Features
    import numpy as np
    entries = []
    for n, seed, communication in DEVELOPMENT:
        instance, deadlines = develop(output, n, seed, communication)
        workflow = Workflow(instance, deadlines)
        baseline = mineft.run(workflow).result()
        unit = Features(workflow).scales
        scales = np.maximum([baseline[k] for k in METRICS], unit * n)
        entries.append((instance, deadlines, seed, scales))
    ledger = []
    jobs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, imitation in enumerate((0.10, 0.25)):
            config = {**SETUP, "imitation_loss": imitation}
            for instance, deadlines, seed, scales in entries:
                job = pool.submit(fit_run, instance, deadlines, seed, config, "full", output / f"arm-{i}")
                jobs[job] = imitation, scales
        for job in as_completed(jobs):
            imitation, scales = jobs[job]
            row = job.result()
            quality = float(np.mean([row[k] / scale for k, scale in zip(METRICS, scales)]))
            ledger.append({"weight": imitation, "normalized_mean": quality, **row})
            print(row["instance"], imitation, quality, flush=True)
    ledger.sort(key=lambda r: (r["weight"], r["instance"]))
    (output / "selection.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    selected = min((0.10, 0.25), key=lambda x: sum(r["normalized_mean"] for r in ledger if r["weight"] == x))
    print("Selected imitation weight", selected, flush=True)
    (EXP / "frozen.json").write_text(json.dumps({**SETUP, "imitation_loss": selected}, indent=2) + "\n",
                                    encoding="utf-8")
    (EXP / "frozen.sha256").write_text(digest(EXP / "frozen.json") + "  frozen.json\n", encoding="ascii")


def official(output, workers):
    config_path = EXP / "frozen.json"
    frozen = (EXP / "frozen.sha256").read_text().split()[0]
    if digest(config_path) != frozen:
        raise ValueError("The frozen config differs from its preregistered checksum")
    for name in ("frozen.json", "frozen.sha256", "PREREGISTRATION.md"):
        path = EXP / name
        tracked = subprocess.check_output(["git", "show", f"HEAD:{path.relative_to(ENGINE.parent).as_posix()}"])
        if tracked.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"{name} must be committed before official runs")
    config = json.loads(config_path.read_bytes())
    if config["episodes"] != 20:
        raise ValueError("Official trained conditions require exactly twenty RL episodes")
    plan = evaluation_plan(ENGINE / "data")
    jobs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for instance, group, seed, filename in plan:
            deadline = ENGINE / "deadlines" / (instance.stem + ".csv")
            for variant in VARIANTS:
                folder = output / variant
                row = folder / "records" / (Path(filename).stem + ".json")
                if row.exists():
                    prior = json.loads(row.read_bytes())
                    if prior["config"] != config or prior["schedule_sha256"] != digest(folder / "schedules" / filename):
                        raise ValueError(f"Finished result changed: {row}")
                    continue
                jobs.append(pool.submit(fit_run, instance, deadline, seed, config, variant, folder))
        for job in as_completed(jobs):
            row = job.result()
            print(row["variant"], row["instance"], row["seed"], row["sla_tardiness_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("develop", "official"):
        sub = subs.add_parser(name)
        sub.add_argument("--out", type=Path, default=EXP / ("development" if name == "develop" else "official"))
        sub.add_argument("--workers", type=int, default=6)
    infer = subs.add_parser("infer")
    for name in ("instance", "deadlines", "checkpoint", "out"):
        infer.add_argument("--" + name, type=Path, required=True)
    infer.add_argument("--seed", type=int, required=True)
    infer.add_argument("--variant", choices=VARIANTS, default="full")
    args = parser.parse_args()
    if args.command == "develop":
        dev(args.out, args.workers)
    elif args.command == "official":
        official(args.out, args.workers)
    else:
        config = json.loads((EXP / "frozen.json").read_bytes())
        row = fit_run(args.instance, args.deadlines, args.seed, config, args.variant, args.out, args.checkpoint)
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
