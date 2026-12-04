"""Run a reproducible cohort with one validation-ready schedule per run."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from statistics import mean

from benchmark.batch_validate import evaluation_plan
from benchmark.core import Workflow, replay_schedule
from .baselines import daqtorl, mineft, random_ctrl
from .infer import VARIANTS, run

CONTROLS = ("daqtorl", "mineft", "random")


def development(group, seed):
    return seed in (42, 1042, 2042) if group in ("S1", "S2", "S3") else seed == 42


def execute(entry, config, root, variant, match_updates=False):
    instance, group, seed, filename = entry
    output = root / variant / "schedules" / filename
    deadline = Path("deadlines") / f"{instance.stem}.csv"
    record_path = output.parent.parent / "logs" / f"{output.stem}.result.json"
    matched_updates = None
    if match_updates and variant in VARIANTS and variant not in ("full", "untrained"):
        source = root / "full" / "logs" / f"{output.stem}.result.json"
        if not source.exists():
            raise ValueError(f"Full model result required before matching updates: {source}")
        matched_updates = json.loads(source.read_text(encoding="utf-8"))["budget"]["gradient_updates"]
    if record_path.exists() and output.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("config") != config or record.get("matched_updates") != matched_updates:
            raise ValueError(f"{record_path} already uses a different config")
        if replay_schedule(instance, deadline, output) != {
            key: record[key] for key in ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s", "assignments")
        }:
            raise ValueError(f"Existing schedule differs from the recorded result: {output}")
        return variant, filename, group, record
    if variant in CONTROLS:
        workflow = Workflow(instance, deadline)
        if variant == "daqtorl":
            env, budget = daqtorl.train(workflow, seed)
        elif variant == "mineft":
            env, budget = mineft.run(workflow), {"episodes": 0}
        else:
            env, budget = random_ctrl.run(workflow, seed), {"episodes": 0}
        output.parent.mkdir(exist_ok=True, parents=True)
        record_path.parent.mkdir(exist_ok=True, parents=True)
        env.write_schedule(output)
        record = {"instance": instance.stem, "seed": seed, "variant": variant, "budget": budget,
                  **replay_schedule(instance, deadline, output), "config": config}
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    else:
        record = run(instance, deadline, seed, output, config, variant, matched_updates=matched_updates)
    return variant, filename, group, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--subset", choices=("dev", "confirmatory", "all"), default="dev")
    parser.add_argument("--variants", nargs="+", choices=(*VARIANTS, *CONTROLS), default=["full"])
    parser.add_argument("--match-updates", action="store_true")
    parser.add_argument("--instance", action="append", help="Limit to specific workflow stems")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    entries = [entry for entry in evaluation_plan("data") if
               (args.subset == "all" or development(entry[1], entry[2]) == (args.subset == "dev"))
               and (not args.instance or entry[0].stem in args.instance)]
    if not entries:
        parser.error("No workflows match requested subset")
    args.output.mkdir(exist_ok=True, parents=True)
    metadata = args.output / "config.sha256"
    digest = hashlib.sha256(config_bytes).hexdigest()
    if metadata.exists() and metadata.read_text().strip() != digest:
        parser.error("This output directory was used with a different config")
    metadata.write_text(digest + "\n", encoding="ascii")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, entry, config, args.output, variant, args.match_updates): (entry[3], variant)
                   for entry in entries for variant in args.variants}
        for item in as_completed(futures):
            variant, name, group, record = item.result()
            print(variant, name, group, {key: record[key] for key in
                                        ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")}, flush=True)


if __name__ == "__main__":
    main()
