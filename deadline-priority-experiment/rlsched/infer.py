"""Train or reload one deterministic scheduler and write replay-checked evidence."""
import argparse
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from benchmark.core import Workflow, replay_schedule
from .train import Trainer

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "no_future", "fixed_preferences", "no_central",
            "no_set_attention", "no_bc", "untrained")


def write_jsonl(file, row):
    file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def run(instance, deadlines, seed, output, config, variant="full", checkpoint=None, matched_updates=None):
    if matched_updates is not None and matched_updates < 1:
        raise ValueError("matched_updates must be positive")
    if config["episodes"] < 1:
        raise ValueError("episodes must be positive")
    output.parent.mkdir(exist_ok=True, parents=True)
    records = output.parent.parent
    evidence = records / "evidence"
    logs = records / "logs"
    models = records / "models"
    for folder in (evidence, logs, models):
        folder.mkdir(exist_ok=True, parents=True)
    name = output.stem
    with gzip.open(logs / f"{name}.forecasts.jsonl.gz", "wt", encoding="utf-8") as probes, (
        logs / f"{name}.training.jsonl"
    ).open("w", encoding="utf-8") as curves:
        start = perf_counter()
        def record_curve(row):
            write_jsonl(curves, row)
            curves.flush()
            probes.flush()

        trainer = Trainer(Workflow(instance, deadlines), config, seed, variant,
                          lambda row: write_jsonl(probes, row), matched_updates=matched_updates)
        if checkpoint is None:
            trainer.train(record_curve)
            torch.save({"model": trainer.model.state_dict(), "seed": seed, "variant": variant,
                        "config": config, "instance": Path(instance).stem}, models / f"{name}.pt")
        else:
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if (saved["seed"], saved["variant"], saved["config"], saved["instance"]) != (
                    seed, variant, config, Path(instance).stem):
                raise ValueError("Checkpoint metadata differs from requested run")
            trainer.model.load_state_dict(saved["model"], strict=True)
            # The stage-specific scale is configuration, rather than a saved tensor.
            trainer.use_post_warm_start_scoring()
            trainer.refresh_graph()
        train_time = perf_counter() - start
    with gzip.open(evidence / f"{name}.jsonl.gz", "wt", encoding="utf-8") as events:
        start = perf_counter()
        env, latency, _ = trainer.episode(log=lambda row: write_jsonl(events, row))
        infer_time = perf_counter() - start
    pending = output.with_suffix(".pending")
    env.write_schedule(pending)
    direct = env.result()
    replayed = replay_schedule(instance, deadlines, pending)
    if direct != replayed:
        raise ValueError("Independent replay differs from the simulator outcome")
    pending.replace(output)
    record = {"instance": Path(instance).stem, "seed": seed, "variant": variant, **replayed,
              "budget": dict(trainer.budget), "training_wall_s": train_time, "inference_wall_s": infer_time,
              "latency_mean_s": float(latency.mean()), "latency_p95_s": float(np.quantile(latency, 0.95)),
              "parameters": sum(p.numel() for p in trainer.model.parameters()),
              "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
              "config": config, "matched_updates": matched_updates}
    if "post_warm_start_imitation_scale" in config:
        record["evaluation_imitation_scale"] = trainer.model.imitation_scale
    (logs / f"{name}.result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--deadlines", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--config", type=Path, default=ROOT / "config/eacr-start.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--matched-updates", type=int)
    args = parser.parse_args()
    run(args.instance, args.deadlines, args.seed, args.out,
        json.loads(args.config.read_text(encoding="utf-8-sig")), args.variant, args.checkpoint, args.matched_updates)


if __name__ == "__main__":
    main()
