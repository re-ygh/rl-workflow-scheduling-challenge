"""Run the frozen lookahead and its matched controls on each unique course DAG."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import runpy
from statistics import median
import subprocess
from time import perf_counter

from benchmark.batch_validate import evaluation_plan


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "deadline-priority-experiment"
REVISION = "c1f2ae6e3a4209deabc3682e42ea0d92b56c3fee"
LOOKAHEAD = ROOT / "docs/experiments/32-lookahead-cost-guard/lookahead.py"
FRACTION = 0.10
ARMS = ("minimum_eft", "guard_0.10", "lookahead_0.10")


def verify_inputs(paths):
    hashes = {}
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        recorded = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REVISION}:{name}"])
        local = path.read_bytes()
        if path.is_relative_to(BASE / "rlsched"):
            local = local.replace(b"\r\n", b"\n")
        if recorded != local:
            raise ValueError(f"{name} differs from the frozen baseline {REVISION}")
        hashes[name] = hashlib.sha256(recorded).hexdigest()
    return hashes


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[(row["group"], row["arm"])].append(row)
        by_arm[("all", row["arm"])].append(row)

    summaries = []
    for (group, arm), matching in sorted(by_arm.items()):
        gains = [row["cost_gain_pct"] for row in matching]
        summaries.append({
            "group": group, "arm": arm, "workflows": len(matching),
            "cost_wins": sum(gain > 1e-8 for gain in gains),
            "cost_ties": sum(abs(gain) <= 1e-8 for gain in gains),
            "cost_losses": sum(gain < -1e-8 for gain in gains),
            "median_cost_gain_pct": median(gains),
            "quality_passes": sum(row["quality_pass"] for row in matching),
            "worst_makespan_gain_pct": min(row["makespan_gain_pct"] for row in matching),
            "worst_energy_gain_pct": min(row["energy_gain_pct"] for row in matching),
            "max_tardiness_delta_s": max(row["tardiness_delta_s"] for row in matching),
            "hypothetical_steps": sum(row["hypothetical_steps"] for row in matching),
            "hypothetical_wall_s": sum(row["hypothetical_wall_s"] for row in matching),
            "median_inference_wall_s": median(row["inference_wall_s"] for row in matching),
        })
    return summaries


def main(output):
    unique = {}
    for path, group, seed, _ in evaluation_plan(BASE / "data"):
        unique.setdefault(path, (group, seed))
    deadlines = {path: BASE / "deadlines" / f"{path.stem}.csv" for path in unique}
    sources = (
        LOOKAHEAD, LOOKAHEAD.parent.parent / "29-transferable-cost-guard/pilot.py",
        BASE / "benchmark/core.py", BASE / "benchmark/batch_validate.py",
        BASE / "rlsched/baselines/mineft.py", BASE / "rlsched/fastfork.py",
    )
    hashes = verify_inputs((*sources, *unique, *deadlines.values()))
    frozen = runpy.run_path(LOOKAHEAD)
    prior = frozen["PRIOR"]
    (output / "schedules").mkdir(parents=True, exist_ok=False)
    rows, forks = [], []
    start = perf_counter()
    for path, (group, seed) in unique.items():
        record = {"phase": "official_descriptive", "instance": path,
                  "deadlines": deadlines[path], "seed": seed}
        baseline = frozen["without_forks"](prior["run"](record, ARMS[0], output))
        immediate = frozen["without_forks"](prior["run"](record, ARMS[1], output, FRACTION))
        chosen, checks = frozen["run"](record, ARMS[2], baseline, output, FRACTION)
        verified = [{**prior["compare"](value, baseline), "group": group}
                    for value in (baseline, immediate, chosen)]
        rows.extend(verified)
        forks.extend(checks)
        print(f"{len(rows) // len(ARMS)}/{len(unique)} {path.stem} "
              f"cost_gain_pct={verified[-1]['cost_gain_pct']:.8f} "
              f"quality_pass={verified[-1]['quality_pass']}", flush=True)

    write_csv(output / "paired_metrics.csv", rows)
    groups = summarize(rows)
    write_csv(output / "groups.csv", groups)
    with (output / "fork_outcomes.jsonl").open("x", encoding="utf-8") as file:
        for row in forks:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    result = {
        "source_revision": REVISION, "verified_input_sha256": hashes,
        "workflows": len(unique), "schedules": len(rows),
        "training_episodes": 0, "wall_s": perf_counter() - start,
        "planning": next(row for row in groups if row["group"] == "all" and row["arm"] == ARMS[2]),
    }
    prior["write_json"](output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
