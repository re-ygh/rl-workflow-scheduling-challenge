"""Optimistic makespan-energy-cost ceiling against a complete replayed reference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from benchmark.batch_validate import evaluation_plan
from queue_bounds import bound

from analysis.feasibility import METRICS, PAPER
from analysis.stats import csv_rows, key, write_csv


def run(comparators, output):
    expected = {(path.stem, seed): group for path, group, seed, _ in evaluation_plan("data")}
    workflows = defaultdict(list)
    for path, group, seed, _ in evaluation_plan("data"):
        if group in ("S1", "S2", "S3") or seed == 42:
            workflows[group].append(json.loads(path.read_text(encoding="utf-8")))
    reference = {row["group"]: [float(row[k]) for k in METRICS[:3]] for row in csv_rows(PAPER)}
    reference_means = {"published_paper": reference}
    for path in comparators:
        rows = csv_rows(path)
        matches = {key(row): row["group"] for row in rows}
        if len(rows) != len(expected) or expected != matches:
            raise ValueError(f"{path} must contain the complete verified 45-run plan")
        label = "current_submission" if path.parent.name == "pressure-results" else path.parent.name
        reference_means[label] = {
            group: [mean(float(row[metric]) for row in rows if row["group"] == group)
                    for metric in METRICS[:3]] for group in workflows
        }
    output.parent.mkdir(exist_ok=True, parents=True)
    records = []
    for label, means in reference_means.items():
        for group, items in workflows.items():
            first, _, _ = means[group]
            floor, ceiling = bound(items, means[group])
            records.append(dict(reference=label, group=group, makespan_floor_s=floor,
                                makespan_5pct_target_s=0.95 * first,
                                max_joint_makespan_energy_cost_gain_pct=ceiling))
    write_csv(output, records)
    print(f"Wrote {len(records)} reference bound rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.against, args.output)
