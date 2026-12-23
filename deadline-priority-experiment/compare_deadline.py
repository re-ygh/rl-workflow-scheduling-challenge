"""Compare matched runs of the new policy with archived benchmark results."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "deadline-results")
    args = parser.parse_args()
    with (ROOT / "pressure-results" / "submission-2026-11-30" / "validated_metrics.csv").open(newline="", encoding="utf-8") as source:
        baseline = list(csv.DictReader(source))
    if len(baseline) != 45:
        raise ValueError("Expected all 45 archived benchmark results")
    paired = defaultdict(list)
    results = args.results
    for row in baseline:
        filename = f"{row['instance']}__seed{row['seed']}.json"
        variants = {}
        for variant in ("full", "untrained"):
            variants[variant] = json.loads(
                (results / "runs" / variant / filename).read_text(encoding="utf-8")
            )
        for variant, record in variants.items():
            expected_episodes = 20 if variant == "full" else 0
            if record["episodes"] != expected_episodes or record["selection_parameters"] != 76:
                raise ValueError(f"Unexpected configuration for {variant} {filename}")
            if (record["instance"], record["group"], str(record["seed"])) != (
                row["instance"], row["group"], row["seed"]
            ):
                raise ValueError(f"Unmatched run for {variant} {filename}")
        for metric in METRICS:
            paired[row["group"], metric].append(
                (float(row[metric]), variants["full"][metric], variants["untrained"][metric])
            )

    output = results / "comparison.csv"
    with output.open("x", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow(("group", "metric", "runs", "previous_mean", "new_trained_mean",
                         "new_untrained_mean", "improvement_pct_vs_previous",
                         "trained_wins_vs_previous", "trained_wins_vs_new_untrained"))
        for (group, metric), runs in sorted(paired.items()):
            old, trained, untrained = map(mean, zip(*runs))
            improvement = 100 * (old - trained) / old if old else None
            writer.writerow((group, metric, len(runs), old, trained, untrained, improvement,
                             sum(b < a for a, b, _ in runs), sum(b < c for _, b, c in runs)))
            print(group, metric, f"{improvement:+.2f}%" if improvement is not None else "undefined")


if __name__ == "__main__":
    main()
