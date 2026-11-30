"""Compare the three independently replayed arms of the reward timing experiment."""
import argparse
import json
from math import isclose
from pathlib import Path

from analyze import GROUPS, key, paired, rows, values, write
from benchmark.batch_validate import evaluation_plan
from run import METRICS, ROOT


def load_arm(directory, replay_file, label, variant, reward, episodes, expected):
    replayed = rows(directory / replay_file)
    if len(replayed) != len(expected) or {key(row) for row in replayed} != expected:
        raise ValueError(f"Expected the complete official instance and seed plan in {replay_file}")

    results = []
    for row in sorted(replayed, key=key):
        instance, group, seed = key(row)
        record_path = directory / "runs" / variant / f"{instance}__seed{seed}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        expected_config = (key(row), variant, reward, episodes)
        actual_config = (key(record), record["variant"], record["tardiness_reward"], record["episodes"])
        if actual_config != expected_config or record["selection_parameters"] != 76:
            raise ValueError(f"Unexpected run configuration in {record_path}")

        metrics = {name: float(row[name]) for name in METRICS}
        assignments = int(row["assignments"])
        if (record["assignments"] != assignments or record["train_steps"] != assignments * episodes
                or any(not isclose(value, record[name], rel_tol=1e-11, abs_tol=1e-7)
                       for name, value in metrics.items())):
            raise ValueError(f"Replayed outcomes or training steps disagree with {record_path}")
        results.append({
            "arm": label, "instance": instance, "group": group, "seed": seed,
            "episodes": episodes, **metrics, "assignments": assignments,
            "train_steps": record["train_steps"], "train_pairs": record["train_pairs"],
            "gradient_updates": record["gradient_updates"], "train_s": record["train_s"],
            "inference_s": record["inference_s"], "online_fork_steps": record["online_fork_steps"],
        })
    return results


def summarize_groups(arms):
    results = []
    for group in GROUPS:
        members = {arm: [run for run in records if run["group"] == group]
                   for arm, records in arms.items()}
        for metric in METRICS:
            summary = {"group": group, "metric": metric, "n": len(members["assignment"])}
            for arm, records in members.items():
                numbers = values(records, metric)
                summary[f"{arm}_mean"] = float(numbers.mean())
                summary[f"{arm}_sd"] = float(numbers.std(ddof=1))
            assignment = summary["assignment_mean"]
            improvement = assignment - summary["interval_mean"]
            summary["interval_improvement"] = improvement
            summary["interval_improvement_pct"] = 100 * improvement / assignment if assignment > 1e-12 else ""
            results.append(summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing assignment and interval runs")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the comparison tables")
    args = parser.parse_args()

    expected = {(instance.stem, group, seed) for instance, group, seed, _ in evaluation_plan(ROOT / "data")}
    assignment = args.runs / "assignment"
    interval = args.runs / "interval"
    arms = {
        "assignment": load_arm(assignment, "validated_metrics.csv", "assignment", "full", "assignment", 20, expected),
        "interval": load_arm(interval, "validated_metrics.csv", "interval", "full", "interval", 20, expected),
        "untrained": load_arm(assignment, "validated_untrained.csv", "untrained", "untrained", "assignment", 0, expected),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "runs.csv", [row for records in arms.values() for row in records])
    write(args.output / "groups.csv", summarize_groups(arms))
    write(args.output / "paired_synthetic.csv", paired(arms["interval"], arms["assignment"], "assignment"))
    print(f"Compared {len(expected)} replayed schedules in each of the three arms")


if __name__ == "__main__":
    main()
