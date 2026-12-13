"""Summarize the paired experiment 51 interventions, weighting DAGs equally."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .audit import write
from .fork_ranking import ARMS
from .policy import METRICS


def sign(value):
    if abs(value) <= 1e-8:
        return 0
    return 1 if value > 0 else -1


def rank_cost(rows, arm):
    """Higher score should predict lower terminal cost. Exclude actual ties."""
    points = []
    for left, right in combinations(rows, 2):
        better = sign(float(right["cost_cents"]) - float(left["cost_cents"]))
        if better:
            score = f"score_{arm}"
            preference = sign(float(left[score]) - float(right[score]))
            points.append((1 + preference * better) / 2)
    return points


def summarize_grid(states):
    by_seed = defaultdict(list)
    grid = []
    for (seed, step), rows in states.items():
        if rows[0]["grid"] == "0":
            continue
        scores = {arm: rank_cost(rows, arm) for arm in ARMS}
        count = len(scores["full"])
        record = dict(seed=seed, step=step, actions=len(rows), comparisons=count,
                      **{arm: mean(points) if count else None for arm, points in scores.items()})
        if count:
            by_seed[seed].append(record)
        grid.append(record)
    graphs = []
    for seed, sample in by_seed.items():
        graphs.append(dict(seed=seed, ranked_states=len(sample),
                           comparisons=sum(r["comparisons"] for r in sample),
                           **{arm: mean(r[arm] for r in sample) for arm in ARMS}))
    return grid, graphs


def forecast_errors(grid_rows):
    rivals = [row for row in grid_rows if row["rival"]]
    delays = [abs(float(r["estimated_delay_s"]) - float(r["actual_delay_s"]))
              for r in grid_rows if r["actual_delay_s"]]
    errors = dict(delay_n=len(delays), delay_mae_s=mean(delays), rival_n=len(rivals))
    for arm, field in (("full", "spill"), ("simple", "simple_spill"), ("zero", None)):
        residuals = []
        cents = []
        for row in rivals:
            estimate = float(row[field]) if field else 0.
            error = abs(estimate - float(row["actual_spill"]))
            residuals.append(error)
            cents.append(error * float(row["cents_per_unit"]))
        errors[arm] = dict(mae_normalized=mean(residuals), mae_cents=mean(cents))
    return errors


def rival_contrasts(states):
    """Post hoc check of spill alone, comparing actions with the same rival."""
    counts = dict(correct=0, incorrect=0, abstained=0, actual_ties=0)
    for rows in states.values():
        if rows[0]["grid"] == "0":
            continue
        for left, right in combinations(rows, 2):
            if not left["rival"] or left["rival"] != right["rival"]:
                continue
            actual = sign(float(left["actual_spill"]) - float(right["actual_spill"]))
            predicted = sign(float(left["spill"]) - float(right["spill"]))
            if not actual:
                counts["actual_ties"] += 1
            elif not predicted:
                counts["abstained"] += 1
            elif predicted == actual:
                counts["correct"] += 1
            else:
                counts["incorrect"] += 1
    return counts


def compare_picks(states):
    comparisons = []
    for (seed, step), rows in states.items():
        picks = {}
        for arm in ARMS:
            chosen, = [row for row in rows if row[f"pick_{arm}"] == "1"]
            picks[arm] = chosen
        full = picks["full"]
        for arm in ARMS[1:]:
            other = picks[arm]
            if full is other:
                continue
            # Only the zero contrast has exhaustive coverage outside the grid.
            if arm != "zero" and full["grid"] == "0":
                continue
            comparisons.append(dict(
                seed=seed, step=step, grid=full["grid"], control=arm,
                full=full["candidate"], alternative=other["candidate"],
                **{key: float(other[key]) - float(full[key]) for key in METRICS},
            ))
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    states = defaultdict(list)
    with (out / "forks.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        states[int(row["seed"]), int(row["step"])].append(row)
    grid, graphs = summarize_grid(states)
    differences = compare_picks(states)
    with (out / "audit.csv").open(newline="") as stream:
        expected = sum(int(row["forecast_changes"]) for row in csv.DictReader(stream))
    if expected != sum(r["control"] == "zero" for r in differences):
        raise ValueError("Incomplete coverage of decisions changed by the forecast")
    summary = dict(
        states=len(states), grid_states=len(grid), fork_count=len(rows),
        fork_steps=sum(int(r["steps"]) for r in rows),
        fork_runtime_s_sum=sum(float(r["fork_runtime_s"]) for r in rows),
        ranked_graphs=len(graphs), ranked_states=sum(r["ranked_states"] for r in graphs),
        comparisons=sum(r["comparisons"] for r in graphs),
        ranking={arm: mean(r[arm] for r in graphs) for arm in ARMS},
        grid_errors=forecast_errors([r for r in rows if r["grid"] == "1"]),
        same_rival_post_hoc=rival_contrasts(states),
        simple_spill_matches=sum(float(r["spill"]) == float(r["simple_spill"]) for r in rows),
        changed_decisions={},
    )
    for control in ARMS[1:]:
        sample = [r for r in differences if r["control"] == control]
        counts = {}
        for key in METRICS:
            deltas = [sign(r[key]) for r in sample]
            counts[key] = dict(wins=deltas.count(1), ties=deltas.count(0), losses=deltas.count(-1))
        summary["changed_decisions"][control] = dict(n=len(sample), **counts)
    write(out / "grid.csv", grid)
    write(out / "graphs.csv", graphs)
    if differences:
        write(out / "changes.csv", differences)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
