"""Graph-balanced summaries of experiment 52. Reads archived data only."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .analyze_forks import rank_cost, sign
from .audit import write
from .horizons import CONTROLS, HORIZONS, METHODS, TASKS
from .policy import METRICS


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(pairs):
    summary = {"n": len(pairs)}
    for key in METRICS:
        raw = [float(control[key]) - float(target[key]) for control, target in pairs]
        outcomes = [sign(x) for x in raw]
        gains = [100 * delta / float(control[key]) for delta, (control, _) in zip(raw, pairs)
                 if float(control[key]) != 0]
        summary[key] = dict(wins=outcomes.count(1), ties=outcomes.count(0), losses=outcomes.count(-1),
                            mean_pct=mean(gains) if gains else None, pct_n=len(gains),
                            median_pct=median(gains) if gains else None)
    return summary


def realized_placements(out, seeds):
    """Post hoc check: does the predicted rival VM survive repeated replanning?"""
    records = []
    for seed in seeds:
        for arm in HORIZONS:
            stem = out / "trajectories" / f"{seed}-{arm}"
            placements = {r["task_id"]: r["vm_id"] for r in read(stem.with_suffix(".csv"))}
            with gzip.open(stem.with_suffix(".jsonl.gz"), "rt") as f:
                for row in map(json.loads, f):
                    pick = row["picks"][arm]
                    rival = row["rivals"][pick][0]
                    if rival is None:
                        continue
                    _, vm, _ = row["probes"][pick]
                    records.append(dict(seed=seed, method=arm, step=row["step"], rival=rival,
                                        predicted=vm, actual=placements[rival],
                                        changed=int(row["picks"]["full"] != pick)))
    write(out / "placements.csv", records)


def analyze(out):
    trials = read(out / "trajectories.csv")
    by_id = {(int(t["seed"]), t["arm"]): t for t in trials}
    seeds = sorted({s for s, _ in by_id})
    if len(seeds) != 9 or len(by_id) != len(trials) or len(trials) != 7 * len(seeds):
        raise ValueError("Expected 9 complete blocks")
    rows = read(out / "forks.csv")
    states = defaultdict(list)
    for r in rows:
        states[int(r["seed"]), int(r["step"])].append(r)
    rivals = [r for r in rows if r["grid"] == "1" and r["rival"]]
    picks = {}
    grid = []
    for (seed, step), group in states.items():
        picks[seed, step] = {}
        for a in METHODS:
            winner, = [r for r in group if r["pick_" + a] == "1"]
            picks[seed, step][a] = winner
        if group[0]["grid"] == "1":
            ranks = {a: rank_cost(group, a) for a in METHODS}
            grid.append(dict(seed=seed, step=step, comparisons=len(ranks["full"]),
                             **{a: mean(r) if r else None for a, r in ranks.items()}))
    graphs = []
    for s in seeds:
        ranked = [r for r in grid if r["seed"] == s and r["comparisons"]]
        graphs.append(dict(seed=s, states=len(ranked), comparisons=sum(r["comparisons"] for r in ranked),
                           **{a: mean(r[a] for r in ranked) for a in METHODS}))
    summary = dict(graphs=len(seeds), shared_decisions=TASKS * len(seeds), fork_count=len(rows),
                   fork_steps=sum(int(r["steps"]) for r in rows), states=len(states),
                   grid_count=len(grid), comparisons=sum(r["comparisons"] for r in grid),
                   grid_rivals=len(rivals), methods={}, comparisons_by_control={})
    differences = []
    for a in METHODS:
        runs = [by_id[s, a] for s in seeds]
        errors = [abs(float(r["forecast_" + a]) - float(r["actual_spill"])) for r in rivals]
        cents = [e * float(r["cents_per_unit"]) for e, r in zip(errors, rivals)]
        summary["methods"][a] = dict(
            rank=mean(r[a] for r in graphs), mae_cents=mean(cents), mae_norm=mean(errors),
            resolved_grid=sum(0 < int(r["resolved_at"] or 0) <= HORIZONS[a] for r in rivals)
            if a in HORIZONS else None,
            own_mae_cents=sum(float(r["chosen_mae_cents"]) * int(r["chosen_rivals"]) for r in runs)
            / sum(int(r["chosen_rivals"]) for r in runs),
            ms_per_decision=1000 * mean(float(r["inference_s"]) for r in runs) / TASKS,
            **{key: sum(int(r[key]) for r in runs) for key in ("forks", "rollout_steps", "resolved", "pairs")})
        for c in CONTROLS:
            if a == c:
                continue
            changed = []
            for (s, step), w in picks.items():
                if w[a] is w[c]:
                    continue
                changed.append((w[c], w[a]))
                differences.append(dict(seed=s, step=step, control=c, method=a,
                                        baseline=w[c]["candidate"], choice=w[a]["candidate"],
                                        **{k: float(w[c][k])-float(w[a][k]) for k in METRICS}))
            summary["comparisons_by_control"][a + "_vs_" + c] = dict(
                changed=compare(changed), runs=compare([(by_id[s, c], by_id[s, a]) for s in seeds]))
    write(out / "grid.csv", grid)
    write(out / "graphs.csv", graphs)
    realized_placements(out, seeds)
    if differences:
        write(out / "changes.csv", differences)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    analyze(parser.parse_args().results)
