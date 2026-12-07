"""Re-evaluate identical matching proposals with a cost-aware fallback."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "15-montage-joint-placement"
METHOD = runpy.run_path(str(PRIOR / "optimize.py"))
DispatchEnv = METHOD["decode"].__globals__["DispatchEnv"]
INSTANCE, DEADLINES, STEM, METRICS = (
    METHOD[name] for name in ("INSTANCE", "DEADLINES", "STEM", "METRICS")
)


def choose_fallback(env, task, free, placement, incumbent):
    pairs = [env.pair_projection(task, vm) for vm in free]
    fast = min(pairs, key=lambda pair: (pair["eft_s"], pair["vm_id"]))
    options = [fast]
    for pair in pairs:
        vm = pair["vm_id"]
        useful_until = min(
            (incumbent.start[child] - env.w.transfer_s(task, child, vm, placement[child])
             for child in env.w.children[task]), default=float("inf"))
        limit = min(env.w.deadlines[task], useful_until)
        if limit >= fast["eft_s"] and pair["eft_s"] <= fast["eft_s"] + 0.5 * (limit - fast["eft_s"]):
            options.append(pair)
    chosen = min(options, key=lambda pair: (pair["cost_cents"], pair["eft_s"], pair["vm_id"]))
    return chosen, fast


def decode(workflow, priority, placement, incumbent):
    env = DispatchEnv(workflow)
    remaining = list(priority)
    alternatives = 0
    fallback_count = 0
    immediate_savings = 0.0
    while remaining:
        free = {vm for vm in workflow.vm_ids if env.available[vm] <= env.time + EPS}
        fallback = None
        selected = None
        for task in remaining:
            if not all(parent in env.completed for parent in workflow.parents[task]):
                continue
            if fallback is None:
                fallback = task
            if placement[task] in free:
                selected = (task, placement[task])
                break
        if selected is None:
            chosen, fast = choose_fallback(env, fallback, free, placement, incumbent)
            selected = fallback, chosen["vm_id"]
            fallback_count += 1
            alternatives += chosen["vm_id"] != fast["vm_id"]
            immediate_savings += fast["cost_cents"] - chosen["cost_cents"]
        env.step(*selected)
        remaining.remove(selected[0])
    return env, fallback_count, alternatives, immediate_savings


def capture(workflow, paper):
    source = METHOD["PRIOR"] / f"{STEM}_paired_swaps.csv"
    with source.open(encoding="utf-8", newline="") as file:
        assignment = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    original = METHOD["decode"](workflow, list(assignment), assignment)
    search = METHOD["search"]
    proposals = []
    propose = METHOD["proposal"]

    def collect(incumbent, inputs, setting):
        priority, machines = propose(incumbent, inputs, setting)
        proposals.append((incumbent, priority, machines))
        return priority, machines

    search.__globals__["proposal"] = collect
    try:
        _, _, rows = search(original, paper)
    finally:
        search.__globals__["proposal"] = propose
    with (PRIOR / "results/trials.csv").open(encoding="utf-8", newline="") as file:
        recorded = list(csv.DictReader(file))
    for trial, archived in zip(rows, recorded, strict=True):
        assert all(trial[key] == float(archived[key]) for key in METRICS)
    return proposals, rows


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    reference = PRIOR / "results" / f"{STEM}_joint.csv"
    baseline = replay_schedule(INSTANCE, DEADLINES, reference)
    paper = json.loads((PRIOR / "results/summary.json").read_text(encoding="utf-8"))["paper_mean"]
    control_start = perf_counter()
    proposals, original_rows = capture(workflow, paper)
    control_wall = perf_counter() - control_start
    start = perf_counter()
    trials = []
    best = None
    best_cost = baseline["cost_cents"]
    best_index = None
    for index, ((incumbent, priority, placement), original) in enumerate(
        zip(proposals, original_rows, strict=True), 1
    ):
        trial, fallback_count, different, savings = decode(workflow, priority, placement, incumbent)
        result = trial.result()
        passes = METHOD["passes"](result, baseline["cost_cents"], paper)
        trials.append({
            "solve": index, "fallback_count": fallback_count,
            "lower_cost_fallback_choices": different, "direct_fallback_savings_cents": savings,
            **{metric: result[metric] for metric in METRICS},
            **{f"original_{metric}": original[metric] for metric in METRICS},
            "meets_quality_and_improves_baseline_cost": passes,
        })
        if passes and result["cost_cents"] < best_cost:
            best, best_cost, best_index = trial, result["cost_cents"], index
    candidate_wall = perf_counter() - start
    final = output / f"{STEM}_fallback.csv"
    if best is not None:
        best.write_schedule(final)
    else:
        with final.open("xb") as file:
            file.write(reference.read_bytes())
    verified = replay_schedule(INSTANCE, DEADLINES, final)
    assert verified == (best.result() if best is not None else baseline)
    METHOD["write_rows"](output / "trials.csv", trials)
    METHOD["write_rows"](output / "comparison.csv", [
        {"metric": name, "best_valid": verified[name], "experiment_15": baseline[name],
         "paper_mean": paper[name], "delta_vs_experiment_15": verified[name] - baseline[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - verified[name]) / paper[name]}
        for name in METRICS
    ])
    below = [row for row in trials if row["cost_cents"] < paper["cost_cents"]]
    summary = {
        "seed": 42, "training_episodes": 0, "trials": len(trials),
        "trial_steps": len(trials) * len(workflow.task_ids),
        "control_recapture_steps": sum(row["simulator_steps"] for row in original_rows),
        "control_recapture_wall_s": control_wall, "candidate_wall_s": candidate_wall,
        "paired_unchanged_control_metrics": True, "best_trial": best_index,
        "different_fallback_decisions": sum(row["lower_cost_fallback_choices"] for row in trials),
        "trials_with_a_different_fallback": sum(row["lower_cost_fallback_choices"] > 0 for row in trials),
        "below_paper_cost": len(below), "below_paper_cost_candidates": below,
        "improve_baseline_and_keep_quality": sum(row["meets_quality_and_improves_baseline_cost"] for row in trials),
        "result": verified, "experiment_15": baseline, "paper_mean": paper,
        "target_reached": METHOD["passes"](verified, paper["cost_cents"], paper),
        "independent_replay_passed": True,
        "source_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_15", reference), ("instance", INSTANCE), ("deadlines", DEADLINES),
        )},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
