"""Expand only late-reference proposal admission around frozen exact lookahead."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

from benchmark.core import EPS


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "docs/experiments"
PILOT = EXPERIMENTS / "32-lookahead-cost-guard/lookahead.py"
PROTOCOL = EXPERIMENTS / "33-lookahead-deadline-stress/stress.py"
DEVELOPMENT = PROTOCOL.parent / "results"
FRACTION = .10
FACTOR = .95
FRESH = tuple(enumerate(product((120, 200, 280), (2, 45)), 37001))
COUNTERS = (
    "late_reference_decisions", "late_references_after_budget", "cheaper_late_candidates",
    "late_candidates_within_eft_cap", "late_candidates_preserving_child_arrival",
    "late_candidates_submitted",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_late(env, candidates, reference, fraction, limit, prior, counters):
    counters["late_reference_decisions"] += 1
    if limit <= 0:
        counters["late_references_after_budget"] += 1
        return
    deadline_cap = reference["eft_s"] + fraction * (reference["eft_s"] - env.time)
    task = reference["task_id"]
    cheaper = [
        pair for pair in candidates
        if pair["task_id"] == task and pair["cost_cents"] < reference["cost_cents"]
    ]
    counters["cheaper_late_candidates"] += len(cheaper)
    admitted_by_eft = [pair for pair in cheaper if pair["eft_s"] <= deadline_cap + EPS]
    counters["late_candidates_within_eft_cap"] += len(admitted_by_eft)
    if not admitted_by_eft:
        return
    w = env.w
    children = [
        child for child in w.children[task]
        if all(parent == task or parent in env.scheduled for parent in w.parents[child])
    ]
    child_arrival = prior["earliest_child_arrival"]
    arrival = {child: child_arrival(w, env, child, reference) for child in children}
    eligible = [
        pair for pair in admitted_by_eft
        if all(child_arrival(w, env, child, pair) <= end + EPS for child, end in arrival.items())
    ]
    counters["late_candidates_preserving_child_arrival"] += len(eligible)
    offered = sorted(eligible, key=lambda pair: (pair["cost_cents"], pair["eft_s"], pair["vm_id"]))[:limit]
    counters["late_candidates_submitted"] += len(offered)
    yield from offered


def make_variant():
    # runpy creates a separate module namespace so the committed control is untouched.
    variant = runpy.run_path(str(PILOT))
    namespace = variant["run"].__globals__
    base_proposals = namespace["proposals"]
    base_accept = namespace["accepted_outcome"]
    prior = variant["PRIOR"]
    counts = Counter()

    def proposals(env, candidates, reference, fraction, limit):
        due = env.w.deadlines[reference["task_id"]]
        if reference["eft_s"] <= due + EPS:
            yield from base_proposals(env, candidates, reference, fraction, limit)
        else:
            yield from eligible_late(env, candidates, reference, fraction, limit, prior, counts)

    def accepted(alt, reference, initial):
        gates = base_accept(alt, reference, initial)
        gates["initial_tardiness_pass"] = alt["sla_tardiness_s"] <= initial["sla_tardiness_s"] + EPS
        return gates

    namespace["proposals"] = proposals
    namespace["accepted_outcome"] = accepted
    return variant["run"], counts


def development_inputs(output):
    with (DEVELOPMENT / "paired_metrics.csv").open(encoding="utf-8", newline="") as stream:
        chosen = [r for r in csv.DictReader(stream) if r["phase"] == "tight" and r["arm"] == "minimum_eft"]
    if {int(r["generator_seed"]) for r in chosen} != set(range(33001, 33013)) or len(chosen) != 12:
        raise RuntimeError("The matched development topology set is missing")
    target = output / "development" / "inputs"
    target.mkdir()
    for row in chosen:
        paths = []
        for field in ("instance", "deadline"):
            source = DEVELOPMENT / row[f"{field}_file"]
            expected = row["deadlines_sha256" if field == "deadline" else "instance_sha256"]
            if sha(source) != expected:
                raise RuntimeError(f"Development input hash mismatch: {source.name}")
            dest = target / source.name
            with dest.open("xb") as stream:
                stream.write(source.read_bytes())
            paths.append(dest)
        yield {"phase": "development", "seed": int(row["generator_seed"]),
               "instance": paths[0], "deadlines": paths[1], "tasks": int(row["tasks"]),
               "communication": int(row["communication"])}


def fresh_inputs(output, prior):
    for seed, (tasks, communication) in FRESH:
        instance, due = prior["develop"](output / "fresh" / "inputs", tasks, seed, communication, FACTOR)
        yield {"phase": "fresh", "seed": seed, "instance": instance, "deadlines": due,
               "tasks": tasks, "communication": communication}


def summarize(rows, traces, counters):
    gains = [r["cost_gain_pct"] for r in rows]
    return {
        "cases": len(rows),
        "median_cost_gain_pct": median(gains),
        "cost_gain_pct_range": [min(gains), max(gains)],
        "cost_wins_ties_losses": [sum(gain > 1e-9 for gain in gains),
                                   sum(abs(gain) <= 1e-9 for gain in gains),
                                   sum(gain < -1e-9 for gain in gains)],
        "quality_pass_cases": sum(row["quality_pass"] for row in rows),
        "accepts_original_gate": median(gains) > 0.1 and all(row["quality_pass"] for row in rows),
        "max_tardiness_delta_s": max(row["tardiness_delta_s"] for row in rows),
        "max_makespan_regression_pct": max(-row["makespan_gain_pct"] for row in rows),
        "max_energy_regression_pct": max(-row["energy_gain_pct"] for row in rows),
        "screening": {key: sum(row[key] for row in counters) for key in COUNTERS},
        "exact_proposals": len(traces), "exact_admitted": sum(row["admitted"] for row in traces),
        "exact_chosen": sum(row["chosen"] for row in traces),
        "hypothetical_paths": sum(row["hypothetical_paths"] for row in rows),
        "hypothetical_steps": sum(row["hypothetical_steps"] for row in rows),
        "hypothetical_wall_s": sum(row["hypothetical_wall_s"] for row in rows),
        "inference_wall_s": sum(row["inference_wall_s"] for row in rows),
        "median_run_choice_ms_p95": median(row["choice_ms_p95"] for row in rows),
    }


def main(output):
    started = perf_counter()
    stress = runpy.run_path(str(PROTOCOL))
    hashes = stress["validate_sources"]()
    frozen = runpy.run_path(str(PILOT))
    prior = frozen["PRIOR"]
    if (frozen["MAX_PROPOSALS"], frozen["ALTERNATIVES_PER_STEP"]) != (12, 2):
        raise RuntimeError("Unexpected frozen rollout limit")
    variant, counts = make_variant()
    output.mkdir()
    for phase in ("development", "fresh"):
        (output / phase / "schedules").mkdir(parents=True)
    records, traces, counters = [], [], []
    for case in (*development_inputs(output), *fresh_inputs(output, prior)):
        phase = case["phase"]
        target = output / phase
        baseline = frozen["without_forks"](prior["run"](case, "minimum_eft", target))
        control, control_traces = frozen["run"](case, "lookahead_0.10", baseline, target, FRACTION)
        counts.clear()
        treatment, plan = variant(case, "late_admission_0.10", baseline, target, FRACTION)
        trial = {"phase": phase, "generator_seed": case["seed"], **{key: counts[key] for key in COUNTERS}}
        counters.append(trial)
        for group in (plan, control_traces):
            for check in group:
                check["generator_seed"] = case["seed"]
            traces.extend(group)
        for row in (baseline, control, treatment):
            records.append({
                **prior["compare"](row, baseline), "tasks": case["tasks"],
                "communication": case["communication"], "deadline_factor": FACTOR,
                "schedule": f"{phase}/{row['schedule']}",
                "instance_file": case["instance"].relative_to(output).as_posix(),
                "deadline_file": case["deadlines"].relative_to(output).as_posix(),
            })
        if any(row["fork_proposals"] > 12 or row["hypothetical_paths"] > 24 for row in (control, treatment)):
            raise RuntimeError("Frozen search budget exceeded")
        if treatment["sla_tardiness_s"] > baseline["sla_tardiness_s"] + EPS:
            raise RuntimeError("New tardiness relative to minimum-EFT")
        print(json.dumps({**trial, "gain_pct": records[-1]["cost_gain_pct"],
                          "quality_pass": records[-1]["quality_pass"]}, allow_nan=False), flush=True)

    stress["write_csv"](output / "paired_metrics.csv", records)
    stress["write_csv"](output / "admission_counts.csv", counters)
    with (output / "rollout_decisions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, allow_nan=False) + "\n")
    summary = {
        "replayed_schedules": len(records), "training_episodes": 0, "deadline_factor": FACTOR,
        "fraction": FRACTION, "wall_s": perf_counter() - started, "frozen_lf_sha256": hashes,
        "course_evaluator_reference": stress["EVALUATOR_REVISION"],
    }
    for phase in ("development", "fresh"):
        arm_rows = [r for r in records if r["phase"] == phase and r["arm"] == "late_admission_0.10"]
        phase_logs = [r for r in traces if r["phase"] == phase and r["arm"] == "late_admission_0.10"]
        phase_stats = [r for r in counters if r["phase"] == phase]
        summary[phase] = summarize(arm_rows, phase_logs, phase_stats)
        control = [r for r in records if r["phase"] == phase and r["arm"] == "lookahead_0.10"]
        summary[phase]["frozen_median_cost_gain_pct"] = median(row["cost_gain_pct"] for row in control)
        summary[phase]["frozen_hypothetical_paths"] = sum(row["hypothetical_paths"] for row in control)
        summary[phase]["frozen_inference_wall_s"] = sum(row["inference_wall_s"] for row in control)
    prior["write_json"](output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
