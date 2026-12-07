"""Train a causal proposal screen and test it on fixed archived trajectories."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from itertools import groupby
from math import isclose
from pathlib import Path
from random import Random
import runpy
from statistics import quantiles
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmark.core import EPS, EventDrivenEnv, Workflow
from rlsched.baselines.mineft import choose


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "docs/experiments"
TRAIN = EXPERIMENTS / "33-lookahead-deadline-stress/results"
TEST = EXPERIMENTS / "36-lookahead-official-replay/official-results"
FROZEN = EXPERIMENTS / "32-lookahead-cost-guard/lookahead.py"
PINNING = EXPERIMENTS / "33-lookahead-deadline-stress/stress.py"
INPUTS = ROOT / "deadline-priority-experiment"
FEATURES = ("direct_cost_saving", "finish_delay", "start_delay", "own_slack", "ready_fraction", "child_count_scaled")
CUTOFF, REGULARIZATION, BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES = .25, 1.0, 39033, 2000


class DispatchEnv(EventDrivenEnv):
    def observe(self):
        return None


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def hash_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(env, state, reference, alt):
    span = max(reference["eft_s"] - env.time, EPS)
    task = reference["task_id"]
    child_count = len(env.w.children[task])
    return dict(zip(FEATURES, (
        (reference["cost_cents"] - alt["cost_cents"]) / max(reference["cost_cents"], EPS),
        (alt["eft_s"] - reference["eft_s"]) / span,
        (alt["est_s"] - reference["est_s"]) / span,
        (env.w.deadlines[task] - reference["eft_s"]) / span,
        len(state["ready_tasks"]) / (len(env.w.task_ids) - len(env.scheduled)),
        child_count / (1 + child_count),
    ), strict=True))


def reconstruct(record, proposal_log, directory, split, frozen):
    instance = record["instance"]
    source = directory / record["schedule"]
    data = directory / record["instance_file"] if split == "train" else INPUTS / "data" / f"{instance}.json"
    due = directory / record["deadline_file"] if split == "train" else INPUTS / "deadlines" / f"{instance}.csv"
    if (hash_of(data), hash_of(due)) != (record["instance_sha256"], record["deadlines_sha256"]):
        raise RuntimeError(f"Instance/deadline pin mismatch: {instance}")
    env = DispatchEnv(Workflow(data, due))
    wanted = defaultdict(list)
    for check in proposal_log:
        wanted[check["decision"]].append(check)
    rows = []
    observed_decisions = 0
    for ordinal, dispatch in enumerate(read_rows(source), 1):
        if ordinal in wanted:
            state = EventDrivenEnv.observe(env)
            candidates = state["candidates"]
            reference = candidates[choose(candidates)]
            remaining = frozen["MAX_PROPOSALS"] - len(rows)
            alternatives = list(frozen["proposals"](
                env, candidates, reference, .10, min(remaining, frozen["ALTERNATIVES_PER_STEP"])
            ))
            observed_decisions += 1
            checks = wanted[ordinal]
            for alt, check in zip(alternatives, checks, strict=True):
                if (reference["task_id"], reference["vm_id"], alt["vm_id"]) != (
                    check["task_id"], check["reference_vm"], check["candidate_vm"],
                ) or not isclose(env.time, check["event_s"], rel_tol=1e-12, abs_tol=EPS):
                    raise RuntimeError(f"Archived proposal differs: {instance} decision {ordinal}")
                if check["admitted"] != all(check["gate"].values()):
                    raise RuntimeError(f"Archived teacher gate inconsistent: {instance} decision {ordinal}")
                rows.append({
                    "split": split, "instance": instance, "group": record.get("group", "generated"),
                    "decision": ordinal, "task": reference["task_id"], "reference_vm": reference["vm_id"],
                    "alternative_vm": alt["vm_id"], "label": int(check["admitted"]),
                    "teacher_chosen": int(check["chosen"]), "steps_per_continuation": len(env.w.task_ids) - ordinal + 1,
                    **features(env, state, reference, alt),
                })
        env.step(dispatch["task_id"], dispatch["vm_id"])
        actual = env.decisions[-1]
        if ordinal != int(dispatch["decision_order"]) or not all(
            isclose(float(dispatch[key]), actual[key], rel_tol=1e-12, abs_tol=1e-8)
            for key in ("event_s", "start_s", "finish_s")
        ):
            raise RuntimeError(f"Schedule replay mismatch: {instance} decision {ordinal}")
    if observed_decisions != len(wanted) or len(rows) != int(record["fork_proposals"]):
        raise RuntimeError(f"Missing archived proposals: {instance}")
    if len(rows) + len(wanted) != int(record["hypothetical_paths"]) or (
        sum(row["steps_per_continuation"] for row in rows) + sum(len(env.w.tasks) - k + 1 for k in wanted)
        != int(record["hypothetical_steps"])
    ):
        raise RuntimeError(f"Archived fork accounting mismatch: {instance}")
    if not all(isclose(float(record[key]), measured, rel_tol=1e-12, abs_tol=1e-8)
               for key, measured in env.result().items()):
        raise RuntimeError(f"Archived replay metrics mismatch: {instance}")
    return rows, {
        "instance_sha256": hash_of(data), "deadline_sha256": hash_of(due),
        "schedule_sha256": hash_of(source), "proposals": len(rows), "decisions_with_proposals": len(wanted),
    }


def load_split(directory, log_name, split, frozen):
    logs = defaultdict(list)
    path = directory / log_name
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if split == "test" or row["phase"] == "loose":
                logs[row["instance"]].append(row)
    samples, inputs = [], {}
    metrics = directory / "paired_metrics.csv"
    for record in read_rows(metrics):
        if record["arm"] == "lookahead_0.10" and (split == "test" or record["phase"] == "loose"):
            name = record["instance"]
            rows, source = reconstruct(record, logs.pop(name, []), directory, split, frozen)
            samples.extend(rows)
            inputs[name] = source
    if logs:
        raise RuntimeError(f"Unmatched proposal sets: {sorted(logs)}")
    return samples, inputs, {"proposal_log_sha256": hash_of(path), "paired_metrics_sha256": hash_of(metrics)}


def fit(rows):
    x = np.array([[row[f] for f in FEATURES] for row in rows])
    y = np.array([row["label"] for row in rows])
    if len(set(y)) != 2:
        raise RuntimeError("The classifier needs both teacher labels")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    x = np.column_stack((np.ones(len(x)), (x - mean) / scale))

    def loss(w):
        logits = x @ w
        penalty = REGULARIZATION * np.dot(w[1:], w[1:]) / 2
        gradient = (expit(logits) - y) @ x
        gradient[1:] += REGULARIZATION * w[1:]
        return np.sum(np.logaddexp(0.0, logits) - y * logits) + penalty, gradient

    result = minimize(loss, np.zeros(len(FEATURES) + 1), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return mean, scale, result.x


def classify(rows, model):
    mean, scale, w = model
    for row in rows:
        scores = (np.array([row[f] for f in FEATURES]) - mean) / scale
        row["teacher_pass_probability"] = float(expit(w[0] + scores @ w[1:]))
        row["retain"] = int(row["teacher_pass_probability"] >= CUTOFF)


def fraction(num, den):
    return num / den if den else None


def average_precision(rows):
    total_pos = sum(row["label"] for row in rows)
    hit = seen = 0
    area = 0.0
    ordered = sorted(rows, key=lambda row: row["teacher_pass_probability"], reverse=True)
    for _, tied in groupby(ordered, key=lambda row: row["teacher_pass_probability"]):
        cohort = list(tied)
        positive = sum(row["label"] for row in cohort)
        seen += len(cohort)
        hit += positive
        area += hit / seen * positive / total_pos
    return area


def counts(rows):
    return CounterKey(
        sum(r["label"] and r["retain"] for r in rows),
        sum(not r["label"] and r["retain"] for r in rows),
        sum(r["label"] and not r["retain"] for r in rows),
        sum(not r["label"] and not r["retain"] for r in rows),
    )


def CounterKey(tp, fp, fn, tn):
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn}


def fork_load(rows):
    steps_by_decision = {(r["instance"], r["decision"]): r["steps_per_continuation"] for r in rows}
    return {
        "alternative_paths": len(rows), "reference_paths": len(steps_by_decision),
        "total_paths": len(rows) + len(steps_by_decision),
        "steps": sum(r["steps_per_continuation"] for r in rows) + sum(steps_by_decision.values()),
    }


def uncertainty(rows, instances):
    by_instance = {name: counts([row for row in rows if row["instance"] == name]) for name in instances}
    rng = Random(BOOTSTRAP_SEED)
    values = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        cohort = rng.choices(list(by_instance.values()), k=len(instances))
        tp, fp, fn = (sum(row[key] for row in cohort) for key in ("true_positive", "false_positive", "false_negative"))
        for key, den in (("precision", tp + fp), ("recall", tp + fn)):
            if den:
                values[key].append(tp / den)
    output = {}
    for key, samples in values.items():
        cuts = quantiles(samples, n=40, method="inclusive")
        output[key] = {"interval": [cuts[0], cuts[-1]], "nonempty_samples": len(samples)}
    return output


def main(output):
    started = perf_counter()
    pin = runpy.run_path(str(PINNING))
    hashes = pin["validate_sources"]()
    frozen = runpy.run_path(str(FROZEN))
    train, train_inputs, train_evidence = load_split(TRAIN, "rollout_decisions.jsonl", "train", frozen)
    test, test_inputs, test_evidence = load_split(TEST, "fork_outcomes.jsonl", "test", frozen)
    if len(train_inputs) != 12 or len(test_inputs) != 33 or not {
        row["instance_sha256"] for row in train_inputs.values()
    }.isdisjoint({row["instance_sha256"] for row in test_inputs.values()}):
        raise RuntimeError("Training and test must cover disjoint topology sets")
    model = fit(train)
    classify(test, model)
    selected = [r for r in test if r["retain"]]
    tp, fp, fn, _ = counts(test).values()
    output.mkdir(exist_ok=True)
    for name, rows in (("training_features.csv", train), ("test_predictions.csv", test)):
        path = output / name
        if path.exists():
            expected = [{key: str(value) for key, value in row.items()} for row in rows]
            if read_rows(path) != expected:
                raise RuntimeError(f"Existing output differs from deterministic reproduction: {name}")
        else:
            pin["write_csv"](path, rows)
    summary = {
        "train_topologies": len(train_inputs), "test_topologies": len(test_inputs),
        "test_topologies_with_proposals": sum(v["proposals"] > 0 for v in test_inputs.values()),
        "train_labels": {"positive": sum(r["label"] for r in train), "all": len(train)},
        "test_labels": {"positive": sum(r["label"] for r in test), "all": len(test)},
        "threshold": CUTOFF, "l2": REGULARIZATION, "prediction_counts": counts(test),
        "precision": fraction(tp, tp + fp), "recall": fraction(tp, tp + fn),
        "average_precision": average_precision(test),
        "no_filter_precision_and_ap": fraction(tp + fn, len(test)), "no_filter_recall": 1.0,
        "teacher_decisions_lost": sum(row["teacher_chosen"] and not row["retain"] for row in test),
        "no_filter_shadow_load": fork_load(test), "screened_shadow_load": fork_load(selected),
        "cluster_bootstrap_95_pct_interval": uncertainty(test, test_inputs),
        "model": {"features": FEATURES, "training_mean": model[0].tolist(),
                  "training_scale": model[1].tolist(), "intercept_first_weights": model[2].tolist()},
        "source_lf_sha256": hashes, "training_evidence": train_evidence, "test_evidence": test_evidence,
        "training_inputs": train_inputs, "test_inputs": test_inputs, "wall_s": perf_counter() - started,
    }
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in summary.items() if not key.endswith("_inputs")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
