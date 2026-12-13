"""Replay and report experiment 46. Printed DAQ-TORL values enter here only."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import platform
from statistics import mean, stdev

import numpy as np
import scipy
import torch

from analysis.stats import csv_rows, gain, paired, write_csv
from benchmark import EventDrivenEnv, Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from rlsched.baselines import mineft
from scheduler import METRICS
from .features import FORECASTS, pair_ids
from .training import VARIANTS, digest

ENGINE = Path(__file__).resolve().parents[1]
EXPERIMENTS = ENGINE.parent / "docs" / "experiments"
EXP = EXPERIMENTS / "46-honest-rl"
GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")


def prior_schedule(group, seed, filename):
    if group == "Montage":
        return EXPERIMENTS / "44-montage-frozen-policy-search" / "verified-runs" / f"seed-{seed}" / "schedule.csv"
    return EXPERIMENTS / "45-montage-frozen-transfer" / "results" / group / "schedules" / filename


def inspect(workflow, schedule, trace=None):
    """Independently verify logged argmax and partition physical tardiness."""
    env = EventDrivenEnv(workflow)
    state = env.observe()
    weights, pairs = [], 0
    before_ready = waiting = after_dispatch = 0.0
    timeline = {}
    with schedule.open(newline="") as file:
        scheduled = list(csv.DictReader(file))
    recorded = None
    if trace is not None:
        with gzip.open(trace, "rt", encoding="utf-8") as file:
            recorded = [json.loads(line) for line in file]
        if len(recorded) != len(scheduled):
            raise ValueError(f"Trace length mismatch: {trace}")
    for index, row in enumerate(scheduled):
        task, vm = row["task_id"], row["vm_id"]
        if recorded is not None:
            event = recorded[index]
            released = [pair_ids(item) for item in state["candidates"]]
            scored = [tuple(item[:2]) for item in event["scores"]]
            if (released != scored or len(scored) != event["n_feasible"] or
                    len(scored) != event["n_scored"] or event["action_mask_count"] or
                    event["decision_idx"] != index or event["event_time"] != env.time or
                    tuple(event["selected"]) != (task, vm) or
                    scored[max(range(len(scored)), key=lambda k: event["scores"][k][2])] != (task, vm)):
                raise ValueError(f"Invalid event {index} in {trace}")
            w = np.array(event["weights"])
            if not np.all(np.isfinite(w)) or np.any(w < 0) or not np.isclose(w.sum(), 1):
                raise ValueError(f"Invalid preference at event {index} in {trace}")
            weights.append(w)
            pairs += len(scored)
        due = workflow.deadlines[task]
        ready = max((env.finish[p] for p in workflow.parents[task]), default=0.0)
        dispatch = env.time
        end = float(row["finish_s"])
        start = float(row["start_s"])
        parent = max(workflow.parents[task], key=env.finish.__getitem__, default=None)
        timeline[task] = (parent, dispatch - ready, start - dispatch, end - start)
        late_ready, late_dispatch, late_finish = [max(0.0, moment - due) for moment in (ready, dispatch, end)]
        before_ready += late_ready
        waiting += late_dispatch - late_ready
        after_dispatch += late_finish - late_dispatch
        state = env.step(task, vm)
    result = env.result()
    assert np.isclose(before_ready + waiting + after_dispatch, result["sla_tardiness_s"])
    idle = sum(vm.idle_w for vm in workflow.vms) * result["makespan_s"]
    chain = np.zeros(3)
    latest = max(env.finish, key=env.finish.__getitem__)
    while latest is not None:
        latest, *segments = timeline[latest]
        chain += segments
    assert np.isclose(chain.sum(), result["makespan_s"])
    min_cost = sum(task.mi for task in workflow.tasks) * min(
        vm.price_cent_per_s / vm.mips for vm in workflow.vms)
    diagnostic = {"before_ready_s": before_ready, "ready_queue_s": waiting, "after_dispatch_s": after_dispatch,
                  "idle_energy_j": idle, "above_idle_energy_j": result["energy_j"] - idle,
                  "chain_ready_queue_s": float(chain[0]), "chain_reserved_wait_s": float(chain[1]),
                  "chain_execution_s": float(chain[2]), "cost_above_cheapest_assignment_cents": result["cost_cents"] - min_cost,
                  "decisions": len(scheduled), "pairs_audited": pairs}
    if weights:
        matrix = np.stack(weights)
        diagnostic.update({f"weight_sd_{i}": float(value) for i, value in enumerate(matrix.std(0))})
    return diagnostic


def probe_metrics(path):
    errors = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["episode"] != 0 or row["absolute_error"] is None:
                continue
            for name, error in zip(FORECASTS, row["absolute_error"]):
                if error is not None:
                    errors[name].append(error)
    return [{"target": name, "evaluated_pairs": len(values), "mae_seconds": mean(values)}
            for name, values in errors.items()]


def collect_one(entry, output):
    instance, group, seed, filename = entry
    rows, budgets, diagnostics, prediction = [], [], [], []
    deadlines = ENGINE / "deadlines" / (instance.stem + ".csv")
    workflow = Workflow(instance, deadlines)
    stem = Path(filename).stem
    shared = {"instance": instance.stem, "group": group, "seed": seed}
    for variant in VARIANTS:
        folder = output / variant
        schedule = folder / "schedules" / filename
        record = json.loads((folder / "records" / f"{stem}.json").read_bytes())
        assert record["schedule_sha256"] == digest(schedule)
        assert record["budget"].get("rl_episodes", 0) == (0 if variant == "untrained" else 20)
        actual = replay_schedule(instance, deadlines, schedule)
        for metric, observed in actual.items():
            assert record[metric] == observed
        rows.append({**shared, "variant": variant, **actual})
        counts = {**record["budget"], "train_fork_episodes": record["train_fork_episodes"],
                  "train_fork_steps": record["train_fork_steps"], "eval_probe_episodes": record["eval_probe_episodes"],
                  "eval_probe_steps": record["eval_probe_steps"]}
        budgets.append({**shared, "variant": variant, **counts,
                        **{k: record[k] for k in ("training_s", "evaluation_with_diagnostics_s",
                                                 "score_ms_mean", "score_ms_p95", "model_parameters")}})
        diagnostics.append({**shared, "variant": variant,
                            **inspect(workflow, schedule, folder / "traces" / f"{stem}.jsonl.gz")})
        prediction.extend({**shared, "variant": variant, **value} for value in
                          probe_metrics(folder / "probes" / f"{stem}.jsonl.gz"))
    for label, path in (("prior_archived", prior_schedule(group, seed, filename)),
                        ("minimum_eft", output / "minimum_eft" / "schedules" / filename)):
        if label == "minimum_eft":
            path.parent.mkdir(exist_ok=True, parents=True)
            mineft.run(workflow).write_schedule(path)
        rows.append({**shared, "variant": label, **replay_schedule(instance, deadlines, path)})
        diagnostics.append({**shared, "variant": label, **inspect(workflow, path)})
    return rows, budgets, diagnostics, prediction


def collect(output, workers):
    plan = evaluation_plan(ENGINE / "data")
    result = ([], [], [], [])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(collect_one, plan, [output] * len(plan)):
            for combined, items in zip(result, record):
                combined.extend(items)
    return result

def explain(metric, group, diagnostics, observed, reference):
    def average(variant, field):
        return mean(row[field] for row in diagnostics if row["group"] == group and row["variant"] == variant)

    if metric == "sla_tardiness_s":
        parts = [average("full", label) for label in ("before_ready_s", "ready_queue_s", "after_dispatch_s")]
        names = ("before tasks became ready", "while ready tasks waited for dispatch", "after dispatch")
        index = max(range(3), key=parts.__getitem__)
        fraction = 100 * parts[index] / observed
        return f"{fraction:.1f}% of measured tardiness accrued {names[index]}."
    if metric == "energy_j":
        idle = average("full", "idle_energy_j") - average("minimum_eft", "idle_energy_j")
        active = average("full", "above_idle_energy_j") - average("minimum_eft", "above_idle_energy_j")
        return f"Versus minimum-EFT, makespan-linked idle and above-idle energy changed by {idle:+.2f} J and {active:+.2f} J."
    if metric == "cost_cents":
        premium = average("full", "cost_above_cheapest_assignment_cents")
        return (f"The VM mix incurred {premium:,.2f} cents above the cheapest-machine allocation bound "
                f"and {observed-reference:+.2f} cents versus minimum-EFT.")
    labels = ("chain_ready_queue_s", "chain_reserved_wait_s", "chain_execution_s")
    queue, reserved, compute = [average("full", label) - average("minimum_eft", label) for label in labels]
    return (f"Versus minimum-EFT the last-finishing precedence chain changed by {queue:+.2f} s of ready-queue wait, "
            f"{reserved:+.2f} s of reserved wait and {compute:+.2f} s of execution.")


def report(output, workers):
    folder = EXP / "results"
    folder.mkdir(exist_ok=True, parents=True)
    rows, budgets, diagnostic, prediction = collect(output, workers)
    reference_path = ENGINE / "rlsched/baselines/paper_aggregates.csv"
    paper = {row["group"]: row for row in csv_rows(reference_path)}
    methods = sorted({row["variant"] for row in rows})
    full = [row for row in rows if row["variant"] == "full"]
    summary, losses, outcomes = [], [], []
    for group in GROUPS:
        for metric in METRICS:
            averages = {}
            for method in methods:
                sample = [row[metric] for row in rows if row["group"] == group and row["variant"] == method]
                averages[method] = mean(sample)
                outcomes.append({"group": group, "variant": method, "metric": metric,
                                 "n": len(sample), "mean": mean(sample), "sd": stdev(sample)})
            p = float(paper[group][metric])
            value = averages["full"]
            pct = gain(p, value)
            record = {"group": group, "metric": metric, "mean": value, "sd": next(
                row["sd"] for row in reversed(outcomes) if row["variant"] == "full"),
                "paper": p, "pct_vs_paper": pct, "tier_a_cell": value < p, "tier_b_cell": pct > 5.0,
                "minimum_eft": averages["minimum_eft"], "pct_vs_minimum_eft": gain(averages["minimum_eft"], value),
                "prior_archived": averages["prior_archived"], "pct_vs_prior_archived": gain(averages["prior_archived"], value)}
            summary.append(record)
            if not record["tier_b_cell"]:
                reason = "The observed gain falls short of five percent."
                if not record["tier_a_cell"]:
                    reason = explain(metric, group, diagnostic, value, averages["minimum_eft"])
                losses.append({**record, "gap_to_paper": value - p, "gap_to_five_percent": value - 0.95 * p,
                               "replay_diagnostic": reason})
    write_csv(folder / "24_cells.csv", summary)
    write_csv(folder / "failed_cells.csv", losses)
    write_csv(folder / "losing_cells.csv", [row for row in losses if not row["tier_a_cell"]])
    write_csv(folder / "ablation_groups.csv", outcomes)
    write_csv(folder / "per_run.csv", rows)
    write_csv(folder / "budget.csv", budgets)
    development = []
    for sweep in ("development", "development-frozen"):
        for record in json.loads((EXP / sweep / "selection.json").read_bytes()):
            development.append({"sweep": sweep, "instance": record["instance"], "seed": record["seed"],
                                "imitation_loss": record["weight"], **record["budget"],
                                "train_fork_steps": record["train_fork_steps"],
                                "eval_probe_steps": record["eval_probe_steps"],
                                "training_s": record["training_s"],
                                "selection_reference_episodes": int(record["weight"] == 0.1),
                                "selection_reference_steps": record["assignments"] if record["weight"] == 0.1 else 0})
    write_csv(folder / "development_budget.csv", development)
    write_csv(folder / "coverage_weights_diagnostics.csv", diagnostic)
    write_csv(folder / "forecast_errors.csv", prediction)
    rng = np.random.default_rng(46101)
    write_csv(folder / "paired_synthetic.csv", [record for method in methods if method != "full"
                                              for record in paired(rows, method, rng)])
    instances = []
    for instance in sorted({row["instance"] for row in full}):
        matched = [row for row in full if row["instance"] == instance]
        instances.append({"instance": instance, "group": matched[0]["group"], "seeds": len(matched),
                          **{k: mean(row[k] for row in matched) for k in METRICS}})
    write_csv(folder / "per_instance.csv", instances)
    montage = ENGINE / "data/Montage_1000.json"
    archived_best = EXPERIMENTS / "34-montage-generic-repair/verified-results/qualified-89.csv"
    if archived_best.exists():
        result = replay_schedule(montage, ENGINE / "deadlines/Montage_1000.csv", archived_best)
        (folder / "prior_offline_montage_seed42.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (folder / "runtime.json").write_text(json.dumps({"platform": platform.platform(),
        "cpu": platform.processor(), "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "development_selection_extra_reference_episodes": 6, "development_selection_extra_reference_steps": 912,
        "workers": 6}, indent=2), encoding="utf-8")
    print(f"Tier A cells {sum(r['tier_a_cell'] for r in summary)}/24")
    print(f"Tier B cells {sum(r['tier_b_cell'] for r in summary)}/24")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=EXP / "official", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report(args.out, args.workers)
