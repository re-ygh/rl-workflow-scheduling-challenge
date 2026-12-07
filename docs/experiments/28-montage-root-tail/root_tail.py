"""Measure root-priority alternatives followed by exhaustive four-task tail routing."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
from itertools import product
import json
from math import isclose
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent
JOINT = runpy.run_path(str(EXPERIMENTS / "23-montage-joint-allocation/joint.py"))
FALLBACK = runpy.run_path(str(EXPERIMENTS / "16-montage-idle-slot-placement/fallback.py"))
DispatchEnv, copy_env = JOINT["DispatchEnv"], JOINT["copy_env"]
read_rows, write_rows, write_json = JOINT["read_rows"], JOINT["write_rows"], JOINT["write_json"]
INSTANCE, DEADLINES, PAPER, METRICS = (JOINT[key] for key in ("INSTANCE", "DEADLINES", "PAPER", "METRICS"))
EARLY = EXPERIMENTS / "25-montage-early-window/results/Montage_1000__seed42_early_window.csv"
RERUN = EXPERIMENTS / "23-montage-joint-allocation/supervisor-rerun/Montage_1000__seed42_lowest_cost.csv"
ROOT_SETS = (
    ("ID00109",),
    ("ID00109", "ID00029"),
    ("ID00109", "ID00029", "ID00150"),
)
INSERTIONS = (700, 745, 775, 800)
FALLBACKS = ("eft", "incumbent_slack", "quarter_second")
BRIDGE = "ID00829"
BRIDGE_DECISION = 830


@dataclass(frozen=True)
class Route:
    machines: tuple
    finish_offsets: tuple
    dynamic_j: float
    cost_cents: float


def archive(workflow, schedule):
    env = DispatchEnv(workflow)
    for row in read_rows(schedule):
        env.step(row["task_id"], row["vm_id"])
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    if env.result() != result:
        raise RuntimeError(f"Control replay mismatch for {schedule.name}")
    return env


def select_fallback(env, task, free, incumbent, mode):
    if mode == "incumbent_slack":
        chosen, _ = FALLBACK["choose_fallback"](env, task, free, incumbent.placement, incumbent)
        return chosen["vm_id"]
    options = [env.pair_projection(task, v) for v in free]
    earliest = min(options, key=lambda pair: (pair["eft_s"], pair["vm_id"]))
    if mode == "eft":
        return earliest["vm_id"]
    limit = min(earliest["eft_s"] + .25, env.w.deadlines[task])
    acceptable = [pair for pair in options if pair["eft_s"] <= limit]
    chosen = min(acceptable, key=lambda pair: (pair["cost_cents"], pair["eft_s"], pair["vm_id"]), default=earliest)
    return chosen["vm_id"]


def retime(incumbent, roots, position, mode):
    workflow = incumbent.w
    ready_order = [row["task_id"] for row in incumbent.decisions if row["task_id"] not in roots]
    ready_order[position:position] = roots
    preferred_vm = incumbent.placement
    env = DispatchEnv(workflow)
    counts = Counter()
    while ready_order:
        free = {vm for vm in workflow.vm_ids if env.available[vm] <= env.time + EPS}
        first_ready = None
        pair = None
        for task in ready_order:
            if not all(parent in env.completed for parent in workflow.parents[task]):
                continue
            if first_ready is None:
                first_ready = task
            if preferred_vm[task] in free:
                pair = task, preferred_vm[task]
                break
        if pair is None:
            current_mode = mode if position <= len(env.decisions) < BRIDGE_DECISION else "eft"
            counts[current_mode] += 1
            pair = first_ready, select_fallback(env, first_ready, free, incumbent, current_mode)
        env.step(*pair)
        ready_order.remove(pair[0])
    return env, counts


def routes(workflow, tail):
    machines = {vm.id: vm for vm in workflow.vms}
    work = {task: workflow.tasks[workflow.tindex[task]].mi for task in tail}
    for path in product(workflow.vm_ids, repeat=len(tail)):
        offsets = []
        cost = dynamic = finish = 0.0
        for i, (task, vm) in enumerate(zip(tail, path, strict=True)):
            spec = machines[vm]
            duration = work[task] / spec.mips
            if i:
                finish += workflow.transfer_s(tail[i - 1], task, path[i - 1], vm)
            finish += duration
            offsets.append(finish)
            cost += spec.price_cent_per_s * duration
            dynamic += (spec.active_w - spec.idle_w) * duration
        yield Route(path, tuple(offsets), dynamic, cost)


def freeze_prefix(env, tail):
    if tuple(row["task_id"] for row in env.decisions[-len(tail):]) != tail:
        raise RuntimeError("The route model requires the same terminal serial chain")
    prefix = DispatchEnv(env.w)
    for row in env.decisions[:-len(tail)]:
        prefix.step(row["task_id"], row["vm_id"])
    if prefix.scheduled != prefix.completed or not set(env.w.parents[tail[0]]) <= prefix.completed:
        raise RuntimeError("The terminal chain must be the only remaining work")
    return prefix


def evaluate_routes(prefix, tail, route_options):
    workflow = prefix.w
    if not all(workflow.parents[task] == [parent] for parent, task in zip(tail, tail[1:])):
        raise RuntimeError("The model requires each later task to depend only on its predecessor")
    arrivals = {
        vm: max(prefix.time, max(
            prefix.finish[parent] + workflow.transfer_s(parent, tail[0], prefix.placement[parent], vm)
            for parent in workflow.parents[tail[0]]
        ))
        for vm in workflow.vm_ids
    }
    prefix_lateness = sum(max(0.0, end - workflow.deadlines[t]) for t, end in prefix.finish.items())
    idle = sum(vm.idle_w for vm in workflow.vms)
    dynamic = sum(prefix.busy[vm.id] * (vm.active_w - vm.idle_w) for vm in workflow.vms)
    cost = sum(prefix.busy[vm.id] * vm.price_cent_per_s for vm in workflow.vms)
    dues = tuple(workflow.deadlines[t] for t in tail)
    for option in route_options:
        start = arrivals[option.machines[0]]
        finish = start + option.finish_offsets[-1]
        yield option, {
            "makespan_s": finish,
            "energy_j": idle * finish + dynamic + option.dynamic_j,
            "cost_cents": cost + option.cost_cents,
            "sla_tardiness_s": prefix_lateness + sum(max(0.0, start + t - due)
                                                     for t, due in zip(option.finish_offsets, dues, strict=True)),
        }


def passes(metrics, paper):
    return metrics["makespan_s"] < .95 * paper["makespan_s"] and metrics["energy_j"] < .95 * paper["energy_j"] and (
        metrics["sla_tardiness_s"] == 0
    )


def same_metrics(left, right):
    return all(isclose(left[key], right[key], rel_tol=1e-12, abs_tol=1e-8) for key in METRICS)


def frontier(rows):
    selected = []
    for row in sorted(rows, key=lambda row: (row["cost_cents"], row["makespan_s"], row["energy_j"])):
        if not any(prev["makespan_s"] <= row["makespan_s"] and prev["energy_j"] <= row["energy_j"]
                   for prev in selected):
            selected.append(row)
    return selected


def export_selected(output, name, candidate, prefixes, tail):
    plan = copy_env(prefixes[candidate["source"]])
    for task, vm in zip(tail, candidate["route"].split(), strict=True):
        plan.step(task, vm)
    artifact = f"{name}.csv"
    path = output / artifact
    plan.write_schedule(path)
    replayed = replay_schedule(INSTANCE, DEADLINES, path)
    if replayed != plan.result() or not same_metrics(candidate, replayed):
        raise RuntimeError(f"Route model replay mismatch for {name}")
    return {**candidate, **replayed, "schedule": artifact}


def main(output):
    output.mkdir()
    started = perf_counter()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    original = {"control_exp23_rerun": archive(workflow, RERUN), "control_exp25": archive(workflow, EARLY)}
    source = original["control_exp25"]
    tail = tuple(row["task_id"] for row in source.decisions[-4:])
    route_options = tuple(routes(workflow, tail))
    baseline = source.result()
    assert abs(baseline["cost_cents"] - 3439.615094) < 1e-5
    experiments = tuple(product(ROOT_SETS, INSERTIONS, FALLBACKS))
    schedule_count = len(original) + len(experiments)
    route_count = 0
    improved_count = 0
    target_count = 0
    valid = []
    prefixes = {}
    grid = []
    with (output / "all-routes.csv.gz").open("xb") as raw, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, mtime=0,
    ) as compressed, io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("source", "route", "quality_pass", *METRICS))
        writer.writeheader()
        for i in range(schedule_count):
            if i < len(original):
                key = tuple(original)[i]
                env = original[key]
                root_ids, position, method, fallback_counts = (), None, "control", {}
            else:
                root_ids, position, method = experiments[i - len(original)]
                key = f"root_{i - len(original) + 1:02d}"
                env, fallback_counts = retime(source, root_ids, position, method)
            prefix = freeze_prefix(env, tail)
            prefixes[key] = prefix
            original_route = tuple(env.placement[task] for task in tail)
            best = None
            quality_count = 0
            reproduced_source = False
            for option, metrics in evaluate_routes(prefix, tail, route_options):
                if option.machines == original_route:
                    reproduced_source = same_metrics(metrics, env.result())
                row = {"source": key, "route": " ".join(option.machines),
                       "quality_pass": passes(metrics, paper), **metrics}
                writer.writerow(row)
                route_count += 1
                if row["quality_pass"]:
                    quality_count += 1
                    improved_count += row["cost_cents"] < baseline["cost_cents"] - 1e-8
                    target_count += row["cost_cents"] < paper["cost_cents"]
                    valid.append(row)
                    if best is None or row["cost_cents"] < best["cost_cents"]:
                        best = row
            if not reproduced_source:
                raise RuntimeError(f"Route model did not reproduce source {key}")
            current = env.result()
            grid_row = {
                "source": key, "roots": " ".join(root_ids), "insertion": position, "fallback": method,
                "fallback_count": sum(fallback_counts.values()),
                "selective_fallback_count": sum(v for m, v in fallback_counts.items() if m != "eft"),
                "bridge_finish_s": env.finish[BRIDGE], "changed_allocations_vs_exp25": sum(
                    env.placement[t] != source.placement[t] for t in workflow.task_ids
                ),
                "quality_route_count": quality_count, "best_route": best["route"] if best else None,
                **{f"before_{k}": current[k] for k in METRICS},
                **{f"best_{k}": best[k] if best else None for k in METRICS},
            }
            grid.append(grid_row)
            print(json.dumps(grid_row, allow_nan=False), flush=True)
    by_name = {}
    for name in original:
        selected = min((row for row in valid if row["source"] == name), key=lambda row: row["cost_cents"])
        by_name[name] = export_selected(output, name, selected, prefixes, tail)
    treatment_rows = [row for row in valid if row["source"].startswith("root_")]
    if treatment_rows:
        selected = min(treatment_rows, key=lambda row: row["cost_cents"])
        by_name["best_root_cost"] = export_selected(output, "best_root_cost", selected, prefixes, tail)
        best = min(treatment_rows, key=lambda row: row["energy_j"])
        by_name["best_root_energy"] = export_selected(output, "best_root_energy", best, prefixes, tail)
        best = min(treatment_rows, key=lambda row: row["makespan_s"])
        by_name["best_root_time"] = export_selected(output, "best_root_time", best, prefixes, tail)
    front = frontier(valid)
    write_rows(output / "frontier.csv", front)
    write_rows(output / "grid.csv", grid)
    best = min(by_name.values(), key=lambda row: row["cost_cents"])
    comparison = best if best["cost_cents"] < baseline["cost_cents"] - 1e-8 else baseline
    write_rows(output / "comparison.csv", [
        {"metric": name, "best": comparison[name], "experiment_25": baseline[name],
         "experiment_23_rerun": original["control_exp23_rerun"].result()[name], "paper_mean": paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "wall_s": perf_counter() - started,
        "prefixes": len(grid), "routes": route_count, "quality_passes": len(valid),
        "below_exp25_cost_with_quality": improved_count, "under_3439_with_quality": target_count,
        "nondominated_routes": len(front), "result": comparison, "replayed_exports": by_name,
        "experiment_25": baseline, "experiment_23_rerun": original["control_exp23_rerun"].result(),
        "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_25", EARLY), ("experiment_23_rerun", RERUN), ("instance", INSTANCE),
            ("deadlines", DEADLINES), ("paper", PAPER),
        )},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
