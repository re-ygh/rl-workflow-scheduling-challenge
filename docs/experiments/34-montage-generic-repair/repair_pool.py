"""Test bounded generic deadline repairs on a frozen Montage trial panel."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
ROUND_25 = ROOT.parent / "25-montage-early-window"
ROUND_27 = ROOT.parent / "27-montage-early-continuation"
ROUND_31 = ROOT.parent / "31-montage-deadline-repair"
WINNER = ROUND_31 / "swap-results/proposal-2.csv"
SOURCE = runpy.run_path(str(ROUND_27 / "continue_search.py"))
SWAP = runpy.run_path(str(ROUND_31 / "repair.py"))
EARLY, csv_rows, recorded_keys = (SOURCE[k] for k in ("EARLY", "csv_rows", "recorded_keys"))
INSTANCE, DEADLINES, PAPER, METRICS = (SOURCE[k] for k in ("INSTANCE", "DEADLINES", "PAPER", "METRICS"))
Proposal = EARLY["CHAIN"]["RELEASE"]["Proposal"]
test_proposal, release_is_realized = (EARLY[k] for k in ("test_proposal", "release_is_realized"))
strict_decode, swap_positions = SWAP["decode"], SWAP["swap_positions"]
PANEL = (491, 485, 471, 341, 329, 339)
OFFER_LIMIT = 96
REPAIR_POOL_SIZE = 8
MISS_LIMIT_S = 2
WIDTH = 2
DEPTH = 2
ANCHORS = 3
MATERIAL_SAVING = .25


def within_caps(metrics, paper):
    return metrics["makespan_s"] < .95 * paper["makespan_s"] and metrics["energy_j"] < .95 * paper["energy_j"]


def ready_env(schedule):
    placement = {r["task_id"]: r["vm_id"] for r in csv_rows(schedule)}
    env, _ = strict_decode(Workflow(INSTANCE, DEADLINES), list(placement), placement)
    if env is None or list(env.placement.items()) != list(placement.items()):
        raise RuntimeError(f"Original decision order did not reconstruct {schedule}")
    if env.result() != replay_schedule(INSTANCE, DEADLINES, schedule):
        raise RuntimeError(f"Official replay differs for {schedule}")
    return env


def late_tasks(env):
    return sorted(((env.finish[t] - env.w.deadlines[t], t) for t in env.finish
                   if env.finish[t] > env.w.deadlines[t]), key=lambda item: (-item[0], item[1]))


def repair(env, paper, label):
    beam = [env]
    attempts = []
    visited = {tuple(env.placement)}
    for depth in range(1, DEPTH + 1):
        next_beam = []
        for parent in beam:
            [(miss, task), *_] = late_tasks(parent)
            order = list(parent.placement)
            machine = parent.placement[task]
            predecessors = [t for t in order[:order.index(task)] if parent.placement[t] == machine]
            for anchor in reversed(predecessors[-ANCHORS:]):
                priority = swap_positions(order, task, anchor)
                key = tuple(priority)
                if key in visited:
                    continue
                visited.add(key)
                candidate, steps = strict_decode(env.w, priority, env.placement)
                metrics = candidate.result() if candidate is not None else dict.fromkeys(METRICS)
                if candidate is not None and candidate.placement != env.placement:
                    raise RuntimeError("Fixed-placement repair moved a task to another VM")
                accepted = candidate is not None and within_caps(metrics, paper) and metrics["sla_tardiness_s"] == 0
                attempts.append({
                    "input": label, "depth": depth, "task": task, "machine": machine, "anchor": anchor,
                    "before_task_late_s": miss, "simulator_steps": steps, "accepted": accepted, **metrics,
                })
                if accepted:
                    return candidate, attempts
                if candidate is not None and 0 < metrics["sla_tardiness_s"] < parent.result()["sla_tardiness_s"]:
                    next_beam.append(candidate)
        next_beam.sort(key=lambda c: (c.result()["sla_tardiness_s"], c.result()["energy_j"], tuple(c.placement)))
        beam = next_beam[:WIDTH]
        if not beam:
            break
    return None, attempts


def reconstruct_panel(rows, paper):
    ranking = sorted(
        (row for row in rows if int(row["trial"]) != 387 and row["release_realized"] == "True"
         and 0 < float(row["sla_tardiness_s"]) <= MISS_LIMIT_S
         and within_caps({key: float(row[key]) for key in METRICS}, paper)),
        key=lambda row: (float(row["cost_cents"]), float(row["sla_tardiness_s"]), int(row["trial"])),
    )
    if tuple(int(row["trial"]) for row in ranking[:len(PANEL)]) != PANEL:
        raise RuntimeError("Preregistered transfer panel no longer matches pinned trial evidence")
    env = ready_env(SOURCE["BASELINE"])
    found = {}
    for _, batch_group in groupby(rows, key=lambda row: row["incumbent_step"]):
        winner = None
        for row in batch_group:
            trial_number = int(row["trial"])
            selected = row["accepted"] == "True"
            if trial_number not in PANEL and not selected:
                continue
            candidate = Proposal(
                row["target"], row["blocker"], row["cheap_vm"], row["requested_blocker_vm"],
                float(row["estimated_savings_cents"]), float(row["estimated_pressure_s"]),
            )
            recovered, evidence = test_proposal(env, candidate, paper)
            if not all(evidence[name] == float(row[name]) for name in METRICS):
                raise RuntimeError(f"Round 27 trial {trial_number} changed on reconstruction")
            if trial_number in PANEL:
                found[trial_number] = recovered
            if selected:
                winner = recovered
        if winner is not None:
            env = winner
    return found


def save_replayed(env, path):
    env.write_schedule(path)
    measured = replay_schedule(INSTANCE, DEADLINES, path)
    if measured != env.result():
        raise RuntimeError(f"Independent replay differs for {path}")
    return measured


def new_offers(env, seen):
    choices = [p for p in EARLY["proposals"](env) if p.key not in seen]
    queues = (
        iter(sorted(choices, key=lambda p: (p.pressure, -p.savings, p.key))),
        iter(sorted(choices, key=lambda p: (-p.savings / (1 + p.pressure), p.key))),
    )
    for index in range(OFFER_LIMIT):
        offer = next((p for p in queues[index % 2] if p.key not in seen), None)
        if offer is None:
            break
        seen.add(offer.key)
        yield offer


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def main(output):
    output.mkdir()
    baseline = ready_env(WINNER)
    target = baseline.result()["cost_cents"]
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    if not within_caps(baseline.result(), paper) or baseline.result()["sla_tardiness_s"] != 0:
        raise RuntimeError("Verified active incumbent no longer qualifies")
    previous = csv_rows(ROUND_27 / "results/trials.csv")
    found = reconstruct_panel(previous, paper)
    observations = []
    attempts = []
    began = perf_counter()
    for trial in PANEL:
        source = found[trial]
        evidence = save_replayed(source, output / f"transfer-input-{trial}.csv")
        repaired, trace = repair(source, paper, f"transfer-{trial}")
        attempts.extend(trace)
        result = save_replayed(repaired, output / f"transfer-repaired-{trial}.csv") if repaired is not None else None
        observations.append({"trial": trial, "before": evidence, "after": result, "repair_attempts": len(trace)})
    seen = recorded_keys(previous + csv_rows(ROUND_25 / "results/trials.csv"))
    offer_logs, tardy, direct = [], [], []
    for trial, candidate in enumerate(new_offers(baseline, seen), 1):
        trial_env, metrics = test_proposal(baseline, candidate, paper)
        realized = release_is_realized(metrics)
        qualified = realized and within_caps(metrics, paper) and metrics["cost_cents"] < target
        if qualified and metrics["sla_tardiness_s"] == 0:
            direct.append((trial, trial_env))
        elif qualified and metrics["sla_tardiness_s"] <= MISS_LIMIT_S:
            tardy.append((metrics["cost_cents"], metrics["sla_tardiness_s"], trial, trial_env))
        offer_logs.append({"trial": trial, **metrics, "release_realized": realized, "under_incumbent_and_within_caps": qualified})
    repaired_results = []
    for _, _, trial, source in sorted(tardy)[:REPAIR_POOL_SIZE]:
        before = save_replayed(source, output / f"cost-input-{trial}.csv")
        adjusted, trace = repair(source, paper, f"cost-{trial}")
        attempts.extend(trace)
        metrics = save_replayed(adjusted, output / f"cost-repaired-{trial}.csv") if adjusted is not None else None
        repaired_results.append({"trial": trial, "before": before, "after": metrics, "repair_attempts": len(trace)})
        if adjusted is not None:
            direct.append((trial, adjusted))
    accepted = []
    for trial, candidate in direct:
        accepted.append((trial, save_replayed(candidate, output / f"qualified-{trial}.csv")))
    highest = min(accepted, key=lambda entry: (entry[1]["cost_cents"], entry[0]), default=None)
    summary = {
        "seed": 42, "training_episodes": 0, "source_baseline": baseline.result(),
        "transfer_panel": observations, "repaired_transfer_count": sum(v["after"] is not None for v in observations),
        "new_proposals": len(offer_logs), "qualified_tardy_pool_before_truncation": len(tardy),
        "new_cost_repair_inputs": repaired_results, "accepted_new_candidates": accepted,
        "maximum_repair_attempts_per_input": ANCHORS + WIDTH * ANCHORS,
        "best_new_candidate": highest, "material_improvement_cents": MATERIAL_SAVING,
        "material_improvement": highest is not None and target - highest[1]["cost_cents"] >= MATERIAL_SAVING,
        "wall_s_after_input_reconstruction": perf_counter() - began,
    }
    EARLY["write_rows"](output / "offers.csv", offer_logs)
    if attempts:
        EARLY["write_rows"](output / "repair-trials.csv", attempts)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
