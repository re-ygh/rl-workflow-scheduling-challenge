"""Resume the seed-42 Montage early search from its verified acceptance boundary."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
SURVEY = ROOT.parent / "25-montage-early-window"
INPUTS = SURVEY / "results"
BASELINE = INPUTS / "Montage_1000__seed42_early_window.csv"
TRIALS = INPUTS / "trials.csv"
REFERENCE = INPUTS / "summary.json"
EARLY = runpy.run_path(str(SURVEY / "search.py"))
INSTANCE, DEADLINES, PAPER, METRICS = (EARLY[key] for key in ("INSTANCE", "DEADLINES", "PAPER", "METRICS"))
decode, ordered_candidates = EARLY["decode"], EARLY["ordered_candidates"]
test_proposal, meets_quality = EARLY["test_proposal"], EARLY["meets_quality"]
release_is_realized, verify_chain, write_rows = (EARLY[key] for key in (
    "release_is_realized", "verify_chain", "write_rows",
))
BATCH_SIZE, END_S = EARLY["BATCH_SIZE"], EARLY["END_S"]
PREVIOUS_LIMIT = 256
EXTRA_LIMIT = 256


def csv_rows(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def recorded_keys(prior):
    return {
        tuple(row[name] for name in ("target", "blocker", "cheap_vm", "requested_blocker_vm"))
        for row in prior
    }


def continue_search(env, paper, seen, offset, accepted_offset):
    trials, winners = [], []
    ranked = ordered_candidates(env, seen)
    while len(trials) < EXTRA_LIMIT and env.result()["cost_cents"] >= paper["cost_cents"]:
        winner = None
        exhausted = False
        for _ in range(min(BATCH_SIZE, EXTRA_LIMIT - len(trials))):
            proposal = next(ranked, None)
            if proposal is None:
                exhausted = True
                break
            queue, candidate = proposal
            trial, evidence = test_proposal(env, candidate, paper)
            realized = release_is_realized(evidence)
            eligible = (realized and meets_quality(evidence, paper)
                        and evidence["cost_cents"] < evidence["before_cost_cents"] - EPS)
            log = {
                **evidence, "trial": offset + len(trials) + 1,
                "incumbent_step": accepted_offset + len(winners), "queue": queue,
                "release_realized": realized, "eligible": eligible, "accepted": False,
            }
            trials.append(log)
            if eligible:
                key = tuple(log[metric] for metric in ("cost_cents", "makespan_s", "energy_j", "trial"))
                if winner is None or key < winner[0]:
                    winner = key, candidate, trial, log
        if winner is not None:
            _, candidate, env, log = winner
            log["accepted"] = True
            winners.append((candidate, log))
            ranked = ordered_candidates(env, seen)
            print(f"Accepted trial {log['trial']}: {log['cost_cents']:.6f} cents", flush=True)
        elif exhausted:
            break
    return env, trials, winners


def main(output):
    previous = csv_rows(TRIALS)
    seen = recorded_keys(previous)
    selected = [row for row in previous if row["accepted"] == "True"]
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    before = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    if len(previous) != PREVIOUS_LIMIT or len(seen) != len(previous):
        raise ValueError("Expected the complete, deduplicated historical budget")
    if (len(selected) != reference["accepted"] or not selected
            or int(selected[-1]["trial"]) <= PREVIOUS_LIMIT - BATCH_SIZE
            or any(float(selected[-1][field]) != before[field] for field in METRICS)
            or before != reference["result"] or not meets_quality(before, paper)):
        raise ValueError("History does not end at the verified acceptance boundary")
    placements = {row["task_id"]: row["vm_id"] for row in csv_rows(BASELINE)}
    initial = decode(Workflow(INSTANCE, DEADLINES), list(placements), placements)
    if initial.result() != before or list(initial.placement.items()) != list(placements.items()):
        raise RuntimeError("The continuation baseline does not replay exactly")
    output.mkdir()
    started = perf_counter()
    final, trials, accepted = continue_search(initial, paper, seen, len(previous), len(selected))
    elapsed = perf_counter() - started
    proofs = verify_chain(initial, accepted, paper, final)
    schedule = output / "Montage_1000__seed42_early_continuation.csv"
    final.write_schedule(schedule)
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    if result != final.result() or not meets_quality(result, paper):
        raise RuntimeError("Final schedule does not pass official replay and quality gates")
    if len(recorded_keys(trials + previous)) != len(trials) + len(previous):
        raise RuntimeError("A proposal was repeated across the continuation boundary")
    if any(row["original_target_event_s"] >= END_S for row in trials):
        raise RuntimeError("A continuation offer was outside the early window")
    if trials:
        write_rows(output / "trials.csv", trials)
    if proofs:
        write_rows(output / "accepted_chain.csv", proofs)
    write_rows(output / "comparison.csv", [
        {"metric": name, "early_continuation": result[name], "experiment_25": before[name],
         "paper_mean": paper[name], "delta_vs_experiment_25": result[name] - before[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]} for name in METRICS
    ])
    sources = {"baseline": BASELINE, "prior_trials": TRIALS, "prior_summary": REFERENCE,
               "workflow": INSTANCE, "deadlines": DEADLINES, "paper": PAPER, "prior_search": SURVEY / "search.py"}
    summary = {
        "seed": 42, "training_episodes": 0, "historical_trials": len(previous), "max_additional_trials": EXTRA_LIMIT,
        "evaluated": len(trials), "realized": sum(row["release_realized"] for row in trials),
        "eligible": sum(row["eligible"] for row in trials), "accepted": len(proofs), "search_wall_s": elapsed,
        "official_replays_passed": len(proofs) + 2, "goal_reached": result["cost_cents"] < paper["cost_cents"],
        "changed_vm_assignments": sum(final.placement[task] != vm for task, vm in placements.items()),
        "result": result, "experiment_25": before, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in sources.items()},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
