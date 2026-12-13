"""Test earlier blocker releases against the exact, replayed Montage incumbent."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "23-montage-joint-allocation/results/Montage_1000__seed42_lowest_cost.csv"
CHAIN = runpy.run_path(str(ROOT.parent / "18-montage-sequential-release/chain.py"))
INSTANCE, DEADLINES, PAPER, METRICS = (CHAIN[key] for key in ("INSTANCE", "DEADLINES", "PAPER", "METRICS"))
decode, proposals = CHAIN["decode"], CHAIN["proposals"]
test_proposal, meets_quality = CHAIN["test_proposal"], CHAIN["meets_quality"]
release_is_realized, verify_chain, write_rows = (CHAIN[key] for key in (
    "release_is_realized", "verify_chain", "write_rows",
))
END_S = 200
BATCH_SIZE = 8
MAX_TRIALS = 256


def ordered_candidates(env, seen):
    target_events = {row["task_id"]: row["event_s"] for row in env.decisions}
    choices = [p for p in proposals(env) if p.key not in seen and target_events[p.target] < END_S]
    queues = (
        iter(sorted(choices, key=lambda p: (p.pressure, -p.savings, p.key))),
        iter(sorted(choices, key=lambda p: (-p.savings / (1 + p.pressure), p.key))),
    )
    lane = 0
    while True:
        candidate = next((p for p in queues[lane] if p.key not in seen), None)
        if candidate is None:
            return
        seen.add(candidate.key)
        yield ("pressure", "saving")[lane], candidate
        lane = 1 - lane


def search(env, paper, limit):
    rows, selected = [], []
    seen = set()
    ranked = ordered_candidates(env, seen)
    while len(rows) < limit and env.result()["cost_cents"] >= paper["cost_cents"]:
        winner = None
        for _ in range(min(BATCH_SIZE, limit - len(rows))):
            proposal = next(ranked, None)
            if proposal is None:
                break
            lane, candidate = proposal
            trial, evidence = test_proposal(env, candidate, paper)
            realized = release_is_realized(evidence)
            eligible = (realized and meets_quality(evidence, paper)
                        and evidence["cost_cents"] < evidence["before_cost_cents"] - EPS)
            log = {
                **evidence, "trial": len(rows) + 1, "incumbent_step": len(selected), "queue": lane,
                "release_realized": realized, "eligible": eligible, "accepted": False,
            }
            rows.append(log)
            if eligible:
                key = tuple(log[metric] for metric in ("cost_cents", "makespan_s", "energy_j", "trial"))
                if winner is None or key < winner[0]:
                    winner = key, candidate, trial, log
        if winner is not None:
            _, candidate, env, log = winner
            log["accepted"] = True
            selected.append((candidate, log))
            ranked = ordered_candidates(env, seen)
            print(f"Accepted trial {log['trial']}: {log['cost_cents']:.6f} cents", flush=True)
        elif proposal is None:
            break
    return env, rows, selected


def main(output, limit, baseline):
    output.mkdir()
    with baseline.open(encoding="utf-8", newline="") as file:
        placements = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    original = replay_schedule(INSTANCE, DEADLINES, baseline)
    initial = decode(Workflow(INSTANCE, DEADLINES), list(placements), placements)
    if initial.result() != original or list(initial.placement.items()) != list(placements.items()):
        raise RuntimeError("Baseline dispatch does not match official replay")
    if not meets_quality(original, paper):
        raise ValueError("Baseline must satisfy time, energy and tardiness gates")
    start = perf_counter()
    best, rows, selected = search(initial, paper, limit)
    elapsed = perf_counter() - start
    verified = verify_chain(initial, selected, paper, best)
    schedule = output / "Montage_1000__seed42_early_window.csv"
    best.write_schedule(schedule)
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    if result != best.result() or not meets_quality(result, paper):
        raise RuntimeError("Final schedule does not match independent replay and quality gates")
    if (verified or rows) and any(row["original_target_event_s"] >= END_S for row in rows):
        raise RuntimeError("Out-of-window proposal reached the simulator")
    if rows:
        write_rows(output / "trials.csv", rows)
    if verified:
        write_rows(output / "accepted_chain.csv", verified)
    write_rows(output / "comparison.csv", [
        {"metric": name, "early_window": result[name], "baseline": original[name], "paper_mean": paper[name],
         "delta_vs_baseline": result[name] - original[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]} for name in METRICS
    ])
    sources = {"baseline": baseline, "workflow": INSTANCE, "deadlines": DEADLINES, "paper": PAPER}
    summary = {
        "seed": 42, "training_episodes": 0, "max_trials": limit, "batch_size": BATCH_SIZE, "target_before_s": END_S,
        "evaluated": len(rows), "realized": sum(row["release_realized"] for row in rows),
        "eligible": sum(row["eligible"] for row in rows), "accepted": len(verified),
        "search_wall_s": elapsed, "goal_reached": result["cost_cents"] < paper["cost_cents"],
        "official_replays_passed": len(verified) + 2, "result": result, "baseline": original, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in sources.items()},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=MAX_TRIALS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_TRIALS:
        parser.error(f"--limit must be between 1 and {MAX_TRIALS}")
    main(args.out, args.limit, args.baseline)
