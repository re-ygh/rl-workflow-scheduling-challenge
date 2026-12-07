"""Chain valid anticipatory VM releases from Montage experiment 17, trial 47."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmark.core import EPS, Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
EXPERIMENT_17 = ROOT.parent / "17-montage-anticipatory-release"
BASELINE = EXPERIMENT_17 / "exploratory/Montage_1000__seed42_trial47.csv"
REFERENCE = EXPERIMENT_17 / "exploratory/replay.json"
RELEASE = runpy.run_path(str(EXPERIMENT_17 / "release.py"))
INSTANCE, DEADLINES, PAPER = (RELEASE[key] for key in ("INSTANCE", "DEADLINES", "PAPER"))
METRICS = RELEASE["METRICS"]
decode, proposals = RELEASE["decode"], RELEASE["proposals"]
test_proposal, meets_quality = RELEASE["test_proposal"], RELEASE["meets_quality"]
write_rows = RELEASE["write_rows"]
LIMIT = 768
BATCH_SIZE = 8


def release_is_realized(row):
    # Trial 47 allows the blocker to be dispatched after the target.
    return (
        row["actual_target_vm"] == row["cheap_vm"]
        and row["actual_blocker_vm"] == row["requested_blocker_vm"]
        and row["new_cheap_vm_release_s"] <= row["original_target_event_s"] + EPS
        and row["new_target_event_s"] < row["original_blocker_finish_s"] - EPS
    )


def ordered_proposals(env, seen, first_queue):
    ranked = [p for p in proposals(env) if p.key not in seen]
    queues = (
        iter(sorted(ranked, key=lambda p: (p.pressure, -p.savings, p.key))),
        iter(sorted(ranked, key=lambda p: (-p.savings / (1 + p.pressure), p.key))),
    )
    queue = first_queue
    while True:
        candidate = next((p for p in queues[queue] if p.key not in seen), None)
        if candidate is None:
            return
        seen.add(candidate.key)
        yield ("pressure", "saving")[queue], candidate
        queue = 1 - queue


def search(env, paper):
    logs, accepted = [], []
    seen = set()
    batch_number = 0
    ranked = ordered_proposals(env, seen, 0)
    while len(logs) < LIMIT and env.result()["cost_cents"] >= paper["cost_cents"]:
        batch_number += 1
        winner = None
        exhausted = False
        for _ in range(min(BATCH_SIZE, LIMIT - len(logs))):
            proposal = next(ranked, None)
            if proposal is None:
                exhausted = True
                break
            queue, candidate = proposal
            trial, evidence = test_proposal(env, candidate, paper)
            # Experiment 17 reports its stricter ordering rule under these fields.
            del evidence["accepted"], evidence["release_realized"]
            realized = release_is_realized(evidence)
            eligible = (realized and meets_quality(evidence, paper)
                        and evidence["cost_cents"] < evidence["before_cost_cents"] - EPS)
            row = {
                "trial": len(logs) + 1, "batch": batch_number, "incumbent_step": len(accepted),
                "queue": queue, "selected": False, "eligible": eligible,
                "release_realized": realized, **evidence,
            }
            logs.append(row)
            key = tuple(row[name] for name in ("cost_cents", "makespan_s", "energy_j", "trial"))
            if eligible and (winner is None or key < winner[0]):
                winner = key, candidate, trial, row
            if len(logs) % 64 == 0:
                print(f"Simulated {len(logs)} proposals", flush=True)
        if winner is not None:
            _, candidate, env, row = winner
            row["selected"] = True
            accepted.append((candidate, row))
            ranked = ordered_proposals(env, seen, len(logs) % 2)
            print(f"Step {len(accepted)}, trial {row['trial']}: {row['cost_cents']:.4f} cents", flush=True)
        elif exhausted:
            break
    return env, logs, accepted


def verify_chain(initial, accepted, paper, final):
    env = initial
    proofs = []
    with TemporaryDirectory() as directory:
        schedule = Path(directory) / "step.csv"
        for step, (candidate, row) in enumerate(accepted, 1):
            env, evidence = test_proposal(env, candidate, paper)
            env.write_schedule(schedule)
            result = replay_schedule(INSTANCE, DEADLINES, schedule)
            assert result == env.result()
            assert release_is_realized(evidence) and meets_quality(result, paper)
            assert all(result[field] == row[field] for field in METRICS)
            assert evidence["before_cost_cents"] == row["before_cost_cents"]
            assert evidence["cost_cents"] < evidence["before_cost_cents"] - EPS
            proofs.append({
                "step": step, "trial": row["trial"], "target": row["target"],
                "blocker": row["blocker"], "cheap_vm": row["cheap_vm"],
                "blocker_destination": row["requested_blocker_vm"],
                "original_target_event_s": evidence["original_target_event_s"],
                "new_cheap_vm_release_s": evidence["new_cheap_vm_release_s"],
                "original_blocker_finish_s": evidence["original_blocker_finish_s"],
                "new_target_event_s": evidence["new_target_event_s"],
                "cost_before_cents": evidence["before_cost_cents"], **result,
            })
    assert env.decisions == final.decisions
    return proofs


def main(output):
    output.mkdir()
    workflow = Workflow(INSTANCE, DEADLINES)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))["replay_unit_means"]
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["result"]
    with BASELINE.open(encoding="utf-8", newline="") as file:
        placements = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    original = replay_schedule(INSTANCE, DEADLINES, BASELINE)
    initial = decode(workflow, list(placements), placements)
    assert initial.result() == original == reference
    assert initial.placement == placements and [row["task_id"] for row in initial.decisions] == list(placements)

    start = perf_counter()
    best, trials, accepted = search(initial, paper)
    search_wall = perf_counter() - start
    print("Search complete. Replaying the accepted chain and the final schedule.", flush=True)
    replay_start = perf_counter()
    chain = verify_chain(initial, accepted, paper, best)
    schedule = output / "Montage_1000__seed42_sequential_release.csv"
    best.write_schedule(schedule)
    result = replay_schedule(INSTANCE, DEADLINES, schedule)
    assert result == best.result() and meets_quality(result, paper)
    replay_wall = perf_counter() - replay_start
    if trials:
        write_rows(output / "trials.csv", trials)
    if chain:
        write_rows(output / "accepted_chain.csv", chain)
    write_rows(output / "comparison.csv", [
        {"metric": name, "sequential_release": result[name], "experiment_17_trial_47": original[name],
         "paper_mean": paper[name], "delta_vs_experiment_17": result[name] - original[name],
         "improvement_vs_paper_pct": 100 * (paper[name] - result[name]) / paper[name]}
        for name in METRICS
    ])
    summary = {
        "seed": 42, "training_episodes": 0, "max_trials": LIMIT, "batch_size": BATCH_SIZE,
        "full_proposals": len(trials), "realized_releases": sum(row["release_realized"] for row in trials),
        "eligible_proposals": sum(row["eligible"] for row in trials), "accepted_releases": len(chain),
        "simulator_steps_in_search": sum(row["assignments"] for row in trials),
        "changed_machine_assignments": sum(best.placement[task] != vm for task, vm in placements.items()),
        "search_wall_s": search_wall, "reconstruction_and_replay_wall_s": replay_wall,
        "all_accepted_steps_and_final_independent_replay_passed": True,
        "goal_reached": result["cost_cents"] < paper["cost_cents"],
        "result": result, "experiment_17_trial_47": original, "paper_mean": paper,
        "input_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in (
            ("experiment_17_trial_47", BASELINE), ("instance", INSTANCE), ("deadlines", DEADLINES),
            ("paper", PAPER), ("experiment_17_code", EXPERIMENT_17 / "release.py"),
        )},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
