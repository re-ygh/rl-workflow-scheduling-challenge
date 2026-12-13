"""Audit the available choices at fallback events and replay a new schedule."""
import csv
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
METHOD = runpy.run_path(str(ROOT / "fallback.py"))


def main(output):
    output.mkdir()
    instance, deadlines = METHOD["INSTANCE"], METHOD["DEADLINES"]
    workflow = METHOD["Workflow"](instance, deadlines)
    summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    proposals, _ = METHOD["capture"](workflow, summary["paper_mean"])
    with (ROOT / "results/trials.csv").open(encoding="utf-8", newline="") as file:
        original_trials = list(csv.DictReader(file))
    decode = METHOD["decode"]
    choose = METHOD["choose_fallback"]
    rows = []

    def observe(env, task, free, placement, incumbent):
        chosen, fast = choose(env, task, free, placement, incumbent)
        pairs = [env.pair_projection(task, vm) for vm in free]
        cheaper = [pair for pair in pairs if pair["cost_cents"] < fast["cost_cents"] - 1e-8]
        safe_due = [pair for pair in cheaper if pair["eft_s"] <= env.w.deadlines[task]]
        rows.append({
            "solve": solve, "task": task, "num_free_machines": len(free),
            "cheaper_machine_count": len(cheaper), "cheaper_and_within_task_due": len(safe_due),
            "fastest_vm": fast["vm_id"], "selected_vm": chosen["vm_id"],
        })
        return chosen, fast

    decode.__globals__["choose_fallback"] = observe
    try:
        for solve, ((incumbent, priority, placement), recorded) in enumerate(
            zip(proposals, original_trials, strict=True), 1
        ):
            env, count, _, _ = decode(workflow, priority, placement, incumbent)
            assert count == int(recorded["fallback_count"])
            result = env.result()
            assert all(result[field] == float(recorded[field]) == float(recorded[f"original_{field}"])
                       for field in METHOD["METRICS"])
            if solve == 32:
                # This proposed matching produced the previously selected Experiment 15 result.
                regenerated = output / "regenerated_solve32.csv"
                env.write_schedule(regenerated)
                base = METHOD["PRIOR"] / "results" / f"{METHOD['STEM']}_joint.csv"
                assert regenerated.read_bytes() == base.read_bytes()
                assert METHOD["replay_schedule"](instance, deadlines, regenerated) == result
    finally:
        decode.__globals__["choose_fallback"] = choose
    METHOD["METHOD"]["write_rows"](output / "fallback_events.csv", rows)
    stats = {
        "decisions_audited": len(rows),
        "exactly_one_available_machine": sum(row["num_free_machines"] == 1 for row in rows),
        "with_cheaper_available_machine": sum(row["cheaper_machine_count"] > 0 for row in rows),
        "with_cheaper_vm_within_own_deadline": sum(row["cheaper_and_within_task_due"] > 0 for row in rows),
        "changed_decisions": sum(row["selected_vm"] != row["fastest_vm"] for row in rows),
        "solve32_generated_schedule_byte_identical_and_replay_passed": True,
    }
    (output / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(ROOT / "fallback-audit")
