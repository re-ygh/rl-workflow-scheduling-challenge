"""Reproduce the original search and compare its nominal and executed costs."""
import csv
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "15-montage-joint-placement"
METHOD = runpy.run_path(str(PRIOR / "optimize.py"))


def main(output):
    output.mkdir()
    workflow = METHOD["Workflow"](METHOD["INSTANCE"], METHOD["DEADLINES"])
    reference = METHOD["PRIOR"] / f"{METHOD['STEM']}_paired_swaps.csv"
    with reference.open(encoding="utf-8", newline="") as file:
        original = {row["task_id"]: row["vm_id"] for row in csv.DictReader(file)}
    env = METHOD["decode"](workflow, list(original), original)
    paper = json.loads((PRIOR / "results/summary.json").read_text(encoding="utf-8"))["paper_mean"]
    costs = []
    propose = METHOD["proposal"]

    def collect(current, inputs, setting):
        order, placement = propose(current, inputs, setting)
        costs.append(sum(
            workflow.tasks[workflow.tindex[task]].mi
            * workflow.vms[workflow.vindex[vm]].price_cent_per_s / workflow.vms[workflow.vindex[vm]].mips
            for task, vm in placement.items()
        ))
        return order, placement

    search = METHOD["search"]
    search.__globals__["proposal"] = collect
    _, _, reproduced = search(env, paper)
    with (PRIOR / "results/trials.csv").open(encoding="utf-8", newline="") as file:
        stored = list(csv.DictReader(file))
    assert len(costs) == len(reproduced) == len(stored)
    rows = []
    for candidate, recorded, nominal in zip(reproduced, stored, costs, strict=True):
        assert candidate["accepted"] == (recorded["accepted"] == "True")
        for field in METHOD["METRICS"]:
            value = candidate[field]
            assert value == (float(recorded[field]) if recorded[field] else None)
        executed = candidate["cost_cents"]
        rows.append({
            "solve": candidate["solve"], "nominal_cost_cents": nominal,
            "executed_cost_cents": executed,
            "execution_minus_nominal_cents": executed - nominal if executed is not None else None,
            "matched_machines": candidate["prescribed_machine_match"],
            "accepted": candidate["accepted"],
        })
    METHOD["write_rows"](output / "matching_costs.csv", rows)
    best_nominal = min(rows, key=lambda row: row["nominal_cost_cents"])
    executed_rows = [row for row in rows if row["executed_cost_cents"] is not None]
    best_executed = min(executed_rows, key=lambda row: row["executed_cost_cents"])
    data = {
        "all_recorded_trial_metrics_reproduced": True,
        "nominal_below_target": sum(row["nominal_cost_cents"] < paper["cost_cents"] for row in rows),
        "executed_below_target": sum(row["executed_cost_cents"] < paper["cost_cents"] for row in executed_rows),
        "best_nominal": best_nominal, "best_executed": best_executed,
        "max_execution_cost_increase_cents": max(row["execution_minus_nominal_cents"] for row in executed_rows),
    }
    (output / "summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main(ROOT / "diagnosis")
