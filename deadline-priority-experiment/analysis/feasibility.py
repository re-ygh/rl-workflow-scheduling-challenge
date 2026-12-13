"""Single-objective lower bounds against the paper's descriptive targets."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmark.batch_validate import evaluation_plan
from benchmark.core import Workflow
from rlsched.baselines import mineft

METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
PAPER = Path(__file__).resolve().parents[1] / "rlsched" / "baselines" / "paper_aggregates.csv"


def bounds(workflow):
    fastest = max(vm.mips for vm in workflow.vms)
    pending = {item: len(workflow.parents[item]) for item in workflow.task_ids}
    frontier = [task for task in workflow.task_ids if pending[task] == 0]
    finish = {}
    for task in frontier:
        finish[task] = (max((finish[parent] for parent in workflow.parents[task]), default=0.0)
                        + workflow.tasks[workflow.tindex[task]].mi / fastest)
        for child in workflow.children[task]:
            pending[child] -= 1
            if pending[child] == 0:
                frontier.append(child)
    volume = sum(task.mi for task in workflow.tasks)
    makespan = max(max(finish.values()), volume / sum(vm.mips for vm in workflow.vms))
    energy = (sum(vm.idle_w for vm in workflow.vms) * makespan
              + volume * min((vm.active_w-vm.idle_w)/vm.mips for vm in workflow.vms))
    cost = volume * min(vm.price_cent_per_s / vm.mips for vm in workflow.vms)
    return makespan, energy, cost, 0.0


def main():
    grouped = defaultdict(list)
    for path, group, seed, _ in evaluation_plan("data"):
        if group in ("S1", "S2", "S3") or seed == 42:
            workflow = Workflow(path, Path("deadlines") / f"{path.stem}.csv")
            grouped[group].append((bounds(workflow), mineft.run(workflow).result()))
    output = Path("local-runs/eacr/feasibility.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with PAPER.open(newline="") as source, output.open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("group", "metric", "paper", "strict_target", "lower_bound", "min_eft", "verdict"))
        for row in csv.DictReader(source):
            samples = grouped[row["group"]]
            for i, key in enumerate(METRICS):
                value = float(row[key])
                floor = mean(sample[0][i] for sample in samples)
                baseline = mean(sample[1][key] for sample in samples)
                threshold = 0.95 * value
                verdict = ("infeasible-by-bound" if floor >= threshold else
                           "feasible" if baseline < threshold else "unknown")
                writer.writerow((row["group"], key, value, threshold, floor, baseline, verdict))
    print(output)


if __name__ == "__main__":
    main()
