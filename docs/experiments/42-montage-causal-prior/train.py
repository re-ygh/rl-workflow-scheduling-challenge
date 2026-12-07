"""Low-dimensional episodic policy search on the Montage simulator."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines import mineft


INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
INITIAL = np.array([-3.0, -3.0, -1.5, -4.5, -4.5, -2.0, -4.0, -4.0])
GENERATIONS = 24
POPULATION = 12


class Featurizer:
    def __init__(self, workflow):
        self.w = workflow
        rates = {vm.id: vm.price_cent_per_s / vm.mips for vm in workflow.vms}
        speeds = {vm.id: vm.mips for vm in workflow.vms}
        total_speed = sum(speeds.values())
        mean_rate = sum(rates[vm] * speeds[vm] for vm in rates) / total_speed
        count = len(workflow.tasks)
        mean_work = sum(task.mi for task in workflow.tasks) / count
        self.opportunity_cost = {
            vm: (rates[vm] / mean_rate - 1.0) / mean_work
            for vm in speeds
        }
        self.work = {task.id: task.mi for task in workflow.tasks}
        self.power = {vm.id: vm.active_w - vm.idle_w for vm in workflow.vms}
        self.duration_scale = mean_work * len(speeds) / total_speed
        self.energy_scale = self.duration_scale * sum(self.power.values()) / len(speeds)
        # Work remaining on the longest descendant path is topology, known
        # before dispatch. It does not expose a chosen path or a future outcome.
        remaining = {task.id: len(workflow.children[task.id]) for task in workflow.tasks}
        leaves = [task for task, count in remaining.items() if count == 0]
        self.path = {task.id: 0.0 for task in workflow.tasks}
        while leaves:
            child = leaves.pop()
            child_work = self.work[child] + self.path[child]
            for parent in workflow.parents[child]:
                self.path[parent] = max(self.path[parent], child_work)
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    leaves.append(parent)
        scale = max(self.path.values(), default=0.0) or 1.0
        self.path = {task: value / scale for task, value in self.path.items()}
        self.count = count

    def scores(self, state, weights, step):
        # Causal objectives normalized by the released workload and VM speeds.
        # Smooth progress-conditioned coefficients change the tradeoff online.
        time_coef = 1.0 / self.duration_scale
        progress = step / self.count
        now = state["time_s"]
        cost_coef = weights[0] + weights[1] * progress
        late_coef = weights[3] * time_coef
        scores = []
        for candidate in state["candidates"]:
            task, vm = candidate["task_id"], candidate["vm_id"]
            finish = candidate["eft_s"]
            lateness = max(0.0, finish - self.w.deadlines[task])
            slack = max(0.0, self.w.deadlines[task] - finish)
            projected_finish = (finish - now) * time_coef
            opportunity_cost = self.work[task] * self.opportunity_cost[vm]
            energy = candidate["execution_s"] * self.power[vm] / self.energy_scale
            # The cost-slack interaction rewards using cheaper machines when
            # there is time to absorb delay. It uses no realized future.
            slack_factor = slack / (slack + self.duration_scale)
            finish_risk = projected_finish * (1.0 + self.path[task])
            scores.append(
                -projected_finish - cost_coef * opportunity_cost
                - weights[2] * energy - late_coef * lateness
                - weights[4] * slack_factor + weights[5] * self.path[task]
                - weights[6] * finish_risk
                - weights[7] * opportunity_cost * slack_factor
            )
        return scores


def rollout(features, weights, audit=False):
    env = EventDrivenEnv(features.w)
    state = env.observe()
    pairs = 0
    while not env.done:
        scores = features.scores(state, weights, len(env.scheduled))
        count = len(state["candidates"])
        if audit and count != len(state["ready_tasks"]) * len(state["free_vms"]):
            raise ValueError("the candidate set is not the complete Cartesian product")
        if audit and len(scores) != count:
            raise ValueError("the policy did not score every feasible pair")
        pairs += len(scores)
        candidate = state["candidates"][max(range(count), key=scores.__getitem__)]
        state = env.step(candidate["task_id"], candidate["vm_id"])
    return env, pairs


def reference_scale(workflow, baseline=None):
    if baseline is None:
        baseline = mineft.run(workflow).result()
    scale = np.array([baseline[k] for k in METRICS])
    scale[3] = max(scale[3], float(np.median(list(workflow.deadlines.values()))))
    return np.maximum(scale, np.finfo(float).eps)


def score(result, scale):
    return float(np.mean([result[k] / value for k, value in zip(METRICS, scale)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41041)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    workflow = Workflow(INSTANCE, DEADLINES)
    features = Featurizer(workflow)
    baseline = mineft.run(workflow).result()
    scale = reference_scale(workflow, baseline)
    rng = np.random.default_rng(args.seed)
    mean = INITIAL.copy()
    sigma = np.full(len(INITIAL), 1.8)
    best = None
    best_latent = None
    history = []
    pair_count = 0
    total_episodes = 0
    for generation in range(GENERATIONS):
        batch = np.clip(rng.normal(mean, sigma, size=(POPULATION, len(mean))), -12.0, 6.0)
        batch[0] = mean if best_latent is None else best_latent
        ranking = []
        for i, latent in enumerate(batch):
            result_env, pairs = rollout(features, np.exp(latent))
            result = result_env.result()
            quality = score(result, scale)
            pair_count += pairs
            total_episodes += 1
            ranking.append((quality, i))
            history.append({"generation": generation, "candidate": i, "pairs": pairs, **result,
                            **{f"parameter_{j}": v for j, v in enumerate(latent)}})
            if best is None or quality < score(best, scale):
                best, best_latent = result, latent.copy()
                print(f"generation={generation} candidate={i} best={best}", flush=True)
        elite = batch[[i for _, i in sorted(ranking)[:4]]]
        mean = 0.3 * mean + 0.7 * elite.mean(axis=0)
        sigma = np.maximum(0.45, 0.4 * sigma + 0.6 * elite.std(axis=0))
    model = np.exp(best_latent)
    final, audited_pairs = rollout(features, model, audit=True)
    name = f"Montage_1000__seed{args.seed}"
    schedule = args.out / f"{name}.csv"
    final.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if final.result() != replayed or replayed != best:
        raise ValueError("final replay and training result differ")
    record = {
        "seed": args.seed, "training_episodes": total_episodes, "training_pairs": pair_count,
        "evaluated_pairs": audited_pairs, "weights": model.tolist(), "baseline": baseline,
        "replay": replayed, "selection_objective": score(replayed, scale),
        "training_wall_s": perf_counter() - started,
    }
    (args.out / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with (args.out / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
