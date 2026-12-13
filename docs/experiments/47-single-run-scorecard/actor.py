"""Cost-aware linear actor: the experiment 42 idle-aware scorer plus two cost features.

Every feasible (task, VM) pair is scored and the greedy maximum is executed.
All features are causal: the DAG, VM profiles, deadlines and the current
simulator state. No recorded future or teacher schedule is read.
"""
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "deadline-priority-experiment"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from benchmark.core import EventDrivenEnv  # noqa: E402

_BASE = runpy.run_path(str(ROOT / "docs/experiments/42-montage-causal-prior/idle_search.py"))
IdleAware = _BASE["IdleAware"]
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
N_WEIGHTS = 11


class CostAware(IdleAware):
    """Adds (9) size/price matching across the ready set and (10) a cheaper-VM wait signal."""

    def __init__(self, workflow):
        super().__init__(workflow)
        self.rate = {vm.id: vm.price_cent_per_s / vm.mips for vm in workflow.vms}
        self.mips = {vm.id: vm.mips for vm in workflow.vms}
        rates = np.array(list(self.rate.values()))
        self.rate_mean, self.rate_sd = rates.mean(), rates.std() or 1.0
        work = np.array(list(self.work.values()))
        self.work_mean, self.work_sd = work.mean(), work.std() or 1.0

    def scores(self, state, weights, step, env=None):
        values = super().scores(state, weights[:9], step)
        if len(weights) < N_WEIGHTS:
            return values
        now = state["time_s"]
        ready = state["ready_tasks"]
        ready_work = np.mean([self.work[t] for t in ready])
        out = []
        for value, c in zip(values, state["candidates"], strict=True):
            task, vm = c["task_id"], c["vm_id"]
            z_work = (self.work[task] - ready_work) / self.work_sd
            z_rate = (self.rate[vm] - self.rate_mean) / self.rate_sd
            # Large tasks on cheap-per-MI machines, small tasks on expensive ones.
            match = -z_work * z_rate
            wait = 0.0
            if env is not None:
                # Best cheaper machine, free now or later: saving per unit of delay.
                for other, rate in self.rate.items():
                    if rate >= self.rate[vm]:
                        continue
                    finish = max(now, env.available[other]) + self.work[task] / self.mips[other]
                    delay = max(0.0, finish - c["eft_s"]) / self.duration_scale
                    saving = self.work[task] * (self.rate[vm] - rate) * self.mean_inv_rate
                    wait = max(wait, saving / (1.0 + delay))
            out.append(value + weights[9] * match - weights[10] * wait)
        return out

    @property
    def mean_inv_rate(self):
        return 1.0 / (self.rate_mean * self.work_mean)


def rollout(features, weights):
    env = EventDrivenEnv(features.w)
    state = env.observe()
    pairs = 0
    while not env.done:
        scores = features.scores(state, weights, len(env.scheduled), env)
        if len(scores) != len(state["ready_tasks"]) * len(state["free_vms"]):
            raise ValueError("every feasible pair must be scored")
        pairs += len(scores)
        pick = state["candidates"][int(np.argmax(scores))]
        state = env.step(pick["task_id"], pick["vm_id"])
    return env, pairs


def reference(workflow, baseline):
    """Instance-relative scale: minimum-EFT outcomes and 1% of the summed due dates."""
    scale = np.array([baseline[k] for k in METRICS], dtype=float)
    scale[3] = 0.01 * sum(workflow.deadlines.values())
    return scale


def objective(result, scale, weights):
    return float(np.dot(weights, [result[k] / s for k, s in zip(METRICS, scale)]))
