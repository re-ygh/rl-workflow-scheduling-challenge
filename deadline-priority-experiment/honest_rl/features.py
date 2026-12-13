"""Causal features and bounded branch labels for feasible task/VM actions."""
from collections import deque

import numpy as np

from rlsched.baselines.mineft import choose
from rlsched.fastfork import fast_fork
from scheduler import Features as BenchmarkFeatures


FORECASTS = ("child_release_s", "projected_tail_makespan_s", "child_tardiness_s")


def pair_ids(pair):
    return pair["task_id"], pair["vm_id"]


class Features(BenchmarkFeatures):
    def __init__(self, workflow):
        super().__init__(workflow)
        self.effective_due = self.due.copy()
        remaining = [len(children) for children in self.children]
        leaves = deque(i for i, count in enumerate(remaining) if not count)
        while leaves:
            child = leaves.popleft()
            for parent, transfers in self.parents[child]:
                # Zero transfer is possible on the same VM. This is an optimistic
                # urgency signal, not a feasibility constraint.
                self.effective_due[parent] = min(self.effective_due[parent],
                                                self.effective_due[child] - self.min_duration[child])
                remaining[parent] -= 1
                if not remaining[parent]:
                    leaves.append(parent)
        self.reset()

    def observation(self, state, feedback):
        pairs, tasks, machines, finishes, _, base, summary = self.encode(state, "no_forecast")
        lag = (finishes - self.effective_due[tasks]) / self.time_scale
        finish_gain = (finishes - finishes.min()) / self.time_scale
        cost = np.array([p["cost_cents"] for p in pairs])
        readiness = np.unique(tasks)
        pressure = np.mean(self.effective_due[readiness] < state["time_s"] + self.min_duration[readiness])
        child_count = np.bincount(self.edge_source, minlength=self.n)[tasks]
        inputs = np.column_stack((base[:, :7], np.arcsinh(lag), np.log1p(finish_gain),
                                   np.log1p(child_count), np.log1p(cost / self.scales[2])))
        return (pairs, tasks, machines, finishes, inputs.astype(np.float32),
                np.r_[summary, pressure, feedback].astype(np.float32))

    def future_targets(self, env, state, option, horizon, budget):
        pair = state["candidates"][option]
        task = pair["task_id"]
        branch = fast_fork(env)
        budget["fork_episodes"] += 1
        future = branch.step(*pair_ids(pair))
        budget["fork_steps"] += 1
        for _ in range(horizon):
            if branch.done:
                break
            picked = future["candidates"][choose(future["candidates"])]
            future = branch.step(*pair_ids(picked))
            budget["fork_steps"] += 1
        children = self.w.children[task]
        releasable = [child for child in children if all(parent in branch.finish
                                                        for parent in self.w.parents[child])]
        assigned = [child for child in children if child in branch.finish]
        releases = [max(branch.finish[p] for p in self.w.parents[c]) - env.time for c in releasable]
        child_late = [max(0.0, branch.finish[c] - self.w.deadlines[c]) for c in assigned]
        tail = max(branch.finish.values()) - env.time
        values = np.array([max(releases, default=0.0), tail, sum(child_late)])
        observed = np.array([len(releasable) == len(children), True, len(assigned) == len(children)])
        return values, observed
