"""Convert benchmark observations into full-set features and objective scales."""
from dataclasses import dataclass

import numpy as np

from .graph import static_graph

PROJECTIONS = ("est_s", "eft_s", "execution_s", "active_energy_j", "cost_cents", "immediate_tardiness_s")
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")


@dataclass(frozen=True)
class Observation:
    pairs: np.ndarray
    tasks: np.ndarray
    vms: np.ndarray
    summary: np.ndarray


class Features:
    def __init__(self, workflow, reference, contrast=False):
        self.w = workflow
        self.contrast = contrast
        self.n = len(workflow.tasks)
        m = reference["makespan_s"]
        deadlines = np.array([workflow.deadlines[t] for t in workflow.task_ids])
        tardiness_scale = max(float(deadlines.max()) / np.sqrt(self.n), 1e-9)
        self.scales = np.maximum([m, reference["energy_j"], reference["cost_cents"], tardiness_scale], 1e-9)
        self.reference = np.array([reference[k] for k in METRICS])
        self.static, self.edges, self.critical = static_graph(workflow, m)
        self.due = deadlines
        vms = workflow.vms
        raw = np.array([[v.mips, v.active_w, v.idle_w, v.price_cent_per_s,
                         v.active_w / v.mips, v.price_cent_per_s / v.mips] for v in vms])
        self.vm = np.column_stack((raw / np.maximum(raw.max(axis=0), 1e-9),
                                   [v.layer == "fog" for v in vms],
                                   [v.layer == "cloud" for v in vms])).astype(np.float32)
        self.idle_power = sum(vm.idle_w for vm in vms)
        self.extra_power = {vm.id: vm.active_w - vm.idle_w for vm in vms}
        self.child_links = {
            (p, c): np.array([[workflow.transfer_s(p, c, src, dst) for dst in workflow.vm_ids]
                              for src in workflow.vm_ids])
            for p, c in workflow.edge_kb
        }

    def terminal_reward(self, result, alpha):
        outcome = np.array([result[k] for k in METRICS])
        denominators = self.scales.copy()
        denominators[3] = max(denominators[3], 0.1 * denominators[0])
        relative = np.arcsinh((self.reference - outcome) / denominators)
        return float(alpha * relative.min() + (1 - alpha) * relative.mean())

    def child_release(self, env, task, vm_index, finish):
        ready_times, data_times = [], []
        for child in self.w.children[task]:
            others = [parent for parent in self.w.parents[child] if parent != task]
            if any(parent not in env.scheduled for parent in others):
                continue
            ready_times.append(max(finish, max((env.finish[p] for p in others), default=0)))
            arrivals = finish + self.child_links[task, child][vm_index]
            for parent in others:
                src = self.w.vindex[env.placement[parent]]
                arrivals = np.maximum(arrivals, env.finish[parent] + self.child_links[parent, child][src])
            data_times.append(float(arrivals.min()))
        return ready_times, data_times

    def observe(self, env, state, partial, reference_progress):
        candidates = state["candidates"]
        now = state["time_s"]
        ms, energy_scale, cost_scale, late_scale = self.scales
        free = state["free_vms"]
        ready = state["ready_tasks"]
        free_count = len(free)
        tasks = np.array([self.w.tindex[c["task_id"]] for c in candidates])
        vms = np.array([self.w.vindex[c["vm_id"]] for c in candidates])
        projections = np.array([[c[k] for k in PROJECTIONS] for c in candidates])
        finish = projections[:, 1]
        finish_grid = finish.reshape(len(ready), free_count)
        slack = (self.due[tasks] - now - self.critical[tasks]) / ms
        scheduled = len(env.scheduled) / self.n
        completed = len(env.completed) / self.n
        utilization = np.array([env.busy[v] / max(now, env.available[v], 1e-9) for v in self.w.vm_ids])
        next_event = min((available - now for available in env.available.values() if available > now), default=0)
        slack_quantiles = np.quantile(slack[::free_count], [0.1, 0.5, 0.9])
        system = np.array([scheduled, completed, len(ready) / self.n, free_count / len(self.w.vms),
                           now / ms, *np.asarray(partial) / self.scales, *slack_quantiles,
                           utilization.mean(), next_event / ms])
        child_features = []
        for candidate, vm_idx, end in zip(candidates, vms, finish):
            releases, arrivals = self.child_release(env, candidate["task_id"], vm_idx, end)
            relative = [(value - now) / ms for value in arrivals]
            child_features.append((sum(relative), min(relative, default=0), max(relative, default=0),
                                   np.log1p(sum(value <= end for value in releases))))
        order = np.argsort(finish, kind="stable")
        rank = np.empty(len(order), dtype=np.float64)
        rank[order] = np.arange(len(order))
        near_best = ((finish - finish.min()) /
                     max(np.median(projections[:, 2]), 1e-9))
        contrast_features = ()
        if self.contrast:
            remaining = self.critical[tasks] - np.array([
                self.w.tasks[i].mi for i in tasks
            ]) / max(vm.mips for vm in self.w.vms)
            finish_after = np.maximum(float(partial[0]), finish)
            contrast_features = (np.column_stack((np.array(child_features)[:, 1],
                                                   (finish - now + remaining) / ms,
                                                   (finish_after - float(partial[0])) / ms)),)
        columns = (
            projections / [ms, ms, ms, energy_scale, cost_scale, late_scale],
            (finish - np.repeat(finish_grid.min(axis=1), free_count)) / ms,
            (finish - np.tile(finish_grid.min(axis=0), len(ready))) / ms,
            np.searchsorted(np.sort(finish), finish, side="right") / len(finish),
            self.static[tasks], slack, self.vm[vms], utilization[vms], np.array(child_features),
            np.broadcast_to(system, (len(finish), len(system))),
            *contrast_features, near_best, 1 / (1 + rank), tasks / self.n, vms / len(self.w.vms),
        )
        summary = np.r_[system, (np.asarray(partial) - reference_progress) / self.scales]
        return Observation(np.clip(np.column_stack(columns), -10, 10).astype(np.float32),
                           tasks, vms, np.clip(summary, -10, 10).astype(np.float32))

    def increment(self, previous, pair):
        finish = max(previous[0], pair["eft_s"])
        energy = (self.idle_power * (finish - previous[0])
                  + self.extra_power[pair["vm_id"]] * pair["execution_s"])
        return np.array([finish - previous[0], energy, pair["cost_cents"],
                         pair["immediate_tardiness_s"]])
