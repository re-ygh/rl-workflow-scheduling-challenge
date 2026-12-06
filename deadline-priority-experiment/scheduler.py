"""Full-coverage actor and child-completion counterfactual features."""
from collections import deque

import numpy as np


METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
VARIANTS = ("full", "no_forecast", "fixed_weights", "simple_forecast", "untrained")
GAMMA = 0.96
BATCH = 64


def softmax(x):
    shifted = np.exp(x - x.max())
    return shifted / shifted.sum()


class Features:
    """Cache only static workflow quantities and the observed placements."""

    def __init__(self, workflow):
        self.w = workflow
        self.n, self.m = len(workflow.tasks), len(workflow.vms)
        self.task_ids, self.vm_ids = workflow.task_ids, workflow.vm_ids
        self.due = np.array([workflow.deadlines[t] for t in self.task_ids])
        self.duration = np.array([t.mi for t in workflow.tasks])[:, None] / [
            v.mips for v in workflow.vms
        ]
        self.min_duration = self.duration.min(axis=1)
        self.idle = sum(v.idle_w for v in workflow.vms)
        self.extra_power = np.array([v.active_w - v.idle_w for v in workflow.vms])
        self.price = np.array([v.price_cent_per_s for v in workflow.vms])
        self.time_scale = max(1.0, float(np.median(self.min_duration)))
        self.scales = np.array([
            self.time_scale,
            self.time_scale * max(1.0, self.idle + self.extra_power.mean()),
            max(1.0, float(np.median(self.duration * self.price))),
            self.time_scale,
        ])
        self.children = [[] for _ in self.task_ids]
        self.parents = [[] for _ in self.task_ids]
        for parent, child in workflow.edge_kb:
            i, j = workflow.tindex[parent], workflow.tindex[child]
            transfer = np.array([
                [workflow.transfer_s(parent, child, src, dst) for dst in self.vm_ids]
                for src in self.vm_ids
            ])
            self.children[i].append((j, transfer))
            self.parents[j].append((i, transfer))
        edges = [(i, j, a) for i, children in enumerate(self.children) for j, a in children]
        self.edge_source = np.array([i for i, _, _ in edges], dtype=int)
        self.edge_target = np.array([j for _, j, _ in edges], dtype=int)
        self.edge_transfer = np.stack([a for _, _, a in edges]) if edges else np.empty((0, self.m, self.m))
        incoming = [len(items) for items in self.parents]
        ready = deque(i for i, count in enumerate(incoming) if count == 0)
        order = []
        while ready:
            i = ready.popleft()
            order.append(i)
            for j, _ in self.children[i]:
                incoming[j] -= 1
                if incoming[j] == 0:
                    ready.append(j)
        self.rank = self.min_duration.copy()
        for i in reversed(order):
            if self.children[i]:
                self.rank[i] += max(self.rank[j] for j, _ in self.children[i])
        self.rank /= max(1.0, self.rank.max())

    def reset(self):
        self.assigned_finish = np.zeros(self.n)
        self.assigned_vm = np.full(self.n, -1, dtype=int)
        self.available = np.zeros(self.m)
        self.max_finish = 0.0
        self.tardy = 0.0
        self.spent = 0.0
        self.extra_energy = 0.0

    def update(self, task, vm, finish):
        added_time = max(0.0, finish - self.max_finish)
        run = self.duration[task, vm]
        added_energy = self.idle * added_time + self.extra_power[vm] * run
        added_cost = self.price[vm] * run
        added_tardy = max(0.0, finish - self.due[task])
        self.assigned_finish[task] = finish
        self.assigned_vm[task] = vm
        self.available[vm] = finish
        self.max_finish = max(self.max_finish, finish)
        self.tardy += added_tardy
        self.spent += added_cost
        self.extra_energy += self.extra_power[vm] * run
        return np.array([added_time, added_energy, added_cost, added_tardy])

    def interval_tardiness(self, start, end):
        """Total time tasks spent unfinished and past due in this interval."""
        stop = np.where(self.assigned_vm < 0, end, np.minimum(self.assigned_finish, end))
        return float(np.maximum(0.0, stop - np.maximum(start, self.due)).sum())

    def forecast(self, task, vms, finish, now, variant, cache):
        """Return child completion delay and lateness risk in seconds per pair."""
        out = np.zeros((len(vms), 3))
        if not self.children[task]:
            return out
        occupancy = np.broadcast_to(self.available, (len(vms), self.m)).copy()
        occupancy[np.arange(len(vms)), vms] = finish
        for child, transfer in self.children[task]:
            if child not in cache:
                # Cache two largest parent contributions per destination so the
                # candidate parent's contribution can be replaced independently.
                rows = [np.full(self.m, now)]
                parent_ids = [-1]
                for parent, other_transfer in self.parents[child]:
                    placement = self.assigned_vm[parent]
                    if placement >= 0:
                        rows.append(self.assigned_finish[parent] + other_transfer[placement])
                    else:
                        rows.append(np.full(self.m, now + self.min_duration[parent]))
                    parent_ids.append(parent)
                values = np.stack(rows)
                best = values.argmax(axis=0)
                columns = np.arange(self.m)
                maximum = values[best, columns]
                values[best, columns] = -np.inf
                cache[child] = (maximum, values.max(axis=0), np.array(parent_ids)[best])
            maximum, second, winning_parent = cache[child]
            others = np.where(winning_parent == task, second, maximum)
            arrivals = np.maximum(others, finish[:, None] + transfer[vms])
            free_finish = (arrivals + self.duration[child]).min(axis=1)
            child_finish = free_finish
            if variant != "simple_forecast":
                child_finish = (np.maximum(arrivals, occupancy) + self.duration[child]).min(axis=1)
            out[:, 0] = np.maximum(out[:, 0], child_finish - now)
            out[:, 1] += np.maximum(0.0, child_finish - self.due[child])
            out[:, 2] = np.maximum(out[:, 2], child_finish - free_finish)
        out[:, 1] /= len(self.children[task])
        return out

    def encode(self, state, variant):
        ready, free = state["ready_tasks"], state["free_vms"]
        pairs, now = state["candidates"], state["time_s"]
        tasks = np.array([self.w.tindex[t] for t in ready])
        vms = np.array([self.w.vindex[v] for v in free])
        numbers = np.array([
            (p["est_s"], p["eft_s"], p["execution_s"], p["cost_cents"], p["immediate_tardiness_s"])
            for p in pairs
        ])
        start, finish, duration, cost, tardy = numbers.T
        ti = np.repeat(tasks, len(vms))
        vi = np.tile(vms, len(tasks))
        if len(ti) != len(pairs):
            raise RuntimeError("Complete Cartesian action set required")
        delta_m = np.maximum(0.0, finish - self.max_finish)
        delta_e = self.idle * delta_m + self.extra_power[vi] * duration
        scales = self.scales
        slack = (self.due[ti] - finish) / self.time_scale
        forecast = np.zeros((len(pairs), 3))
        if variant != "no_forecast":
            forecast = self.forecast_all(tasks, vms, finish, now, variant)
        signed_slack = np.sign(slack) * np.log1p(abs(slack))
        x = np.column_stack([
            np.log1p((finish - now) / scales[0]),
            np.log1p(delta_e / scales[1]),
            np.log1p(cost / scales[2]),
            np.log1p(tardy / scales[3]),
            signed_slack,
            self.rank[ti],
            np.log1p((start - now) / scales[0]),
            np.log1p(forecast / scales[0]),
        ])
        ready_pressure = np.mean(self.due[tasks] < now + self.min_duration[tasks])
        done = state["scheduled_count"]
        progress = done / self.n
        g = np.array([
            1.0, progress, len(free) / self.m, len(ready) / (len(ready) + self.m),
            ready_pressure, np.tanh(self.tardy / (scales[3] * max(done, 1))),
            np.tanh(self.spent / (scales[2] * max(done, 1))),
            np.tanh((self.extra_energy + self.idle * self.max_finish) /
                    (scales[1] * max(done, 1))),
        ])
        return pairs, ti, vi, finish, forecast, x, g

    def forecast_all(self, tasks, vms, finish, now, variant):
        """Vectorized equivalent of forecast(), preserving ready × free order."""
        out = np.zeros((len(tasks), len(vms), 3))
        ready_index = np.full(self.n, -1)
        ready_index[tasks] = np.arange(len(tasks))
        source_rows = ready_index[self.edge_source]
        active_edges = np.flatnonzero(source_rows >= 0)
        if not len(active_edges):
            return out.reshape(-1, 3)
        target = self.edge_target[active_edges]
        relevant = np.zeros(self.n, dtype=bool)
        relevant[target] = True
        incoming = np.flatnonzero(relevant[self.edge_target])
        parent = self.edge_source[incoming]
        child = self.edge_target[incoming]
        placement = self.assigned_vm[parent]
        parent_arrivals = np.where(
            placement[:, None] >= 0,
            self.assigned_finish[parent, None] + self.edge_transfer[incoming, placement],
            now + self.min_duration[parent, None],
        )
        best = np.full((self.n, self.m), now)
        np.maximum.at(best, child, parent_arrivals)
        ties = np.zeros_like(best, dtype=int)
        np.add.at(ties, child, parent_arrivals == best[child])
        np.copyto(parent_arrivals, -np.inf, where=parent_arrivals == best[child])
        second = np.full_like(best, now)
        np.maximum.at(second, child, parent_arrivals)
        src = self.edge_source[active_edges]
        unique = ((self.assigned_vm[src, None] < 0)
                  & (now + self.min_duration[src, None] == best[target])
                  & (ties[target] == 1))
        others = np.where(unique, second[target], best[target])
        rows = source_rows[active_edges]
        placements = finish.reshape(len(tasks), len(vms))[rows]
        arrival = np.maximum(others[:, None, :],
                             placements[:, :, None] + self.edge_transfer[active_edges][:, vms, :])
        duration = self.duration[target, None, :]
        free_finish = (arrival + duration).min(axis=2)
        child_finish = free_finish
        if variant != "simple_forecast":
            busy = np.broadcast_to(self.available, arrival.shape).copy()
            busy[:, np.arange(len(vms)), vms] = placements
            child_finish = (np.maximum(arrival, busy) + duration).min(axis=2)
        np.maximum.at(out[:, :, 0], rows, child_finish - now)
        np.add.at(out[:, :, 1], rows, np.maximum(0.0, child_finish - self.due[target, None]))
        np.maximum.at(out[:, :, 2], rows, child_finish - free_finish)
        counts = np.bincount(rows, minlength=len(tasks))
        out[:, :, 1] /= np.maximum(counts, 1)[:, None]
        return out.reshape(-1, 3)


class Actor:
    """Categorical actor with four trainable heads and a state-conditioned mixer."""

    def __init__(self, seed, variant):
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        self.heads = self.rng.normal(0.0, 0.01, (10, 4))
        self.heads[:4] -= np.eye(4) * 2.0
        self.heads[5] += [2.8, 1.0, 1.1, 1.0]
        self.heads[4, 3] -= 0.60
        self.heads[7, 0] -= 0.22
        self.heads[8, 3] -= 0.22
        self.heads[9, 3] -= 0.18
        self.gate = self.rng.normal(0.0, 0.01, (8, 4))
        self.gate[4, 3] += 0.8
        self.gate[5, 3] += 0.6
        self.gate[6, 2] += 0.3
        self.gate[7, 1] += 0.3
        self.gate[3, 0] += 0.4
        self.value = np.zeros(8)
        self.parameters = (self.heads, self.gate, self.value)
        self.first = [np.zeros_like(p) for p in self.parameters]
        self.second = [np.zeros_like(p) for p in self.parameters]
        self.updates = 0

    def score(self, x, g):
        if self.variant == "fixed_weights":
            simplex = np.full(4, 0.25)
        else:
            simplex = softmax(g @ self.gate)
        weights = 0.05 + 0.80 * simplex
        return x @ self.heads @ weights, weights, simplex

    def remember(self, x, g, probabilities, chosen, simplex):
        contrast = x[chosen] - probabilities @ x
        weights = 0.05 + 0.80 * simplex
        heads = np.outer(contrast, weights)
        gate = np.zeros_like(self.gate)
        if self.variant != "fixed_weights":
            head_effect = contrast @ self.heads
            gate = np.outer(g, 0.80 * simplex * (head_effect - simplex @ head_effect))
        return heads, gate

    def learn(self, rewards, observations, gradients):
        returns = np.empty(len(rewards))
        carry = 0.0
        for i in reversed(range(len(rewards))):
            carry = rewards[i] + GAMMA * carry
            returns[i] = carry
        value_error = returns - observations @ self.value
        # Normalize within the episode to keep the update scale comparable
        # across workflows. The critic still sees the unnormalized returns.
        advantages = np.clip(value_error / (value_error.std() + 1e-6), -5.0, 5.0)
        indices = self.rng.permutation(len(rewards))
        for start in range(0, len(rewards), BATCH):
            batch = indices[start:start + BATCH]
            advantage = advantages[batch]
            heads, gate = (np.tensordot(advantage, block[batch], axes=(0, 0)) / len(batch)
                           for block in gradients)
            critic = np.clip(value_error[batch], -20.0, 20.0) @ observations[batch] / len(batch)
            self.updates += 1
            for i, gradient in enumerate((heads, gate, critic)):
                self.first[i] *= 0.9
                self.first[i] += 0.1 * gradient
                self.second[i] *= 0.999
                self.second[i] += 0.001 * gradient ** 2
                corrected_mean = self.first[i] / (1 - 0.9 ** self.updates)
                corrected_var = self.second[i] / (1 - 0.999 ** self.updates)
                rate = 0.008 if i < 2 else 0.03
                self.parameters[i][...] += rate * corrected_mean / (np.sqrt(corrected_var) + 1e-8)
