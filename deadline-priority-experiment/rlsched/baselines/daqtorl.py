"""Paper-based DAQ-TORL reconstruction using the released simulator."""
import argparse
from collections import defaultdict, deque
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.feasibility import bounds
from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.graph import static_graph, topological_order
from rlsched.rollout import key
from rlsched.train import seed_all


def retain(candidates, due, makespan):
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["task_id"]].append(candidate)
    earliest = {task: min(c["eft_s"] for c in pairs) for task, pairs in groups.items()}
    slack = {task: due[task] - value for task, value in earliest.items()}
    urgent = sorted((task for task in groups if slack[task] <= 0.01 * makespan),
                    key=lambda task: (slack[task], task))[:math.ceil(0.35 * len(groups))]
    urgent = set(urgent)
    tolerance = 0.002 * makespan
    machines = {c["vm_id"] for c in candidates}
    protected = set()
    for task in urgent:
        near = {c["vm_id"] for c in groups[task] if c["eft_s"] <= earliest[task] + tolerance}
        if len(near) <= 2:
            protected.update(near)
    kept = {}
    for task, pairs in groups.items():
        alternate = any(c["vm_id"] not in protected and c["eft_s"] <= earliest[task] + tolerance for c in pairs)
        kept[task] = sorted((c for c in pairs if task in urgent or (
            not (urgent and len(machines) == 1) and not (alternate and c["vm_id"] in protected))),
            key=lambda c: c["vm_id"])
    if not any(kept.values()):
        kept = {task: sorted(pairs, key=lambda c: c["vm_id"]) for task, pairs in groups.items()}
    retained = []
    order = sorted(kept)
    for slot in range(max(map(len, kept.values()))):
        for task in order:
            if slot < len(kept[task]):
                retained.append(kept[task][slot])
                if len(retained) == 48:
                    return retained
    return retained


class CandidateFeatures:
    def __init__(self, workflow):
        self.w = workflow
        m, _, cost, _ = bounds(workflow)
        volume = sum(task.mi for task in workflow.tasks)
        active_energy = volume * min(vm.active_w / vm.mips for vm in workflow.vms)
        due = list(workflow.deadlines.values())
        self.scales = np.maximum([m, active_energy, cost, max(1, np.mean(due), max(due) / np.sqrt(len(due)))], 1e-9)
        graph, _, _ = static_graph(workflow, m)
        nodes = len(workflow.tasks)
        depth, level = {}, {}
        data = {}
        order = topological_order(workflow)
        for task in order:
            level[task] = 1 + max((level[parent] for parent in workflow.parents[task]), default=0)
            data[task] = sum(workflow.edge_kb[task, child] for child in workflow.children[task])
        for task in reversed(order):
            depth[task] = 1 + max((depth[child] for child in workflow.children[task]), default=0)
        volume_scale = max(task.mi for task in workflow.tasks)
        data_scale = max(max(data.values()), 1)
        self.task = {
            task.id: [task.mi / volume_scale, data[task.id] / data_scale,
                      graph[i, 0], level[task.id] / nodes, depth[task.id] / nodes,
                      len(workflow.parents[task.id]) / nodes, len(workflow.children[task.id]) / nodes]
            for i, task in enumerate(workflow.tasks)
        }
        raw_vm = np.array([[vm.mips, vm.price_cent_per_s, vm.active_w, vm.idle_w,
                            workflow.bandwidth.get(f"{vm.layer}_{vm.layer}", 0)] for vm in workflow.vms])
        raw_vm /= np.maximum(raw_vm.max(axis=0), 1e-9)
        self.vm = dict(zip(workflow.vm_ids, raw_vm))

    def encode(self, env, state, active, incurred):
        candidates = retain(state["candidates"], self.w.deadlines, self.scales[0])
        m, e, c, late = self.scales
        count, now = len(self.w.tasks), env.time
        available = list(env.available.values())
        shared = [now / m, len(env.completed) / count, 1 - len(env.scheduled) / count,
                  len(state["ready_tasks"]) / count, len(state["free_vms"]) / len(self.w.vms),
                  np.mean(available) / m, max(available) / m, active / e, incurred / c]
        result = []
        for pair in candidates:
            task, machine = key(pair)
            due = self.w.deadlines[task]
            est, eft = pair["est_s"], pair["eft_s"]
            communication = max((self.w.transfer_s(parent, task, env.placement[parent], machine)
                                 for parent in self.w.parents[task]), default=0)
            result.append([
                *shared, *self.task[task], *self.vm[machine], env.available[machine] / m,
                est / m, eft / m, pair["execution_s"] / m, communication / m,
                pair["active_energy_j"] / e, pair["cost_cents"] / c,
                pair["immediate_tardiness_s"] / late, (est - now) / m,
                due / m, (due - eft) / m, *([0.25] * 4),
            ])
        return candidates, np.clip(np.array(result, dtype=np.float32), -10, 10)

    def reward(self, pair, result=None):
        deviation = pair["immediate_tardiness_s"]
        projected = [pair[k] for k in ("eft_s", "active_energy_j", "cost_cents", "immediate_tardiness_s")]
        penalty = min(6, 1 + deviation / self.scales[3]) if deviation > 1e-9 else 0
        value = np.clip(-0.04 * np.mean(projected / self.scales) - penalty, -8, 1)
        if result is not None:
            measured = [result[k] for k in ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")]
            terminal = -6 * np.mean(np.clip(measured / self.scales, 0, 8) * [1, 1, 1, 3])
            value = np.clip(value + np.clip(terminal, -30, 2), -30, 2)
        return float(value)


def train(workflow, seed, episodes=20, report=None):
    rng = seed_all(seed, 1)
    features = CandidateFeatures(workflow)
    online = nn.Sequential(nn.Linear(36, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 1))
    target = nn.Sequential(nn.Linear(36, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 1))
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=3e-4)
    memory = deque(maxlen=50_000)
    updates = 0
    start = perf_counter()
    for episode in range(episodes + 1):
        learning = episode < episodes
        env = EventDrivenEnv(workflow)
        state = env.observe()
        active = incurred = 0
        candidates, features_now = features.encode(env, state, active, incurred)
        while not env.done:
            with torch.no_grad():
                greedy = online(torch.from_numpy(features_now)).argmax().item()
            eps = max(0.03, 0.25 * 0.965 ** episode) if learning else 0
            action = int(rng.integers(len(candidates))) if learning and rng.random() < eps else greedy
            pair = candidates[action]
            state = env.step(*key(pair))
            active += pair["active_energy_j"]
            incurred += pair["cost_cents"]
            follow, features_next = features.encode(env, state, active, incurred) if not env.done else ([], None)
            if learning:
                value = features.reward(pair, env.result() if env.done else None)
                memory.append((features_now[action].copy(), value, features_next))
                if len(memory) >= 64:
                    batch = [memory[i] for i in rng.choice(len(memory), 64, replace=False)]
                    x = torch.from_numpy(np.stack([row[0] for row in batch]))
                    y = torch.tensor([row[1] for row in batch], dtype=torch.float32)
                    next_indices = [i for i, row in enumerate(batch) if row[2] is not None]
                    if next_indices:
                        lengths = [len(batch[i][2]) for i in next_indices]
                        combined = torch.from_numpy(np.concatenate([batch[i][2] for i in next_indices]))
                        with torch.no_grad():
                            greedy_options = online(combined).squeeze(-1).split(lengths)
                            offsets = np.cumsum([0, *lengths[:-1]])
                            best = [int(g.argmax()) + offset for g, offset in zip(greedy_options, offsets)]
                            y[next_indices] += 0.95 * target(combined[best]).squeeze(-1)
                    loss = F.mse_loss(online(x).squeeze(-1), y)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(online.parameters(), 5)
                    optimizer.step()
                    updates += 1
                    if updates % 150 == 0:
                        target.load_state_dict(online.state_dict())
            candidates, features_now = follow, features_next
        if report is not None:
            report(episode, env.result())
    return env, {"episodes": episodes, "updates": updates, "wall_s": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--deadlines", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    env, budget = train(Workflow(args.instance, args.deadlines), args.seed,
                        report=lambda ep, result: print(ep + 1, result, flush=True))
    env.write_schedule(args.out)
    print(replay_schedule(args.instance, args.deadlines, args.out), budget, flush=True)


if __name__ == "__main__":
    main()
