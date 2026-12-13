"""Static task graph and directed message passing."""
import numpy as np
import torch
from torch import nn


class DAGEncoder(nn.Module):
    def __init__(self, feature_dim, width=64):
        super().__init__()
        self.input = nn.Linear(feature_dim, width)
        self.layers = nn.ModuleList(nn.Linear(width * 5, width) for _ in range(2))

    def forward(self, task_features, edges):
        hidden = torch.tanh(self.input(task_features))
        parents, children = edges
        for layer in self.layers:
            messages = [hidden]
            for source, target in ((parents, children), (children, parents)):
                values = hidden[source]
                count = torch.bincount(target, minlength=len(hidden)).clamp_min(1)
                total = torch.zeros_like(hidden).index_add(0, target, values)
                index = target[:, None].expand_as(values)
                maximum = torch.full_like(hidden, -torch.inf)
                maximum = maximum.scatter_reduce(0, index, values, "amax", include_self=True)
                maximum = torch.where(maximum.isfinite(), maximum, 0)
                messages.extend((total / count[:, None], maximum))
            hidden = torch.tanh(layer(torch.cat(messages, dim=-1)))
        return hidden


def topological_order(workflow):
    pending = {task: len(workflow.parents[task]) for task in workflow.task_ids}
    order = [task for task in workflow.task_ids if pending[task] == 0]
    for task in order:
        for child in workflow.children[task]:
            pending[child] -= 1
            if pending[child] == 0:
                order.append(child)
    return order


def static_graph(workflow, makespan):
    order = topological_order(workflow)
    mips = np.array([vm.mips for vm in workflow.vms])
    sizes = {task.id: task.mi for task in workflow.tasks}
    with_transfer = {}
    for parent, child in workflow.edge_kb:
        with_transfer[parent, child] = np.mean([
            workflow.transfer_s(parent, child, src, dst)
            for src in workflow.vm_ids for dst in workflow.vm_ids
        ])
    upward, downward, critical = {}, {}, {}
    for task in reversed(order):
        children = workflow.children[task]
        upward[task] = (np.mean(sizes[task] / mips)
                        + max((with_transfer[task, c] + upward[c] for c in children), default=0))
        critical[task] = sizes[task] / max(mips) + max((critical[c] for c in children), default=0)
    for task in order:
        downward[task] = max((np.mean(sizes[p] / mips) + with_transfer[p, task] + downward[p]
                              for p in workflow.parents[task]), default=0)
    due = np.array([workflow.deadlines[task] for task in workflow.task_ids])
    due_rank = np.searchsorted(np.sort(due), due, side="right") / len(due)
    features = np.array([
        [upward[t] / makespan, downward[t] / makespan, critical[t] / makespan,
         np.log1p(len(workflow.children[t])), np.log1p(len(workflow.parents[t])),
         np.log1p(sum(workflow.edge_kb[t, c] for c in workflow.children[t])) / 10,
         due_rank[i], sizes[t] / max(mips) / makespan]
        for i, t in enumerate(workflow.task_ids)
    ], dtype=np.float32)
    edges = np.array([(workflow.tindex[a], workflow.tindex[b]) for a, b in workflow.edge_kb],
                     dtype=np.int64).reshape(-1, 2).T
    return features, edges, np.array([critical[task] for task in workflow.task_ids])
