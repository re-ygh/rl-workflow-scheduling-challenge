"""Run the original policy with one additional deadline feature."""

from collections import deque

import run
from scheduler import Actor, Features

np = run.np


class DeadlineFeatures(Features):
    def __init__(self, workflow):
        super().__init__(workflow)
        effective_due = self.due.copy()
        remaining_children = [len(children) for children in self.children]
        leaves = deque(i for i, count in enumerate(remaining_children) if count == 0)
        while leaves:
            child = leaves.popleft()
            # A parent must leave enough time for its child to execute, even
            # under the optimistic assumption of zero transfer and waiting.
            latest_parent_finish = effective_due[child] - self.min_duration[child]
            for parent, _ in self.parents[child]:
                effective_due[parent] = min(effective_due[parent], latest_parent_finish)
                remaining_children[parent] -= 1
                if remaining_children[parent] == 0:
                    leaves.append(parent)
        self.effective_due = effective_due
        unique, ranks = np.unique(effective_due, return_inverse=True)
        self.urgency = 1.0 - ranks / max(1, len(unique) - 1)

    def encode(self, state, variant):
        pairs, tasks, vms, finish, forecast, features, context = super().encode(state, variant)
        by_task = finish.reshape(-1, len(state["free_vms"]))
        best_finish = np.repeat(by_task.min(axis=1), by_task.shape[1])
        # Earlier deadlines keep their priority after expiring. On a slower
        # VM, reduce the bonus by the additional predicted deadline overrun.
        extra_overrun = (
            np.maximum(0.0, finish - self.effective_due[tasks])
            - np.maximum(0.0, best_finish - self.effective_due[tasks])
        )
        deadline_feature = self.urgency[tasks] / (1.0 + extra_overrun / self.time_scale)
        return pairs, tasks, vms, finish, forecast, np.column_stack((features, deadline_feature)), context


class DeadlineActor(Actor):
    def __init__(self, seed, variant):
        super().__init__(seed, variant)
        # Keep the original initialization for existing features and let
        # training update the new urgency coefficient alongside the rest.
        self.heads = np.vstack((self.heads, [0.0, 0.0, 0.0, 2.0]))
        self.parameters = (self.heads, self.gate, self.value)
        self.first[0] = np.zeros_like(self.heads)
        self.second[0] = np.zeros_like(self.heads)


# Set these at import time so Windows worker processes use the same policy.
run.Actor = DeadlineActor
run.Features = DeadlineFeatures
run.DEFAULT = run.ROOT / "deadline-results"
run.VARIANTS = ("full", "untrained")

if __name__ == "__main__":
    run.main()
