"""Estimate the marginal deadline loss of an extra VM reservation."""
from functools import partial

import queue_pressure as previous
import run
from scheduler import np

VARIANTS = ("full", "one_rival", "no_reservation", "no_forecast", "fixed_weights", "untrained")


def reservation_loss(finishes, arrivals, durations, available, candidates, ready, free, deadlines):
    """Return added overrun in seconds for each flattened candidate and rival."""
    current = np.maximum(arrivals, available) + durations
    best = current.min(axis=1)
    reserved = np.maximum(arrivals[:, free].T, finishes[:, None]) + durations[:, free].T
    after = reserved
    if current.shape[1] > 1:
        alternative = np.broadcast_to(best[:, None], current.shape).copy()
        alternative[np.arange(len(ready)), current.argmin(axis=1)] = np.partition(current, 1, axis=1)[:, 1]
        after = np.minimum(reserved, alternative[:, free].T)
    loss = np.maximum(0.0, after - deadlines) - np.maximum(0.0, best - deadlines)
    return np.where(candidates[:, None] != ready, np.maximum(0.0, loss), 0.0)


class MultiRivalFeatures(previous.PressureFeatures):
    def __init__(self, workflow, count):
        super().__init__(workflow)
        self.count = count

    def encode(self, state, variant):
        pairs, tasks, vms, finish, forecast, x, context = super().encode(state, variant)
        # Keep an equal-width actor across arms. The old rival feature is
        # replaced by the new estimate and the previous gap remains active.
        if variant == "no_forecast":
            width = len(state["free_vms"])
            earliest = finish.min()
            due = np.sort(self.effective_due[tasks[::width]])
            exposed = (np.searchsorted(due, finish, side="right") - np.searchsorted(due, earliest, side="right")) / len(due)
            x = np.column_stack((x, np.log1p((finish-earliest)/self.time_scale)*(1+exposed)))
        x[:, 11] = 0.0
        if variant not in ("no_forecast", "no_reservation"):
            width = len(state["free_vms"])
            ready = tasks[::width]
            count = 1 if variant == "one_rival" else self.count
            rivals = ready[np.argsort(self.effective_due[ready], kind="stable")[:count + 1]]
            if len(rivals) > 1:
                arrivals = np.full((len(rivals), self.m), state["time_s"])
                for i, rival in enumerate(rivals):
                    for parent, transfer in self.parents[rival]:
                        arrivals[i] = np.maximum(arrivals[i], self.assigned_finish[parent] +
                                                 transfer[self.assigned_vm[parent]])
                loss = reservation_loss(finish, arrivals, self.duration[rivals], self.available, tasks,
                                        rivals, vms, self.effective_due[rivals])
                # A candidate outside the first k leaves those k rivals in
                # place, while a candidate inside the first k admits k+1.
                if len(rivals) > count:
                    loss[:, -1] *= np.isin(tasks, rivals[:-1])
                x[:, 11] = np.log1p(loss.sum(axis=1) / self.time_scale)
        return pairs, tasks, vms, finish, forecast, x, context


class MultiRivalActor(previous.PressureActor):
    def __init__(self, seed, variant, penalty):
        # Retain the gap head even for the no-forecast arm.
        super().__init__(seed, "full" if variant == "no_forecast" else variant)
        self.variant = variant
        self.heads[11, 3] = -penalty


def configure(count, penalty):
    run.Actor = partial(MultiRivalActor, penalty=penalty)
    run.Features = partial(MultiRivalFeatures, count=count)
