"""Deadline-aware displacement of a competing ready task on the same VM."""
import run
import scheduler
from deadline_priority import DeadlineActor, DeadlineFeatures
from scheduler import np
from queue_displacement import displacement

DISCOUNT = 0.96
INITIAL_PENALTY = 4.0


class QueueFeatures(DeadlineFeatures):
    def encode(self, state, variant):
        pairs, tasks, vms, finish, forecast, features, context = super().encode(state, variant)
        width = len(state["free_vms"])
        penalty = np.zeros_like(finish)
        if variant not in ("no_forecast", "no_displacement"):
            penalty = displacement(finish.reshape(-1, width), self.effective_due[tasks[::width]],
                                   state["time_s"]).ravel()
        return pairs, tasks, vms, finish, forecast, np.column_stack(
            (features, np.log1p(penalty / self.time_scale))), context


class QueueActor(DeadlineActor):
    def __init__(self, seed, variant):
        super().__init__(seed, variant)
        self.heads = np.vstack((self.heads, [0, 0, 0, -INITIAL_PENALTY]))
        self.parameters = (self.heads, self.gate, self.value)
        self.first[0] = np.zeros_like(self.heads)
        self.second[0] = np.zeros_like(self.heads)


run.Features = QueueFeatures
run.Actor = QueueActor
# The central-module ablation retains the occupancy-aware child forecast.
run.VARIANTS = ("full", "no_forecast", "fixed_weights", "no_displacement", "untrained")
run.DEFAULT = run.ROOT / "queue-results"
scheduler.GAMMA = DISCOUNT

if __name__ == "__main__":
    run.main()



