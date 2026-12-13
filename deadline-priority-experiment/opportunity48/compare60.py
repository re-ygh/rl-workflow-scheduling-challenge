"""Compare exact eligibility and learned confidence at equal actor scale."""
from dataclasses import replace

import numpy as np

from .replicate59 import experiment, frozen
from .soft55 import complete, advantages


def flag(policy, theta, env, state, full, weights, spill, alpha):
    data = complete(policy, theta, env, state, spill)
    terminal = np.array([f["terminal"] for f in data])
    delta = terminal[full.argmax()] - terminal
    eligible = (delta[:, 2] > 1e-8) & (delta >= 0.).all(axis=1)
    for f, ok in zip(data, eligible, strict=True):
        f["eligible"] = bool(ok)
    cash = full + advantages(policy, theta, weights, full, data)[:, 2]
    return full + alpha * 4. * weights[2] * eligible, cash, data


class Compare:
    def __init__(self):
        self.model = frozen()

    def __call__(self, policy, theta, env, state, full, weights, spill, arm):
        args = policy, theta, env, state, full, weights, spill
        if arm == "flag17":
            if policy.n - len(env.decisions) <= 17:
                return flag(*args, self.model.alpha)
            arm = "full"
        if arm == "long":
            return replace(self.model, size=33)(*args, "learned")
        return self.model(*args, arm)


if __name__ == "__main__":
    experiment(60, "full cost flag17 learned long", Compare(), {"long": 33}, 1, ("compare60",))
