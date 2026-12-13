"""Non-mandatory multi-objective terminal advantages for the trained actor."""
import numpy as np

from .cycle import main
from .tail54 import complete, window


def advantages(policy, theta, weights, full, data):
    outcomes = np.array([f["terminal"] for f in data])
    gains = outcomes[full.argmax()] - outcomes
    scale = np.array([policy.scale, policy.scale * sum(v.active_w for v in policy.w.vms),
                      policy.mi.mean() * policy.rate.mean(), policy.scale])
    factors = weights * np.array([1., np.exp(theta[2]), np.exp(theta[12]), np.exp(theta[3])])
    return gains / scale * factors


def soft_window(policy, theta, env, state, full, weights, spill, arm, size):
    if arm in ("full", "cash", "safe") or policy.n - len(env.decisions) > size:
        return window(policy, theta, env, state, full, weights, spill, arm, size)
    data = complete(policy, theta, env, state, spill)
    gain = advantages(policy, theta, weights, full, data)
    cost = full + gain[:, 2]
    return {"cost": cost, "soft": full + gain.sum(axis=1)}[arm], cost, data


def score(policy, theta, env, state, full, weights, spill, arm):
    return soft_window(policy, theta, env, state, full, weights, spill, arm, 17)


if __name__ == "__main__":
    main(score, ("tail54", "soft55"))
