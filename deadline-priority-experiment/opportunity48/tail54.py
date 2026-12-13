"""Development-only test of a bounded terminal improvement opportunity."""
import numpy as np

from rlsched.fastfork import fast_fork
from .cycle import main
from .joint53 import money, project
from .policy import METRICS


def complete(policy, theta, env, state, spill):
    data = project(policy, theta, env, state, spill, "full")
    for item, pair in zip(data, state["candidates"], strict=True):
        branch = fast_fork(env)
        branch.step(pair["task_id"], pair["vm_id"])
        policy.continue_from(branch, theta, "full")
        rival = item["rival"]
        if rival:
            item["predicted_vm"] = branch.placement[rival]
            item["cost"] = money(policy, rival, item["best"], branch.placement[rival])
        result = branch.result()
        item.update(steps=len(branch.decisions)-len(env.decisions),
                    late=sum(max(0., branch.finish[t]-env.w.deadlines[t]) for t in state["ready_tasks"]),
                    terminal=[result[k] for k in METRICS])
    return data


def bonus_scores(full, weights, terminal):
    reference = terminal[full.argmax()]
    gains = reference - terminal
    savings = gains[:, 2] > 1e-8
    pareto = savings & np.all(gains >= 0., axis=1)
    # Positive normalization preserves actor ranking even when logits are very large.
    bounded = (full - full.max()) / (1 + np.ptp(full))
    bonus = 1 + weights[2] * gains[:, 2] / max(reference[2], 1e-12)
    return bounded + savings * bonus, bounded + pareto * bonus


def window(policy, theta, env, state, full, weights, spill, arm, size):
    if arm == "full" or policy.n - len(env.decisions) > size:
        return full, full, project(policy, theta, env, state, spill, "full")
    data = complete(policy, theta, env, state, spill)
    cash, safe = bonus_scores(full, weights, np.array([f["terminal"] for f in data]))
    return {"cash": cash, "safe": safe}[arm], cash, data


def score(policy, theta, env, state, full, weights, spill, arm):
    return window(policy, theta, env, state, full, weights, spill, arm, 17)


if __name__ == "__main__":
    main(score, ("tail54",))
