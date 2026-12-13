"""Fixed-checkpoint, action-conditional forecasts for development study 53."""
import numpy as np

from rlsched.fastfork import fast_fork
from .fork_ranking import rival_forecasts
from .horizons import lookahead


def money(policy, rival, reference, vm):
    price = policy.price[policy.w.vindex[vm]]
    return float((price - policy.price[reference]) * policy.size[policy.w.tindex[rival]])


def project(policy, theta, env, state, spill, arm):
    """Keep a common target set even when the branch schedules different jobs."""
    rivals = rival_forecasts(policy, env, state)
    data = []
    for i, pair in enumerate(state["candidates"]):
        rival, best, _ = rivals[i]
        cost = float(spill[i])
        steps = unresolved = 0
        vm = risk = None
        if arm == "h16":
            steps, vm, delta = lookahead(policy, theta, env, pair, rival, best, 16)
            if vm is not None:
                cost = delta
        elif arm == "joint":
            branch = fast_fork(env)
            branch.step(pair["task_id"], pair["vm_id"])
            policy.continue_from(branch, theta, "full", max_steps=16)
            steps = len(branch.decisions) - len(env.decisions)
            vm = branch.placement.get(rival)
            if vm is not None:
                cost = money(policy, rival, best, vm)
            risk = 0.
            for task in state["ready_tasks"]:
                finish = branch.finish.get(task)
                if finish is None:
                    unresolved += 1
                    finish = branch.time + policy.dur[env.w.tindex[task]].min()
                risk += max(0., finish - env.w.deadlines[task])
        elif arm != "full":
            raise ValueError(arm)
        data.append(dict(rival=rival, best=best, predicted_vm=vm, cost=cost, late=risk,
                         unresolved=unresolved, steps=steps))
    return data


def score(policy, theta, env, state, full, weights, spill, arm):
    data = project(policy, theta, env, state, spill, arm)
    costs = np.array([x["cost"] for x in data])
    cash = full + weights[2] * np.exp(theta[12]) * (spill - costs)
    scores = cash
    if arm == "joint":
        risk = np.array([x["late"] for x in data])
        scores = cash - weights[3] * np.exp(theta[3]) * (risk - risk.min()) / policy.scale
    return scores, cash, data
