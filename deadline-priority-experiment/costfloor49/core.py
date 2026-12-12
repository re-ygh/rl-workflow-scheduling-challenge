"""Experiment 49: cost-floor search on top of the experiment 48 actor.

The actor, its features and the prior are those of experiment 48 (arm full).
The per-run budget stays at 20 episodes. What changes is the search and the
episode objective:

* episode 1 runs the unperturbed prior and becomes the run's own reference;
* episodes 2-11 walk a fixed grid that raises the cost coefficient a0 (and
  optionally the slack coefficient a4) in log space;
* episodes 12-20 are a (1+1) evolution strategy around the best episode so far,
  with the late-phase noise scale of experiment 48.

Objective: cost relative to the reference, a hinge penalty when makespan or
energy exceed the reference by more than TAU, and a small linear penalty on
extra tardiness measured in units of 1% of the summed deadlines.
No paper reference enters training or checkpoint selection.
"""
import numpy as np
from opportunity48.policy import START, METRICS

TAU = 0.06          # tolerated makespan / energy growth over the run's own prior
HINGE = 20.0        # penalty slope beyond TAU
LATE_WEIGHT = 0.005 # cost-equivalent of +1% of summed deadlines of extra tardiness
GRID = [(d0, d4) for d0 in (0.5, 0.75, 1.0, 1.25, 1.5) for d4 in (0.0, 1.0)]
SIGMA = 0.26 * np.r_[np.ones(13), np.full(16, .25)]

def loss(result, ref, total_deadline):
    m = result["makespan_s"] / ref["makespan_s"]
    e = result["energy_j"] / ref["energy_j"]
    c = result["cost_cents"] / ref["cost_cents"]
    extra = (result["sla_tardiness_s"] - ref["sla_tardiness_s"]) / (0.01 * total_deadline)
    return float(c + HINGE * (max(0., m - 1 - TAU) + max(0., e - 1 - TAU)) + LATE_WEIGHT * max(0., extra))

def train(policy, seed, episodes=20):
    if episodes < 1 + len(GRID):
        raise ValueError("budget smaller than the fixed grid")
    rng = np.random.default_rng(seed)
    total = sum(policy.w.deadlines.values())
    ledger, ref = [], None
    best, winner = float("inf"), START.copy()
    for ep in range(episodes):
        if ep == 0:
            theta, phase = START.copy(), "prior"
        elif ep <= len(GRID):
            d0, d4 = GRID[ep - 1]
            theta = START.copy(); theta[0] += d0; theta[4] += d4
            phase = "grid"
        else:
            theta, phase = winner + SIGMA * rng.standard_normal(len(START)), "refine"
        env, count, _ = policy.run(theta, "full")
        result = env.result()
        if ref is None:
            ref = dict(result)
        value = loss(result, ref, total)
        ledger.append(dict(episode=ep + 1, phase=phase, loss=value, parameters=theta.tolist(),
                           pairs=count, **result))
        if value < best:
            best, winner = value, theta.copy()
    return winner, ledger
