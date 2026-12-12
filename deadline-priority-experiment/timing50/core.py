"""Experiment 50: when tardiness is charged, on the experiment 48 actor.

Two arms share actor, prior, seeds, noise, 20-episode budget, update rule and
checkpoint selection of experiment 48 (arm full). They differ only in the
tardiness term of the episode return:

* assignment: the full lateness max(0, F_i - d_i) of task i is charged at the
  decision that assigns it;
* interval: between consecutive decision events [a, b] (the last one runs to
  the makespan) every task contributes the part of [d_i, F_i] that falls in
  [a, b], so lateness is charged while it accrues.

Both charges are discounted per decision with GAMMA. Without discounting
(GAMMA = 1) both totals equal the simulator tardiness exactly, so the arms
would be identical; test_timing checks that identity.
"""
import numpy as np
from opportunity48.policy import START, METRICS

GAMMA = 0.999

def charges(env, mode):
    """Per-decision tardiness charge (seconds), in decision order."""
    w = env.w
    dec = env.decisions
    order = [d["task_id"] for d in dec]
    finish = np.array([env.finish[t] for t in order])
    due = np.array([w.deadlines[t] for t in order])
    if mode == "assignment":
        return np.maximum(0.0, finish - due)
    if mode != "interval":
        raise ValueError(mode)
    events = np.array([d["event_s"] for d in dec])
    a = events
    b = np.r_[events[1:], max(env.finish.values())]
    late = finish > due
    lo, hi = due[late], finish[late]
    # overlap of every decision interval with every late task's [d_i, F_i]
    ov = np.minimum(b[:, None], hi[None, :]) - np.maximum(a[:, None], lo[None, :])
    return np.maximum(0.0, ov).sum(1)

def discounted(c, gamma=GAMMA):
    return float(np.sum(c * gamma ** np.arange(len(c))))

def train(policy, seed, scale, mode, episodes=20, gamma=GAMMA):
    """opportunity48.policy.train (arm full) with the tardiness term replaced."""
    rng = np.random.default_rng(seed)
    center = START.copy()
    value, ledger, best = None, [], float("inf")
    objective = np.array([1., 1., 6., .24])
    for ep in range(episodes):
        sigma = (.52 if ep < 10 else .26) * np.r_[np.ones(13), np.full(16, .25)]
        noise = rng.standard_normal(len(center)) if ep else np.zeros(len(center))
        theta = center + sigma * noise
        env, count, _ = policy.run(theta, "full")
        result = env.result()
        signal = discounted(charges(env, mode), gamma)
        raw = np.array([result[k] for k in METRICS[:3]] + [signal])
        reward = -raw / scale
        if value is None:
            value = reward.copy()
        adv = float(objective @ (reward - value))
        loss = float(-objective @ reward)
        ledger.append(dict(episode=ep + 1, loss=loss, tardiness_signal=signal, parameters=theta.tolist(),
                           pairs=count, **result))
        center += .12 * np.tanh(adv / .03) * sigma * noise
        value += .25 * (reward - value)
        if loss < best:
            best, winner = loss, theta.copy()
        if ep == 9:
            center = winner.copy()
    return winner, ledger
