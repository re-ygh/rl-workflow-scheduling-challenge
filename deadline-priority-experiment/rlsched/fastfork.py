"""Clone mutable benchmark state without copying the fixed workflow."""
from benchmark.core import EventDrivenEnv


def fast_fork(env):
    clone = EventDrivenEnv.__new__(EventDrivenEnv)
    clone.w = env.w
    clone.time = env.time
    clone.done = env.done
    for name in ("scheduled", "completed", "available", "busy", "placement", "start", "finish"):
        setattr(clone, name, getattr(env, name).copy())
    clone.decisions = [decision.copy() for decision in env.decisions]
    return clone
