"""Deterministic minimum-EFT reference, used for normalization and imitation."""
from benchmark.core import EventDrivenEnv


def choose(candidates):
    return min(range(len(candidates)), key=lambda index: (
        candidates[index]["eft_s"], candidates[index]["task_id"], candidates[index]["vm_id"],
    ))


def run(workflow, save=None):
    env = EventDrivenEnv(workflow)
    state = env.observe()
    while not env.done:
        index = choose(state["candidates"])
        if save is not None:
            save(env, state, index)
        candidate = state["candidates"][index]
        state = env.step(candidate["task_id"], candidate["vm_id"])
    return env
