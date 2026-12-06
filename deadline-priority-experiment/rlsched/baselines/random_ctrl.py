"""Uniform random feasible-pair control."""
from random import Random

from benchmark.core import EventDrivenEnv


def run(workflow, seed):
    generator = Random(seed)
    env = EventDrivenEnv(workflow)
    state = env.observe()
    while not env.done:
        pair = generator.choice(state["candidates"])
        state = env.step(pair["task_id"], pair["vm_id"])
    return env
