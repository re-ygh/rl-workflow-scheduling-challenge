"""Bounded paired rollouts with independent mutable simulator state."""
import numpy as np

from .fastfork import fast_fork


def key(pair):
    return pair["task_id"], pair["vm_id"]


def targets(env, state, selected, memory, previous, partial, features,
            guide, budget, horizon, relative):
    def trace(index):
        memory_state = [memory, previous]
        branch = fast_fork(env)
        budget["fork_calls"] += 1
        pair = state["candidates"][index]
        task, machine = key(pair)
        descendants = set(features.w.children[task])
        frontier = list(descendants)
        for descendant in frontier:
            for child in features.w.children[descendant]:
                if child not in descendants:
                    descendants.add(child)
                    frontier.append(child)
        release, data = features.child_release(branch, task, features.w.vindex[machine], pair["eft_s"])
        release_delay = min(data or release or [branch.time]) - branch.time
        remaining = features.critical[features.w.tindex[task]] - (
            features.w.tasks[features.w.tindex[task]].mi / max(vm.mips for vm in features.w.vms)
        )
        critical_finish = pair["eft_s"] - branch.time + remaining
        outcome = partial + features.increment(partial, pair)
        after_first = outcome.copy()
        following = branch.step(task, machine)
        budget["fork_steps"] += 1
        original_opportunities = {key(c) for c in state["candidates"] if c["task_id"] != task}
        lost = len(original_opportunities - {key(c) for c in following["candidates"]})
        for _ in range(horizon):
            if branch.done:
                break
            choice, memory_next, previous_next = guide(branch, following, outcome, memory_state[0], memory_state[1])
            memory_state[:] = memory_next, previous_next
            continuation = following["candidates"][choice]
            outcome += features.increment(outcome, continuation)
            following = branch.step(*key(continuation))
            budget["fork_steps"] += 1
        tardiness = sum(max(0.0, branch.finish[d] - features.w.deadlines[d])
                        for d in descendants if d in branch.scheduled and d not in env.scheduled)
        m, _, _, late = features.scales
        return np.r_[release_delay / m, critical_finish / m, (outcome[0] - partial[0]) / m,
                     lost / max(1, len(original_opportunities)), tardiness / late,
                     (outcome - after_first) / features.scales]

    values = {}
    for index in dict.fromkeys(selected):
        values[index] = trace(index)
    if relative and len(values) > 1:
        ordered = list(values)
        anchor = values[ordered[0]]
        values = {i: value - (values[ordered[1]] if i == ordered[0] else anchor)
                  for i, value in values.items()}
    return {i: np.clip(v, -10, 10).astype(np.float32) for i, v in values.items()}
