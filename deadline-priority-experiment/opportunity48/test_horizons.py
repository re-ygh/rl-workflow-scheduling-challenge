import unittest

import numpy as np

from benchmark.core import Workflow, EventDrivenEnv
from .analyze_horizons import compare
from .fork_ranking import rival_forecasts
from .horizons import HORIZONS, evaluate, lookahead
from .policy import Policy, START, PRIOR, METRICS


class TestHorizons(unittest.TestCase):
    def setUp(self):
        stem = PRIOR.parent / "development/data/dev_300_47001"
        self.w = Workflow(stem.with_suffix(".json"), stem.with_suffix(".csv"))
        self.policy = Policy(self.w)

    def test_bounded_fork_matches_full_prefix(self):
        env = EventDrivenEnv(self.w)
        state = env.observe()
        rivals = rival_forecasts(self.policy, env, state)
        for index in (0, len(rivals) // 2, len(rivals) - 1):
            pair = state["candidates"][index]
            rival, best, _ = rivals[index]
            actual = env.fork()
            actual.step(pair["task_id"], pair["vm_id"])
            self.policy.continue_from(actual, START, "full")
            depth = next(i for i, d in enumerate(actual.decisions) if d["task_id"] == rival)
            for limit in (0, 4, 8, 16, depth):
                calls, vm, _ = lookahead(self.policy, START, env, pair, rival, best, limit)
                self.assertEqual(calls, min(limit, depth) + 1)
                self.assertEqual(vm, actual.placement[rival] if depth <= limit else None)
            self.assertEqual(env.observe(), state)
            self.assertEqual(env.decisions, [])

    def test_no_leakage_from_longer_horizon(self):
        def check(env, state, *args):
            shared = evaluate(self.policy, START, env, state, *args, tuple(HORIZONS))
            for a in HORIZONS:
                alone = evaluate(self.policy, START, env, state, *args, (a,))
                self.assertEqual(shared["scores"][a], alone["scores"][a])
                self.assertEqual(shared["forecasts"][a], alone["forecasts"][a])
            return np.array(shared["scores"]["full"])

        env = EventDrivenEnv(self.w)
        self.policy.continue_from(env, START, "full", rescore=check, max_steps=2)
        self.assertEqual(len(env.decisions), 2)

    def test_terminal_and_zero_denominator(self):
        self.assertEqual(lookahead(self.policy, START, None, None, None, None, 4), (0, None, None))
        zero, one = (dict.fromkeys(METRICS, v) for v in (0, 1))
        result = compare([(zero, one), (one, zero)])
        for key in METRICS:
            self.assertEqual(result[key]["pct_n"], 1)
            self.assertEqual(result[key]["wins"], 1)
            self.assertEqual(result[key]["losses"], 1)
