import unittest

import numpy as np
from benchmark.core import EventDrivenEnv, Workflow
from .joint53 import score
from .policy import PRIOR, Policy, START
from .verify_cycle import paired_stats, METRICS


class TestCycle(unittest.TestCase):
    def setUp(self):
        stem = PRIOR.parent / "development/data/dev_300_47001"
        self.policy = Policy(Workflow(stem.with_suffix(".json"), stem.with_suffix(".csv")))

    def test_common_candidates_and_cost_control(self):
        p = self.policy

        def check(env, state, base, full, weights, release, spill):
            args = p, START, env, state, full, weights, spill
            baseline, _, _ = score(*args, "full")
            cost, _, _ = score(*args, "h16")
            joint, cash, data = score(*args, "joint")
            np.testing.assert_array_equal(baseline, full)
            np.testing.assert_allclose(cash, cost, rtol=0, atol=1e-12)
            self.assertEqual(len(data), len(state["candidates"]))
            self.assertTrue(all(x["steps"] == 17 and x["late"] >= 0 for x in data))
            self.assertTrue(np.all(joint <= cash))
            self.assertEqual(env.observe(), state)
            return joint

        env = EventDrivenEnv(p.w)
        p.continue_from(env, START, "full", rescore=check, max_steps=1)
        self.assertEqual(len(env.decisions), 1)

    def test_last_assignment_handles_early_end(self):
        p = self.policy
        env = EventDrivenEnv(p.w)
        p.continue_from(env, START, "full", max_steps=p.n-1)

        def check(env, state, base, full, weights, release, spill):
            scores, _, data = score(p, START, env, state, full, weights, spill, "joint")
            for f, pair in zip(data, state["candidates"], strict=True):
                self.assertEqual((f["steps"], f["unresolved"]), (1, 0))
                self.assertAlmostEqual(f["late"], pair["immediate_tardiness_s"])
            return scores

        p.continue_from(env, START, "full", rescore=check)
        self.assertTrue(env.done)

    def test_non_regression_is_conjunctive(self):
        base = dict.fromkeys(METRICS, 1.)
        base["sla_tardiness_s"] = 0.
        good = dict(base, cost_cents=.9)
        bad = dict(good, sla_tardiness_s=.01)
        stats = paired_stats([(base, good), (base, bad), (base, base)])
        self.assertEqual(stats["joint_wins"], 1)
        self.assertIsNone(stats["sla_tardiness_s"]["mean_pct"])
        self.assertEqual(stats["sla_tardiness_s"]["losses"], 1)
