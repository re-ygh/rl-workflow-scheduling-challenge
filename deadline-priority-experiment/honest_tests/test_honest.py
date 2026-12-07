"""Regression tests for the experiment's causal actions and replay."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from benchmark import EventDrivenEnv, Workflow
from honest_rl.features import Features, pair_ids
from honest_rl.model import ActorCritic
from honest_rl.training import SETUP, fit_run
from rlsched.baselines import mineft
from run import develop


class HonestRLTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.instance, self.deadlines = develop(self.root, 18, 84601, 1.0)

    def test_branch_labels_agree_with_public_fork_and_keep_live_state(self):
        workflow = Workflow(self.instance, self.deadlines)
        env = EventDrivenEnv(workflow)
        state = env.observe()
        features = Features(workflow)
        budget = Counter()
        candidate = state["candidates"][1]
        branch = env.fork()
        following = branch.step(*pair_ids(candidate))
        continuation = following["candidates"][mineft.choose(following["candidates"])]
        branch.step(*pair_ids(continuation))
        values, mask = features.future_targets(env, state, 1, 1, budget)
        self.assertEqual(env.observe(), state)
        self.assertEqual(budget, {"fork_episodes": 1, "fork_steps": 2})
        self.assertTrue(mask[1])
        self.assertAlmostEqual(values[1], max(branch.finish.values()) - env.time)

    def test_preference_and_full_scorer_receive_gradient(self):
        torch.manual_seed(7)
        model = ActorCritic(8, "full")
        scores, _, forecast, weights = model(torch.randn(2, 5, 11), torch.randn(2, 13),
                                            torch.ones(2, 5, dtype=torch.bool))
        self.assertEqual(scores.shape, (2, 5))
        self.assertEqual(forecast.shape, (2, 5, 3))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2)))
        self.assertTrue(torch.any(weights[0] != weights[1]))
        scores[0, 0].backward()
        self.assertTrue(model.preference[0].weight.grad.abs().sum() > 0)

    def test_training_replay_and_checkpoint_determinism(self):
        config = {**SETUP, "width": 8, "episodes": 2, "imitation_loss": 0.25}
        output = self.root / "train"
        record = fit_run(self.instance, self.deadlines, 7, config, "full", output)
        self.assertEqual(record["budget"]["rl_episodes"], 2)
        self.assertGreater(record["budget"]["gradient_updates"], 0)
        self.assertGreater(record["train_fork_steps"], 0)
        checkpoint = next((output / "models").glob("*.pt"))
        reloaded = fit_run(self.instance, self.deadlines, 7, config, "full", self.root / "load", checkpoint)
        self.assertEqual(record["schedule_sha256"], reloaded["schedule_sha256"])


if __name__ == "__main__":
    unittest.main()
