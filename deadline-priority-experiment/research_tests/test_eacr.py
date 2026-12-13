import unittest
from pathlib import Path
from random import Random

import torch

from analysis.integrity import verify
from benchmark.core import EventDrivenEnv, Workflow
from rlsched.fastfork import fast_fork
from rlsched.model import Policy


class EACRTests(unittest.TestCase):
    def test_release(self):
        self.assertGreaterEqual(verify(), 71)

    def test_forks(self):
        rng = Random(409)
        paths = sorted(Path("data").glob("*.json"))[:3]
        self.assertEqual(len(paths), 3)
        for path in paths:
            workflow = Workflow(path, Path("deadlines") / f"{path.stem}.csv")
            for _ in range(20):
                live = EventDrivenEnv(workflow)
                state = live.observe()
                for _ in range(rng.randrange(1, 14)):
                    candidate = rng.choice(state["candidates"])
                    state = live.step(candidate["task_id"], candidate["vm_id"])
                clone = fast_fork(live)
                reference = live.fork()
                self.assertIs(clone.w, live.w)
                self.assertIsNot(clone.decisions[0], live.decisions[0])
                for _ in range(10):
                    candidate = rng.choice(state["candidates"])
                    action = candidate["task_id"], candidate["vm_id"]
                    state = reference.step(*action)
                    self.assertEqual(state, clone.step(*action))
                self.assertEqual(clone.decisions, reference.decisions)
                self.assertEqual(live.observe()["scheduled_count"] + 10, len(clone.scheduled))
            # Compare exact terminal metrics on each topology, too.
            while not reference.done:
                candidate = rng.choice(state["candidates"])
                action = candidate["task_id"], candidate["vm_id"]
                state = reference.step(*action)
                clone.step(*action)
            self.assertEqual(reference.result(), clone.result())

    def test_full_coverage_at_scale(self):
        torch.set_num_threads(1)
        model = Policy(44, 8, 8, 18)
        for count in (1, 7, 350, 3000):
            with torch.no_grad():
                output = model(torch.zeros((1, count, 44)), torch.zeros((1, count), dtype=torch.long),
                               torch.zeros((1, count), dtype=torch.long), torch.zeros((1, count), dtype=torch.bool),
                               torch.zeros((1, 64)), torch.zeros((1, 8)), torch.zeros((1, 18)),
                               torch.zeros((1, 64)), torch.zeros((1, 5)))
            self.assertEqual(tuple(output["scores"].shape), (1, count))
            self.assertEqual(tuple(output["mean"].shape), (1, count, 9))
            self.assertTrue(output["scores"].isfinite().all())

    def test_contrast_uses_physical_alternatives_and_handles_singletons(self):
        model = Policy(44, 8, 8, 18, width=64, inducing=8, contrast=True)
        for parameter in model.parameters():
            with torch.no_grad():
                parameter.zero_()
        features = torch.zeros((2, 3, 44))
        features[:, :, -7] = torch.tensor([2., 4., 9.])
        padding = torch.tensor([[False, False, False], [False, True, True]])
        output = model(features, torch.zeros((2, 3), dtype=torch.long),
                       torch.zeros((2, 3), dtype=torch.long), padding, torch.zeros((1, 64)),
                       torch.zeros((1, 8)), torch.zeros((2, 18)), torch.zeros((2, 64)),
                       torch.zeros((2, 5)))
        torch.testing.assert_close(output["mean"][0, :, 0], torch.tensor([-2., 2., 7.]))
        self.assertEqual(float(output["mean"][1, 0, 0].detach()), 0)
        self.assertTrue(output["scores"][1, 1:].isneginf().all())


if __name__ == "__main__":
    unittest.main()
