import gzip
import json
import unittest

import numpy as np

from .policy import ROOT, METRICS
from .tail54 import bonus_scores
from .soft55 import advantages
from .policy import Policy, PRIOR, START
from benchmark.core import Workflow
from .cycle_report import read


class TestTail(unittest.TestCase):
    def test_soft_advantages_are_anchored_and_weighted(self):
        stem = PRIOR.parent / "development/data/dev_300_47001"
        policy = Policy(Workflow(stem.with_suffix(".json"), stem.with_suffix(".csv")))
        data = [{"terminal": [100., 100., 100., 10.]}, {"terminal": [90., 110., 95., 9.]}]
        full = np.array([1., -1.])
        first = advantages(policy, START, np.array([.25]*4), full, data)
        second = advantages(policy, START, np.array([.1, .2, .5, .2]), full, data)
        np.testing.assert_array_equal(first[0], np.zeros(4))
        np.testing.assert_array_equal(np.sign(first[1]), [1, -1, 1, 1])
        self.assertAlmostEqual(2 * first[1, 2], second[1, 2])

    def test_dominated_candidates_cannot_win(self):
        actor = np.array([-100., 1., 0.])
        outcomes = np.array([[1., 1., 2., 1.], [1., 1., 3., 1.], [1., 1., 1., 2.]])
        cash, safe = bonus_scores(actor, [.25]*4, outcomes)
        self.assertEqual(safe.argmax(), 0)
        self.assertEqual(cash.argmax(), 2)
        outcomes[0, 1] += 1
        _, safe = bonus_scores(actor, [.25]*4, outcomes)
        self.assertEqual(safe.argmax(), 1)

    def test_exact_chain(self):
        folder = ROOT / "docs/experiments/54-tail/results"
        for run in read(folder / "runs.csv"):
            if run["arm"] != "safe":
                continue
            with gzip.open(folder / "paths" / (run["seed"] + "-safe.jsonl.gz"), "rt") as f:
                last = None
                for row in map(json.loads, f):
                    if not any(row["rollout"]):
                        self.assertEqual(row["pick"], row["base_pick"])
                        continue
                    forecasts = row["predictions"]
                    reference = forecasts[row["base_pick"]]["terminal"]
                    if last is not None:
                        self.assertEqual(reference, last)
                    last = forecasts[row["pick"]]["terminal"]
                    self.assertTrue(all(x <= y for x, y in zip(last, reference)))
                    if row["pick"] != row["base_pick"]:
                        self.assertLess(last[2], reference[2])
                self.assertEqual(last, [float(run[key]) for key in METRICS])
