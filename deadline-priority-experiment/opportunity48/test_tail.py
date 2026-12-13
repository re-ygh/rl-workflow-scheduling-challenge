import gzip
import json
import unittest

import numpy as np

from .policy import ROOT, METRICS
from .tail54 import bonus_scores
from .cycle_report import read


class TestTail(unittest.TestCase):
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
