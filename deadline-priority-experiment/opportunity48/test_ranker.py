import unittest
import json
import numpy as np

from .learn56 import fit, features, probability
from .policy import ROOT


class TestRanker(unittest.TestCase):
    def test_refit_has_no_evaluation_input(self):
        model = fit()
        for source in model["sources"]:
            self.assertTrue(source.startswith(("docs/experiments/54-", "docs/experiments/55-")))
        frozen = json.loads((ROOT / "docs/experiments/56-learned-tail/results/ranker.json").read_text())
        np.testing.assert_allclose(model["beta"], frozen["beta"], atol=1e-12)
        self.assertEqual(model["tuning"], frozen["tuning"])

    def test_zero_tardiness_and_equal_options(self):
        x = features(np.array([[10., 20., 5., 0.], [10., 20., 5., 0.]]), 0)
        self.assertTrue(np.all(np.isfinite(x)))
        np.testing.assert_array_equal(x[0], x[1])
        scores = probability(np.array([-1000., 1000.]))
        self.assertTrue(np.all((0 <= scores) & (scores <= 1)))
