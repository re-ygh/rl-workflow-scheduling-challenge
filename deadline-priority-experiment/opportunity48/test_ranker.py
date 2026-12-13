import unittest
import json
import numpy as np

from .learn56 import fit, features, probability
from .asym57 import separate, fit as fit_asymmetric
from .risk58 import classify, transform, fit as fit_risk
from .policy import ROOT


class TestRanker(unittest.TestCase):
    def test_risk_heads_independent(self):
        model = fit_risk()
        frozen = json.loads((ROOT / "docs/experiments/58-separate-risks/results/ranker.json").read_text())
        np.testing.assert_allclose(model["beta"], frozen["beta"], atol=1e-12)
        self.assertEqual(model["tuning"], frozen["tuning"])
        terminal = np.array([[12., 9., 8., 0.], [12., 9., 7., 0.], [12., 9., 7., .01]])
        heads = classify(transform(terminal, 0), model["beta"])
        np.testing.assert_array_equal(heads[1, :3], heads[2, :3])
        self.assertGreater(heads[1, 3], heads[2, 3])
        self.assertGreater(heads[1].min(), heads[2].min())
        self.assertGreater(heads[1, 2], heads[0, 2])

    def test_split_preserves_sign_and_zero(self):
        outcomes = np.array([[1., 1., 1., 0.], [1.000001, .999999, 1., 0.]])
        x = separate(features(outcomes, 0))
        np.testing.assert_array_equal(x[0, 1:], np.zeros(32))
        self.assertTrue((x >= 0.).all() and (x <= 1.).all())
        self.assertGreater(x[1, 29], .7)
        self.assertGreater(x[1, 14], .7)
        self.assertEqual(x[1, 13], 0.)

    def test_frozen_asymmetric(self):
        model = fit_asymmetric()
        stored = json.loads((ROOT / "docs/experiments/57-asymmetric/results/ranker.json").read_text())
        np.testing.assert_allclose(model["beta"], stored["beta"], atol=1e-12)
        self.assertEqual(model["tuning"], stored["tuning"])
        self.assertEqual(model["tuning"][0]["alpha"], 0.)
        self.assertEqual(model["tuning"][0]["objective"], 0)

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
