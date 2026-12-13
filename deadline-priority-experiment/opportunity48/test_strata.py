import unittest
from .strata59 import signed_rank, holm


class TestStats(unittest.TestCase):
    def test_exact_nulls(self):
        self.assertEqual(signed_rank([0., 0.])["p"], 1.)
        self.assertEqual(signed_rank([1., 1., -1., -1.])["p"], 1.)
        self.assertEqual(signed_rank([0.] + [1.]*5)["p"], .0625)
        self.assertEqual(signed_rank([0.] + [-1.]*5)["p"], .0625)
        self.assertEqual(signed_rank([1., -1., 2.])["w_plus"], 4.5)

    def test_holm_order(self):
        cases = {i: signed_rank([1.]*n) for i, n in enumerate([5, 33, 33, 22])}
        holm(cases)
        self.assertEqual(cases[1]["holm"], cases[2]["holm"])
        self.assertEqual(cases[0]["holm"], .0625)
        self.assertFalse(cases[0]["positive"])
