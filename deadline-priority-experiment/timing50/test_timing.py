import unittest
from pathlib import Path
from benchmark.core import Workflow
from opportunity48.policy import Policy, START
from .core import charges, discounted

class Identity(unittest.TestCase):
    def test_undiscounted_sums_match_simulator(self):
        n = "Montage_1000"
        w = Workflow(Path("data") / (n + ".json"), Path("deadlines") / (n + ".csv"))
        env, _, _ = Policy(w).run(START, "full")
        total = env.result()["sla_tardiness_s"]
        for mode in ("assignment", "interval"):
            self.assertAlmostEqual(discounted(charges(env, mode), 1.0), total, delta=1e-6 * max(1, total))

if __name__ == "__main__":
    unittest.main()
