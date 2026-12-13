import gzip, io, json, unittest
import numpy as np
from benchmark.core import Workflow, EventDrivenEnv
from .policy import Policy, PRIOR, START, train, ARMS
from rlsched.fastfork import fast_fork

class TestOpportunity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base=PRIOR.parent/"development/data/dev_300_47001"
        cls.w=Workflow(base.with_suffix(".json"),base.with_suffix(".csv"))

    def test_decisions(self):
        for arm in ARMS:
            log=io.StringIO()
            final,n,_=Policy(self.w).run(START,arm,log)
            sim=EventDrivenEnv(self.w)
            states=[]
            for row in map(json.loads,log.getvalue().splitlines()):
                s=sim.observe()
                self.assertEqual(row["ready"],s["ready_tasks"])
                self.assertEqual(row["free"],s["free_vms"])
                self.assertEqual(row["count"],len(s["candidates"]))
                self.assertEqual(len(row["scores"]),row["count"])
                self.assertAlmostEqual(sum(row["weights"]),1.)
                states.append(row["weights"])
                if arm in ("no_central","no_future"):
                    self.assertFalse(any(row["spill"]))
                if arm=="no_future":
                    self.assertFalse(any(row["release"]))
                if arm=="fixed_weights":
                    self.assertEqual(row["weights"],[.25]*4)
                p=s["candidates"][np.argmax(row["scores"])]
                self.assertEqual(row["chosen"],[p["task_id"],p["vm_id"]])
                for k,estimate,actual in row["probes"]:
                    if actual is not None:
                        self.assertLessEqual(estimate,actual+1e-8)
                sim.step(*row["chosen"])
            if arm!="fixed_weights":
                self.assertTrue(np.all(np.ptp(states,axis=0)>0.01))
            self.assertEqual(sim.result(),final.result())

    def test_clone_isolation(self):
        env=EventDrivenEnv(self.w)
        state=env.observe()
        p=state["candidates"][0]
        a,b=env.fork(),fast_fork(env)
        self.assertEqual(a.step(p["task_id"],p["vm_id"]),b.step(p["task_id"],p["vm_id"]))
        self.assertEqual(env.observe(),state)

    def test_resume_preserves_actor_feedback_and_suffix(self):
        policy = Policy(self.w)
        log = io.StringIO()
        original, _, _ = policy.run(START, "full", log)
        prefix = EventDrivenEnv(self.w)
        split = 73
        for action in original.decisions[:split]:
            prefix.step(action["task_id"], action["vm_id"])
        resumed_log = io.StringIO()
        resumed, _, _ = policy.continue_from(prefix.fork(), START, "full", resumed_log)
        self.assertEqual(len(prefix.decisions), split)
        self.assertEqual(resumed.decisions, original.decisions)
        expected = log.getvalue().splitlines()[split:]
        for left, right in zip(expected, resumed_log.getvalue().splitlines(), strict=True):
            before, after = json.loads(left), json.loads(right)
            self.assertEqual(before["weights"], after["weights"])
            self.assertEqual(before["scores"], after["scores"])

    def test_reproducibility(self):
        p=Policy(self.w)
        scale=np.array([1e5,1e8,1e6,1e5])
        x,ledger=train(p,42,"full",scale,3)
        y,again=train(p,42,"full",scale,3)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(ledger,again)
        self.assertEqual(p.run(x,"full")[0].result()["energy_j"],min(ledger,key=lambda a:a["loss"])["energy_j"])

if __name__=="__main__":
    unittest.main()
