import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
import scheduler


class PressureTests(unittest.TestCase):
    def test_gap_modulation_and_reused_controls(self):
        # The command-line modules install their actor into the legacy runner.
        # Scope those assignments so other test cases keep the original runner.
        with patch.multiple(run, Actor=run.Actor, Features=run.Features, VARIANTS=run.VARIANTS,
                            DEFAULT=run.DEFAULT), patch.object(scheduler, "GAMMA", scheduler.GAMMA):
            pressure = importlib.import_module("queue_pressure")
            queue = importlib.import_module("queue_policy")
            with TemporaryDirectory() as tmp:
                instance, deadlines = run.develop(Path(tmp), 60, 8101, 1)
                workflow = run.Workflow(instance, deadlines)
            env = run.EventDrivenEnv(workflow)
            state = env.observe()
            new = pressure.PressureFeatures(workflow)
            old = queue.QueueFeatures(workflow)
            new.reset()
            old.reset()
            for arm in ("no_displacement", "no_forecast"):
                run.np.testing.assert_array_equal(new.encode(state, arm)[5], old.encode(state, arm)[5])
                run.np.testing.assert_array_equal(pressure.PressureActor(42, arm).heads,
                                                  queue.QueueActor(42, arm).heads)
            _, tasks, _, finishes, _, features, _ = new.encode(state, "full")
            _, _, _, _, _, flat, _ = new.encode(state, "flat_gap")
            due = new.effective_due[tasks[::len(state["free_vms"])]]
            minimum = finishes.min()
            for finish, x, unweighted in zip(finishes, features[:, -1], flat[:, -1]):
                fraction = run.np.mean((due > minimum) & (due <= finish))
                gap = run.np.log1p((finish - minimum) / new.time_scale)
                self.assertAlmostEqual(unweighted, gap)
                self.assertAlmostEqual(x, gap * (1 + fraction))

