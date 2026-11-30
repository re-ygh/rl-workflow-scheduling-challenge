"""Regression tests for the forecast, learning rule, and end-to-end scheduling."""
import tempfile
import unittest
from pathlib import Path

from run import Actor, EventDrivenEnv, Features, Workflow, develop, episode, np, replay_schedule, softmax


class SchedulerTests(unittest.TestCase):
    def test_counterfactual_projection_respects_occupied_alternative(self):
        with tempfile.TemporaryDirectory() as workspace:
            instance, deadlines = develop(Path(workspace), 30, 7211, 1)
            env = EventDrivenEnv(Workflow(instance, deadlines))
            model = Features(env.w)
            model.reset()
            task = next(i for i, children in enumerate(model.children) if children)
            # Other VMs can remain busy past the candidate finish. The selected
            # machine is reserved only until that parent finishes.
            model.available[:] = 10000
            vms = np.array([0])
            finish = np.array([10.0])
            full = model.forecast_all(np.array([task]), vms, finish, 0.0, "full")
            simple = model.forecast_all(np.array([task]), vms, finish, 0.0, "simple_forecast")
            self.assertGreater(full[0, 2], 0)
            self.assertGreater(full[0, 0], simple[0, 0])

    def test_vectorized_and_independent_forecasts_agree(self):
        with tempfile.TemporaryDirectory() as workspace:
            instance, deadlines = develop(Path(workspace), 30, 7211, 1)
            env = EventDrivenEnv(Workflow(instance, deadlines))
            features = Features(env.w)
            features.reset()
            actor = Actor(7211, "full")
            state = env.observe()
            while not env.done:
                for variant in ("full", "simple_forecast"):
                    pairs, ti, vi, finish, full, _, _ = features.encode(state, variant)
                    manual = np.vstack([
                        features.forecast(int(t), np.array([v]), np.array([f]), state["time_s"], variant, {})[0]
                        for t, v, f in zip(ti, vi, finish)
                    ])
                    np.testing.assert_allclose(full, manual, rtol=1e-12)
                choice = int(actor.rng.integers(len(pairs)))
                features.update(ti[choice], vi[choice], finish[choice])
                pair = pairs[choice]
                state = env.step(pair["task_id"], pair["vm_id"])

    def test_analytic_policy_gradient(self):
        actor = Actor(42, "full")
        features = actor.rng.normal(size=(5, 10))
        context = actor.rng.normal(size=8)
        logits, _, state = actor.score(features, context)
        chosen = 2
        gradients = actor.remember(features, context, softmax(logits), chosen, state)
        h = 1e-5
        for parameter, gradient in zip((actor.heads, actor.gate), gradients):
            for index in np.ndindex(parameter.shape):
                value = parameter[index]
                parameter[index] = value + h
                upper = np.log(softmax(actor.score(features, context)[0])[chosen])
                parameter[index] = value - h
                lower = np.log(softmax(actor.score(features, context)[0])[chosen])
                parameter[index] = value
                self.assertAlmostEqual((upper - lower) / (2 * h), gradient[index], places=7)

    def test_learn_then_replay_deterministically(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            instance, deadlines = develop(directory, 30, 7211, 1)
            w = Workflow(instance, deadlines)
            env, features, model = EventDrivenEnv(w), Features(w), Actor(7211, "full")
            before = model.heads.copy()
            for _ in range(3):
                episode(env, features, model, training=True)
            self.assertFalse(np.array_equal(before, model.heads))
            self.assertEqual(model.updates, 3)
            answer, _ = episode(env, features, model, training=False)
            name = directory / "test.csv"
            env.write_schedule(name)
            prior = name.read_bytes()
            self.assertEqual(answer, replay_schedule(instance, deadlines, name))
            episode(env, features, model, training=False)
            env.write_schedule(name)
            self.assertEqual(prior, name.read_bytes())


if __name__ == "__main__":
    unittest.main()
