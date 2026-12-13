"""Regression tests for the forecast, learning rule, and end-to-end scheduling."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_interval_reward_charges_blocked_tasks_and_final_interval(self):
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            instance = directory / "two_tasks.json"
            instance.write_text(json.dumps({
                "scenario": "test",
                "tasks": [{"task_id": "A", "mi": 3}, {"task_id": "B", "mi": 4}],
                "edges": [{"src": "A", "dst": "B", "data_kb": 0}],
                "vms": [{"vm_id": "vm", "layer": "local", "mips": 1,
                         "p_active_w": 2, "p_idle_w": 1, "price_cent_per_s": 1}],
                "net_profile": {"bw_mbps": {"local->local": 1}},
            }), encoding="utf-8")
            deadlines = directory / "two_tasks.csv"
            deadlines.write_text("task_id,deadline_s\nA,2\nB,1\n", encoding="utf-8")
            workflow = Workflow(instance, deadlines)
            env, features = EventDrivenEnv(workflow), Features(workflow)
            results = []
            for mode in ("assignment", "interval"):
                actor = Actor(42, "full")
                with patch.object(actor, "learn") as learn:
                    metrics, _ = episode(env, features, actor, training=True, tardiness_reward=mode)
                results.append((metrics, env.decisions, np.array(learn.call_args.args[0])))

            baseline, interval = results
            self.assertEqual(baseline[:2], interval[:2])
            schedule = directory / "schedule.csv"
            env.write_schedule(schedule)
            self.assertEqual(replay_schedule(instance, deadlines, schedule)["sla_tardiness_s"], 7)
            # [0, 3] charges A for 1 s and blocked B for 2 s. [3, 7] charges B for 4 s.
            # For the same schedule the assignment-based charges are [1, 6].
            np.testing.assert_allclose((interval[2] - baseline[2]) * (-4 * features.scales[3]), [2, -2])
            self.assertEqual(features.interval_tardiness(3, 3), 0)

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
