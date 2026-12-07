"""Train or reload one seed with the experiment's frozen actor-critic protocol."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from benchmark import EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines import mineft
from scheduler import METRICS
from .features import Features, pair_ids
from .model import ActorCritic

VARIANTS = ("full", "no_future", "fixed_weights", "no_central", "untrained")
SETUP = {"episodes": 20, "width": 32, "batch": 64, "lr": 0.002, "gamma": 0.98,
         "probe_every": 32, "probe_horizon": 3, "deadline_penalty": 0.1}


@dataclass
class Sample:
    pairs: np.ndarray
    context: np.ndarray
    action: int
    reward: np.ndarray
    teacher: int
    probes: list = field(default_factory=list)


def packed(model, rows):
    maximum = max(len(row.pairs) for row in rows)
    inputs = np.zeros((len(rows), maximum, rows[0].pairs.shape[1]), dtype=np.float32)
    valid = np.zeros((len(rows), maximum), dtype=bool)
    for i, row in enumerate(rows):
        inputs[i, :len(row.pairs)] = row.pairs
        valid[i, :len(row.pairs)] = True
    return model(torch.from_numpy(inputs), torch.from_numpy(np.stack([row.context for row in rows])),
                 torch.from_numpy(valid))


def json_line(stream, data):
    stream.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Fit:
    def __init__(self, workflow, config, seed, variant):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.probe_rng = np.random.default_rng(seed + 500003)
        self.features = Features(workflow)
        self.model = ActorCritic(config["width"], variant)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["lr"])
        self.budget = Counter()
        self.reference = None
        self.scales = None

    def reference_rollout(self, imitate):
        rows = []
        feedback = np.zeros(4)
        previous = None
        scale = np.maximum(self.features.scales, 1e-9)
        self.features.reset()

        def collect(env, state, action):
            nonlocal feedback, previous
            if previous is not None:
                timestamp, increment = previous
                increment[3] = self.features.interval_tardiness(timestamp, env.time)
                feedback = np.tanh(increment / scale)
            pairs, tasks, vms, finishes, inputs, context = self.features.observation(state, feedback)
            row = Sample(inputs, context, action, np.zeros(4), action)
            if imitate:
                rows.append(row)
            delta = self.features.update(tasks[action], vms[action], finishes[action])
            previous = (env.time, delta)

        reference = mineft.run(self.features.w, collect)
        self.reference = reference.result()
        self.scales = np.maximum([self.reference[k] / self.features.n for k in METRICS], scale)
        self.budget["reference_episodes"] = 1
        self.budget["reference_steps"] = len(reference.scheduled)
        if imitate:
            self.budget["imitation_episodes"] = 1
            self.budget["imitation_steps"] = len(rows)
            for batch in self.batches(rows):
                logits, _, _, _ = packed(self.model, batch)
                self.update(F.cross_entropy(logits, torch.tensor([r.teacher for r in batch])))

    def batches(self, rows):
        order = self.rng.permutation(len(rows))
        for start in range(0, len(rows), self.config["batch"]):
            yield [rows[i] for i in order[start:start + self.config["batch"]]]

    def update(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3)
        self.optimizer.step()
        self.budget["gradient_updates"] += 1

    def update_episode(self, rows):
        returns = np.zeros((len(rows), 4), dtype=np.float32)
        running = np.zeros(4)
        gamma = self.config["gamma"]
        for i in range(len(rows) - 1, -1, -1):
            running = rows[i].reward + gamma * running
            returns[i] = (1 - gamma) * running
        returns = {id(row): torch.from_numpy(value) for row, value in zip(rows, returns)}
        for batch in self.batches(rows):
            logits, values, forecast, weights = packed(self.model, batch)
            target = torch.stack([returns[id(row)] for row in batch])
            advantages = (target - values).detach()
            # The fixed mean of the four physical advantages trains the policy.
            # The preference network receives gradients through learned logits
            # and cannot change the measured reward itself.
            advantage = advantages.mean(dim=-1).clamp(-5, 5)
            log_probability = logits.log_softmax(-1)
            location = torch.arange(len(batch))
            chosen = torch.tensor([row.action for row in batch])
            teacher = torch.tensor([row.teacher for row in batch])
            actor = -(advantage * log_probability[location, chosen]).mean()
            imitation = -log_probability[location, teacher].mean()
            critic = F.smooth_l1_loss(values, target)
            auxiliary = logits.new_tensor(0.0)
            if self.model.variant != "no_future":
                indices = [(i, option, value, mask) for i, row in enumerate(batch)
                           for option, value, mask in row.probes]
                if indices:
                    state, options, targets, masks = zip(*indices)
                    active = torch.from_numpy(np.stack(masks))
                    predicted = forecast[list(state), list(options)][active]
                    observed = torch.from_numpy(np.stack(targets))[active]
                    auxiliary = F.smooth_l1_loss(predicted, observed)
            balance = (weights.mean(0) - 0.25).square().mean()
            self.update(actor + critic + self.config["imitation_loss"] * imitation + 0.3 * auxiliary + 0.02 * balance)

    def probes(self, env, state, rows, predictions, choice, episode, log, training):
        at = len(env.scheduled)
        if at % self.config["probe_every"]:
            return
        count = len(state["candidates"])
        options = [choice, int(self.probe_rng.integers(count))]
        held_out = (at // self.config["probe_every"] + episode) % 5 == 0
        scale = self.features.time_scale
        for option in dict.fromkeys(options):
            target, mask = self.features.future_targets(env, state, option, self.config["probe_horizon"], self.budget)
            prediction = (None if self.model.variant in ("no_future", "untrained") else
                          np.expm1(np.clip(predictions[option].numpy(), 0, 15)) * scale)
            if log:
                json_line(log, {"episode": episode, "decision": at, "pair": pair_ids(state["candidates"][option]),
                                "fitted": training and not held_out and self.model.variant != "no_future",
                                "valid_targets": mask.tolist(), "target": target.tolist(),
                                "prediction": None if prediction is None else prediction.tolist(),
                                "absolute_error": (None if prediction is None else
                                                   [float(x) if ok else None
                                                    for x, ok in zip(abs(prediction - target), mask)])})
            if training and not held_out:
                rows.probes.append((option, np.log1p(target / scale).astype(np.float32), mask))

    @torch.no_grad()
    def episode(self, number, trace=None, probes=None):
        learning = number > 0
        env = EventDrivenEnv(self.features.w)
        state = env.observe()
        self.features.reset()
        feedback = np.zeros(4)
        rows = []
        score_times = []
        while not env.done:
            start = perf_counter()
            candidates, tasks, machines, finishes, inputs, context = self.features.observation(state, feedback)
            count = len(candidates)
            row = Sample(inputs, context, 0, np.zeros(4), mineft.choose(candidates) if learning else 0)
            scores, _, forecast, weights = packed(self.model, [row])
            scores, forecast, weights = scores[0], forecast[0], weights[0]
            assert count == len(scores) == len(state["ready_tasks"]) * len(state["free_vms"])
            score_times.append(perf_counter() - start)
            if learning:
                probability = scores.softmax(0).numpy().astype(np.float64)
                action = int(self.rng.choice(count, p=probability / probability.sum()))
            else:
                action = int(scores.argmax())
            row.action = action
            if learning or probes:
                self.probes(env, state, row, forecast, action, number, probes, learning)
            if trace:
                values = (np.full((count, 3), None) if self.model.variant in ("no_future", "untrained") else
                          np.expm1(np.clip(forecast.numpy(), 0, 15)) * self.features.time_scale)
                json_line(trace, {"decision_idx": len(env.scheduled), "event_time": env.time,
                                  "n_ready": len(state["ready_tasks"]), "n_free": len(state["free_vms"]),
                                  "n_feasible": count, "n_scored": len(scores), "action_mask_count": 0,
                                  "selected": pair_ids(candidates[action]), "weights": weights.tolist(),
                                  "scores": [[*pair_ids(pair), float(score), *projected.tolist()]
                                             for pair, score, projected in zip(candidates, scores, values)]})
            now = env.time
            increment = self.features.update(tasks[action], machines[action], finishes[action])
            state = env.step(*pair_ids(candidates[action]))
            end = self.features.max_finish if env.done else env.time
            increment[3] = self.features.interval_tardiness(now, end)
            feedback = np.tanh(increment / self.features.scales)
            if learning:
                urgency = max(0.0, finishes[action] - self.features.effective_due[tasks[action]])
                increment[3] += self.config["deadline_penalty"] * urgency
                self.budget["real_training_steps"] += 1
                row.reward = -np.arcsinh(increment / self.scales).astype(np.float32)
                rows.append(row)
        return env, rows, score_times


def fit_run(instance, deadlines, seed, config, variant, output, checkpoint=None):
    """Only final independent replay determines the published run metrics."""
    workflow = Workflow(instance, deadlines)
    stem = f"{instance.stem}__seed{seed}"
    for directory in ("schedules", "traces", "probes", "models", "records", "training"):
        (output / directory).mkdir(exist_ok=True, parents=True)
    evidence = {k: digest(v) for k, v in (("instance_sha256", instance), ("deadlines_sha256", deadlines))}
    evidence.update(seed=seed, variant=variant, config=config)
    start = perf_counter()
    learner = Fit(workflow, config, seed, variant)
    learner.reference_rollout(imitate=checkpoint is None and variant != "untrained")
    with ExitStack() as stack:
        training = stack.enter_context(gzip.open(output / "training" / f"{stem}.jsonl.gz", "wt", encoding="utf-8"))
        probes = stack.enter_context(gzip.open(output / "probes" / f"{stem}.jsonl.gz", "wt", encoding="utf-8"))
        if checkpoint is None and variant != "untrained":
            for number in range(1, config["episodes"] + 1):
                env, rows, _ = learner.episode(number, probes=probes)
                learner.update_episode(rows)
                learner.budget["rl_episodes"] += 1
                json_line(training, {"episode": number, **env.result(), **dict(learner.budget)})
        if checkpoint is not None:
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if saved["inputs"] != evidence:
                raise ValueError("Checkpoint metadata differs from the requested evaluation")
            learner.model.load_state_dict(saved["model"])
        else:
            torch.save({"inputs": evidence, "model": learner.model.state_dict()}, output / "models" / f"{stem}.pt")
        training_seconds = perf_counter() - start
        start = perf_counter()
        train_fork_episodes = learner.budget["fork_episodes"]
        train_fork_steps = learner.budget["fork_steps"]
        with gzip.open(output / "traces" / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as trace:
            env, _, latencies = learner.episode(0, trace, probes)
        inference_seconds = perf_counter() - start
    schedule = output / "schedules" / f"{stem}.csv"
    pending = schedule.with_suffix(".pending")
    env.write_schedule(pending)
    result = replay_schedule(instance, deadlines, pending)
    if env.result() != result:
        raise ValueError("Simulator and replay disagree")
    pending.replace(schedule)
    record = {"instance": instance.stem, **result, **evidence, "budget": dict(learner.budget),
              "train_fork_episodes": train_fork_episodes, "train_fork_steps": train_fork_steps,
              "eval_probe_episodes": learner.budget["fork_episodes"] - train_fork_episodes,
              "eval_probe_steps": learner.budget["fork_steps"] - train_fork_steps,
              "training_s": training_seconds, "evaluation_with_diagnostics_s": inference_seconds,
              "score_ms_mean": float(1000 * np.mean(latencies)),
              "score_ms_p95": float(1000 * np.quantile(latencies, 0.95)),
              "model_parameters": sum(p.numel() for p in learner.model.parameters()),
              "schedule_sha256": digest(schedule)}
    final = output / "records" / f"{stem}.json"
    temporary = final.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(final)
    return record
