"""Replay-based multi-objective RL, behavior cloning, and counterfactual supervision."""
from dataclasses import dataclass
import math
import random
from collections import Counter, deque
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from benchmark.core import EventDrivenEnv
from .baselines import mineft
from .features import Features
from .model import Policy
from .rollout import key, targets


@dataclass(frozen=True)
class Decision:
    observation: object
    memory: np.ndarray
    previous: np.ndarray


@dataclass
class Transition:
    decision: Decision
    action: int
    reward: np.ndarray
    noise: np.ndarray
    next_decision: Decision = None
    forecasts: dict = None
    chosen_logits: np.ndarray = None
    behavior_logits: np.ndarray = None
    priority: float = 1.0


def seed_all(seed, threads):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return np.random.default_rng(seed)


class Trainer:
    def __init__(self, workflow, config, seed, variant, forecast_log, matched_updates=None):
        self.config = config
        self.variant = variant
        self.random = seed_all(seed, config["threads"])
        self.budget = Counter()
        self.forecast_log = forecast_log
        self.matched_updates = matched_updates
        reference = mineft.run(workflow)
        self.budget["reference_steps"] = len(reference.decisions)
        self.features = Features(workflow, reference.result(), config.get("contrast", False))
        self.reference_progress = [np.zeros(4)]
        for decision in reference.decisions:
            vm = workflow.vms[workflow.vindex[decision["vm_id"]]]
            task = workflow.tasks[workflow.tindex[decision["task_id"]]]
            duration = task.mi / vm.mips
            pair = dict(eft_s=decision["finish_s"], vm_id=vm.id, execution_s=duration,
                        cost_cents=duration * vm.price_cent_per_s,
                        immediate_tardiness_s=max(0.0, decision["finish_s"] - workflow.deadlines[task.id]))
            previous = self.reference_progress[-1]
            self.reference_progress.append(previous + self.features.increment(previous, pair))
        example = EventDrivenEnv(workflow)
        first = self.decision(example, example.observe(), np.zeros(4), *self.initial_history()).observation
        self.model = Policy(first.pairs.shape[1], self.features.static.shape[1], self.features.vm.shape[1],
                            len(first.summary), config["width"], config["inducing"], variant, config.get("contrast", False), config.get("imitation_scale", 1.0),
                            config.get("direct_preference_state", False), config.get("preference_logit_limit"))
        self.target = Policy(first.pairs.shape[1], self.features.static.shape[1], self.features.vm.shape[1],
                             len(first.summary), config["width"], config["inducing"], variant, config.get("contrast", False), config.get("imitation_scale", 1.0),
                            config.get("direct_preference_state", False), config.get("preference_logit_limit"))
        self.target.load_state_dict(self.model.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        self.preference_optimizer = None
        if config.get("preference_lr"):
            self.preference_optimizer = torch.optim.Adam(
                self.model.preferences.parameters(), lr=config["preference_lr"])
        self.tasks = torch.from_numpy(self.features.static)
        self.edges = torch.from_numpy(self.features.edges)
        self.vm = torch.from_numpy(self.features.vm)
        self.replay = deque(maxlen=config["replay"])
        self.refresh_graph()

    @staticmethod
    def initial_history():
        return np.zeros(64, dtype=np.float32), np.array([0.25] * 4 + [0.5], dtype=np.float32)

    @torch.no_grad()
    def refresh_graph(self):
        self.fixed_graph = self.model.graph(self.tasks, self.edges)
        self.fixed_target_graph = self.target.graph(self.tasks, self.edges)

    def decision(self, env, state, partial, memory, previous):
        reference = self.reference_progress[len(env.scheduled)]
        return Decision(self.features.observe(env, state, partial, reference), memory, previous)

    def batch(self, decisions, noise=None, gradients=False, target=False):
        observations = [decision.observation for decision in decisions]
        width = max(len(item.tasks) for item in observations)
        features = np.zeros((len(observations), width, observations[0].pairs.shape[1]), dtype=np.float32)
        tasks = np.zeros((len(observations), width), dtype=np.int64)
        machines = np.zeros_like(tasks)
        padding = np.ones_like(tasks, dtype=bool)
        for i, item in enumerate(observations):
            count = len(item.tasks)
            features[i, :count] = item.pairs
            tasks[i, :count], machines[i, :count], padding[i, :count] = item.tasks, item.vms, False
        model = self.target if target else self.model
        if target:
            graph = self.fixed_target_graph
        else:
            graph = self.model.graph(self.tasks, self.edges) if gradients else self.fixed_graph
        summaries = np.stack([item.summary for item in observations])
        memory = np.stack([item.memory for item in decisions])
        history = np.stack([item.previous for item in decisions])
        arguments = (features, tasks, machines, padding)
        return model(*map(torch.from_numpy, arguments), graph, self.vm, torch.from_numpy(summaries),
                     torch.from_numpy(memory), torch.from_numpy(history),
                     torch.from_numpy(noise) if noise is not None else None)

    @staticmethod
    def history(output):
        return output["memory"][0].numpy(), torch.cat((output["weights"][0], output["mix"][0])).numpy()

    @torch.no_grad()
    def guide(self, env, state, partial, memory, previous):
        output = self.batch([self.decision(env, state, partial, memory, previous)])
        return int(output["scores"][0].argmax()), *self.history(output)

    def update(self, loss):
        if self.matched_updates is not None and self.budget["gradient_updates"] >= self.matched_updates:
            return
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)
        self.optimizer.step()
        self.budget["gradient_updates"] += 1
        with torch.no_grad():
            for old, new in zip(self.target.parameters(), self.model.parameters()):
                old.lerp_(new, self.config["target_tau"])

    def warm_start(self):
        records = []
        partial = np.zeros(4)

        def collect(env, state, action):
            nonlocal partial
            decision = self.decision(env, state, partial, *self.initial_history())
            records.append((decision, action))
            partial = partial + self.features.increment(partial, state["candidates"][action])

        mineft.run(self.features.w, collect)
        self.budget["bc_steps"] = len(records)
        self.budget["bc_episodes"] = 1
        # Fit a per-pair readout on the same recorded imitation rollout and preserve
        # it as one learned term in both horizons while the RL residual fine-tunes.
        if self.config.get("persistent_imitation", False):
            self.model.imitation.requires_grad_(True)
            optimizer = torch.optim.Adam(self.model.imitation.parameters(), lr=0.15)
            for _ in range(3):
                for start in range(0, len(records), self.config["bc_batch"]):
                    if self.matched_updates is not None and self.budget["gradient_updates"] >= self.matched_updates:
                        break
                    examples = records[start:start + self.config["bc_batch"]]
                    logits = [self.model.imitation(torch.from_numpy(d.observation.pairs[:, -4:].copy())).T
                              for d, _ in examples]
                    loss = torch.stack([F.cross_entropy(score, torch.tensor([label]))
                                        for score, (_, label) in zip(logits, examples)]).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    self.budget["gradient_updates"] += 1
                    self.budget["imitation_readout_updates"] += 1
            self.model.imitation.requires_grad_(False)
        for start in range(0, len(records), self.config["bc_batch"]):
            batch = records[start:start + self.config["bc_batch"]]
            output = self.batch([d for d, _ in batch], gradients=True)
            labels = torch.tensor([index for _, index in batch])
            self.update(F.cross_entropy(output["scores"], labels))
        self.target.load_state_dict(self.model.state_dict())
        self.refresh_graph()

    def sample(self):
        # Use a bounded proposal pool, then draw preferentially by absolute TD error.
        pool = [self.replay[i] for i in self.random.integers(len(self.replay),
                size=min(4 * self.config["batch"], len(self.replay)))]
        priorities = np.array([record.priority for record in pool]) ** self.config["priority_alpha"]
        indices = self.random.choice(len(pool), size=min(self.config["batch"], len(pool)), replace=False,
                                     p=priorities / priorities.sum())
        return [pool[i] for i in indices]

    def learn(self):
        transitions = self.sample()
        actions = torch.tensor([row.action for row in transitions])
        indices = torch.arange(len(transitions))
        noises = np.stack([row.noise for row in transitions])
        output = self.batch([row.decision for row in transitions], noises, gradients=True)
        reward = torch.tensor(np.stack([row.reward for row in transitions]), dtype=torch.float32)
        follow = [i for i, row in enumerate(transitions) if row.next_decision is not None]
        target = reward.clone()
        with torch.no_grad():
            if follow:
                next_decisions = [transitions[i].next_decision for i in follow]
                greedy = self.batch(next_decisions)["scores"].argmax(dim=-1)
                target_net = self.batch(next_decisions, target=True)["long"]
                target[follow] += self.config["gamma"] * target_net[torch.arange(len(follow)), greedy]
        loss = (F.smooth_l1_loss(output["short"][indices, actions], reward) +
                F.smooth_l1_loss(output["long"][indices, actions], target) +
                F.smooth_l1_loss(output["values"][indices, actions], target))
        td_error = (output["long"][indices, actions] - target).detach().abs().mean(dim=-1)
        for row, error in zip(transitions, td_error.tolist()):
            row.priority = error + 0.01
        probe_rows, probe_actions, probe_targets = [], [], []
        for i, row in enumerate(transitions):
            for action, target_value in (row.forecasts or {}).items():
                probe_rows.append(i)
                probe_actions.append(action)
                probe_targets.append(target_value)
        if probe_rows:
            mean = output["mean"][probe_rows, probe_actions]
            logvar = output["logvar"][probe_rows, probe_actions]
            labels = torch.from_numpy(np.stack(probe_targets))
            nll = 0.5 * (logvar + (labels - mean).square() * (-logvar).exp())
            loss = loss + self.config["future_loss"] * (nll.mean() + 0.1 * F.smooth_l1_loss(mean, labels))
        self.update(loss)

    def supervised_forecast(self, decision, forecasts):
        if not forecasts:
            return
        output = self.batch([decision], gradients=True)
        actions = list(forecasts)
        labels = torch.from_numpy(np.stack(list(forecasts.values())))
        mean = output["mean"][0, actions]
        logvar = output["logvar"][0, actions]
        # Score the actual probe state even when its transition would have been
        # missed by sampled replay, and emphasize ordering between alternatives.
        scale = torch.tensor([0.03, 0.03, 0.03, 1, 0.25, 0.03, 0.03, 0.03, 0.25])
        actual_delta = labels[1:] - labels[:1]
        forecast_delta = mean[1:] - mean[:1]
        valid = actual_delta.abs() > 0.001
        ranking = F.softplus(-actual_delta.sign() * forecast_delta / scale)
        order_loss = ranking[valid].mean() if valid.any() else mean.sum() * 0
        residual = labels - mean
        nll = 0.5 * (logvar + residual.square() * (-logvar).exp())
        loss = nll.mean() + F.smooth_l1_loss(mean / scale, labels / scale) + 0.15 * order_loss
        self.update(self.config["future_loss"] * loss)
        self.budget["direct_forecast_updates"] += 1

    def update_preferences(self, trajectory, reward, baseline):
        if self.variant == "fixed_preferences":
            return
        stride = max(1, len(trajectory) // 64)
        sampled = trajectory[::stride]
        summaries = torch.from_numpy(np.stack([row.decision.observation.summary for row in sampled]))
        memories = torch.from_numpy(np.stack([row.decision.memory for row in sampled]))
        previous = torch.from_numpy(np.stack([row.decision.previous for row in sampled]))
        old = torch.from_numpy(np.stack([row.chosen_logits for row in sampled]))
        deviation = self.config["preference_noise"]
        behavior = torch.from_numpy(np.stack([row.behavior_logits for row in sampled]))
        old_probability = -0.5 * ((old - behavior) / deviation).square().sum(-1)
        advantage = float(np.clip(reward - baseline, -2, 2))
        for _ in range(self.config.get("preference_epochs", 1)):
            if self.matched_updates is not None and self.budget["gradient_updates"] >= self.matched_updates:
                break
            _, logits = self.model.preferences(summaries, memories, previous)
            log_probability = -0.5 * ((old - logits) / deviation).square().sum(-1)
            ratio = (log_probability - old_probability).clamp(-12, 12).exp()
            if self.preference_optimizer is None:
                objective = log_probability * advantage
            else:
                objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            weights = logits.softmax(-1)
            entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1).mean()
            target_variation = self.config.get("diversity_target", 0.03)
            diversity = (target_variation - weights.std(dim=0, unbiased=False)).clamp_min(0).mean()
            balance = (weights.mean(dim=0) - 0.25).square().mean()
            loss = (-objective.mean() - 0.002 * entropy
                    + self.config.get("diversity_strength", 0.05) * diversity
                    + self.config.get("preference_balance", 0.0) * balance)
            if self.preference_optimizer is None:
                self.update(loss)
            else:
                self.preference_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.preferences.parameters(), 5)
                self.preference_optimizer.step()
                self.budget["gradient_updates"] += 1
                self.budget["preference_updates"] += 1

    def forecast(self, env, state, output, memory, previous, partial, episode):
        anchor_key = "without_future" if self.config.get("contrast", False) else "scores"
        scores = output[anchor_key][0].numpy()
        top = np.argsort(-scores, kind="stable")[:2].tolist()
        alternatives = np.setdiff1d(np.arange(len(scores)), top)
        remaining = max(0, self.config["probe_pairs"] - len(top))
        others = self.random.choice(alternatives, min(remaining, len(alternatives)), replace=False)
        references = targets(env, state, [*top, *others.tolist()], memory, previous,
                             partial, self.features, self.guide, self.budget,
                             self.config["horizon"], self.variant != "no_central")
        held_out = self.random.random() < 0.2
        for action, label in references.items():
            self.forecast_log({
                "episode": episode, "progress": len(env.scheduled) / self.features.n,
                "task_id": state["candidates"][action]["task_id"], "vm_id": state["candidates"][action]["vm_id"],
                "held_out_target": held_out, "target": label.tolist(),
                "mean": output["mean"][0, action].tolist(), "logvar": output["logvar"][0, action].tolist(),
            })
        return None if held_out else references

    def episode(self, episode=None, log=None):
        learning = episode is not None
        env = EventDrivenEnv(self.features.w)
        state = env.observe()
        partial = np.zeros(4)
        memory, previous = self.initial_history()
        trajectory, latencies = [], []
        epsilon = max(0.02, 0.2 * 0.9 ** episode) if learning else 0
        while not env.done:
            start = perf_counter()
            decision = self.decision(env, state, partial, memory, previous)
            noise = (self.random.normal(0, self.config["preference_noise"], 4).astype(np.float32)
                     if learning and self.variant != "fixed_preferences" else np.zeros(4, dtype=np.float32))
            with torch.no_grad():
                output = self.batch([decision], noise[None])
            scores = output["scores"][0]
            count = len(state["candidates"])
            assert count == len(state["ready_tasks"]) * len(state["free_vms"]) == len(scores)
            greedy = int(scores.argmax())
            action = int(self.random.integers(count)) if learning and self.random.random() < epsilon else greedy
            pair = state["candidates"][action]
            memory, previous = self.history(output)
            latencies.append(perf_counter() - start)
            increment = self.features.increment(partial, pair)
            if learning:
                forecasts = None
                if self.variant != "no_future" and len(env.scheduled) % self.config["probe_interval"] == 0:
                    forecasts = self.forecast(env, state, output, memory, previous, partial, episode)
                exercise = -increment / self.features.scales
                if count > 1:
                    candidate = int(torch.topk(scores, 2).indices[1]) if action == greedy else greedy
                    exercise += self.features.increment(partial, state["candidates"][candidate]) / self.features.scales
                reward = np.clip(exercise, -5, 5).astype(np.float32)
                if forecasts is not None and action in forecasts:
                    residual = np.abs(output["mean"][0, action].numpy() - forecasts[action]).mean()
                    reward -= self.config["future_consistency"] * min(float(residual), 1.0)
                chosen_logits = output["preferences"][0].numpy() + noise
                transition = Transition(decision, action, reward, noise, forecasts=forecasts,
                                        chosen_logits=chosen_logits, behavior_logits=chosen_logits - noise)
                if trajectory:
                    trajectory[-1].next_decision = decision
                    self.replay.append(trajectory[-1])
                trajectory.append(transition)
                if self.config.get("direct_forecast_updates", False) and forecasts:
                    self.supervised_forecast(decision, forecasts)
                self.budget["real_training_steps"] += 1
            if log is not None:
                rows = [[*key(candidate), float(score)] for candidate, score in zip(state["candidates"], scores)]
                log({"decision_idx": len(env.scheduled), "event_time": env.time, "n_scored": len(rows),
                     "n_feasible": count, "n_ready": len(state["ready_tasks"]), "n_free": len(state["free_vms"]),
                     "action_mask_count": 0, "selected_task": pair["task_id"], "selected_vm": pair["vm_id"],
                     "scores": rows, "weights": previous[:4].tolist(), "lambda": float(previous[-1]),
                     "score_without_future": float(output["without_future"][0, action]),
                     "forecast": [{"pair": list(key(state["candidates"][idx])),
                                   "mean": output["mean"][0, idx].tolist(),
                                   "logvar": output["logvar"][0, idx].tolist()}
                                  for idx in dict.fromkeys([action, *self.random.choice(
                                      count, size=min(3, count), replace=False).tolist()])]
                                  if output["mean"] is not None else []})
            partial += increment
            state = env.step(*key(pair))
            if learning and len(self.replay) >= self.config["batch"] and len(env.scheduled) % self.config["update_interval"] == 0:
                for _ in range(self.config["updates"]):
                    self.learn()
        result = env.result()
        if learning:
            reward = self.features.terminal_reward(result, self.config["chebyshev"])
            trajectory[-1].reward += reward
            self.replay.append(trajectory[-1])
            return env, reward, trajectory
        self.budget["inference_steps"] = len(latencies)
        return env, np.asarray(latencies), None

    def use_post_warm_start_scoring(self):
        scale = self.config.get("post_warm_start_imitation_scale")
        if scale is not None:
            # The target policy scores next actions during RL as well.
            self.model.imitation_scale = self.target.imitation_scale = scale

    def train(self, log):
        if self.variant not in ("no_bc", "untrained"):
            self.warm_start()
        self.use_post_warm_start_scoring()
        if self.variant == "untrained":
            return
        baseline = 0.0
        for episode in range(self.config["episodes"]):
            multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * episode / max(1, self.config["episodes"] - 1))) / 2
            self.optimizer.param_groups[0]["lr"] = self.config["learning_rate"] * multiplier
            self.refresh_graph()
            env, reward, trajectory = self.episode(episode)
            self.update_preferences(trajectory, reward, baseline)
            baseline = 0.9 * baseline + 0.1 * reward
            self.budget["episodes"] += 1
            record = {"episode": episode + 1, "reward": reward, **env.result(), **dict(self.budget)}
            if "post_warm_start_imitation_scale" in self.config:
                record["imitation_scale"] = self.model.imitation_scale
                record["target_imitation_scale"] = self.target.imitation_scale
            log(record)
        if self.matched_updates is not None:
            if not self.replay:
                raise ValueError("A trained ablation needs replay samples to match the update budget")
            while self.budget["gradient_updates"] < self.matched_updates:
                self.learn()
                self.budget["matched_replay_updates"] += 1
        self.refresh_graph()
