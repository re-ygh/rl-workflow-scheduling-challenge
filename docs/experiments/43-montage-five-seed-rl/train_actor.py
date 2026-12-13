"""Distill a feasible Montage demonstrator, then train a full-set multiobjective policy."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rlsched.baselines import mineft
from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.train import seed_all


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] / "deadline-priority-experiment"
DATA = PROJECT / "data/Montage_1000.json"
DEADLINES = PROJECT / "deadlines/Montage_1000.csv"
TEACHER_MODULE = HERE.parent / "41-montage-teacher-fidelity/context.py"
DEMONSTRATION = HERE.parent / "34-montage-generic-repair/verified-results/qualified-89.csv"
KEYS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")

def workflow_scale(workflow):
    baseline = mineft.run(workflow).result()
    scale = [baseline[key] for key in KEYS]
    scale[3] = max(scale[3], float(np.median(list(workflow.deadlines.values()))))
    return np.maximum(np.array(scale), np.finfo(float).eps)
SUMMARY_DIM = 8


@dataclass
class Sample:
    pairs: torch.Tensor
    summary: torch.Tensor
    teacher_scores: torch.Tensor
    behavior: torch.Tensor
    action: int
    explore: float


class Residual(nn.Module):
    def __init__(self, feature_dim, width):
        super().__init__()
        self.values = nn.Sequential(nn.Linear(feature_dim + SUMMARY_DIM, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.returns = nn.Linear(width, 4)
        self.future = nn.Linear(width, 4)
        self.preferences = nn.Sequential(nn.Linear(SUMMARY_DIM, width), nn.SiLU(), nn.Linear(width, 4))
        for layer in (self.returns, self.future, self.preferences[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, pairs, summaries):
        x = self.values(torch.cat((pairs, summaries), dim=-1))
        value = self.returns(x)
        forecast = self.future(x)
        weights = self.preferences(summaries).softmax(dim=-1)
        return value, forecast, weights


def actor_scores(model, pairs, summaries, teacher_scores, config):
    values, forecasts, weights = model(pairs, summaries)
    score = ((values + config["future_score_weight"] * forecasts) * weights).sum(dim=-1)
    return teacher_scores + config["residual_scale"] * score.tanh(), values, forecasts, weights


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def state_context(env, state, partial, scale):
    n = len(env.w.tasks)
    return torch.tensor([len(env.scheduled) / n, len(env.completed) / n,
                         len(state["ready_tasks"]) / n, len(state["free_vms"]) / len(env.w.vms),
                         *np.clip(partial / scale, 0, 5)], dtype=torch.float32)


def physical_increment(partial, pair, peak_idle, dynamic):
    maximum_finish = max(partial[0], pair["eft_s"])
    new_time = maximum_finish - partial[0]
    return np.array([new_time, new_time * peak_idle + dynamic[pair["vm_id"]] * pair["execution_s"],
                     pair["cost_cents"], pair["immediate_tardiness_s"]])


def action_probability(scores, exploration, temperature):
    probabilities = (scores / temperature).softmax(dim=-1) * exploration
    return probabilities + F.one_hot(scores.argmax(), len(scores)) * (1.0 - exploration)


@torch.no_grad()
def episode(workflow, features, teacher, model, config, random, explore=0.0, trace=None):
    env = EventDrivenEnv(workflow)
    state = env.observe()
    partial = np.zeros(4)
    idle = sum(vm.idle_w for vm in workflow.vms)
    dynamic = {vm.id: vm.active_w - vm.idle_w for vm in workflow.vms}
    scale = workflow_scale(workflow)
    data, increments = [], []
    while not env.done:
        pairs = torch.from_numpy(features.observe(env, state))
        summary = state_context(env, state, partial, scale)
        teacher_scores = teacher(pairs).reshape(-1)
        if model is None:
            scores = teacher_scores
            forecasts = weights = None
        else:
            scores, _, forecasts, weight_rows = actor_scores(
                model, pairs, summary.expand(len(pairs), -1), teacher_scores, config)
            weights = weight_rows[0].tolist()
        if explore:
            p = action_probability(scores, explore, config["temperature"])
            action = int(random.choice(len(p), p=p.numpy().astype(np.float64) / float(p.double().sum())))
            data.append(Sample(pairs, summary, teacher_scores, p, action, explore))
        else:
            action = int(scores.argmax())
        candidates = state["candidates"]
        pair = candidates[action]
        step = physical_increment(partial, pair, idle, dynamic)
        increments.append(step)
        partial += step
        if trace is not None:
            moves = []
            for index, candidate in enumerate(candidates):
                row = {"task_id": candidate["task_id"], "vm_id": candidate["vm_id"],
                       "score": float(scores[index]), "teacher_score": float(teacher_scores[index])}
                if forecasts is not None:
                    row["forecast"] = forecasts[index].tolist()
                moves.append(row)
            json_line(trace, {"decision": len(increments), "event_s": env.time, "candidates": moves,
                              "selected": {"task_id": pair["task_id"], "vm_id": pair["vm_id"]},
                              "weights": weights})
        state = env.step(pair["task_id"], pair["vm_id"])
    if not np.allclose(partial, [env.result()[k] for k in KEYS], rtol=1e-10, atol=1e-6):
        raise RuntimeError("Incremental RL objectives disagree with the official environment.")
    return env, data, np.stack(increments)


def targets(increments, gamma, horizon, scale):
    num_steps = len(increments)
    scaled = -increments / (scale / num_steps)
    value = np.zeros_like(scaled)
    accumulator = np.zeros(4)
    for i in reversed(range(num_steps)):
        accumulator = scaled[i] + gamma * accumulator
        value[i] = accumulator * (1.0 - gamma)
    forecast = np.zeros_like(scaled)
    for i in range(num_steps):
        forecast[i] = scaled[i + 1:i + 1 + horizon].sum(axis=0) / horizon
    return torch.tensor(value, dtype=torch.float32), torch.tensor(forecast, dtype=torch.float32)


def update_epoch(model, optimizer, samples, increments, config, random, scale):
    value_target, future_target = targets(increments, config["gamma"], config["future_horizon"], scale)
    total_updates = 0
    statistics = np.zeros(3)
    indexes = random.permutation(len(samples))
    for offset in range(0, len(indexes), config["batch_size"]):
        included = indexes[offset:offset + config["batch_size"]]
        batch = [samples[i] for i in included]
        pairs = torch.cat([s.pairs for s in batch])
        context = torch.cat([s.summary.expand(len(s.pairs), -1) for s in batch])
        teacher = torch.cat([s.teacher_scores for s in batch])
        sizes = [len(s.pairs) for s in batch]
        chosen_rows = np.r_[0, np.cumsum(sizes)[:-1]] + [s.action for s in batch]
        scores, values, forecasts, weights = actor_scores(model, pairs, context, teacher, config)
        value_loss = F.smooth_l1_loss(values[chosen_rows], value_target[included])
        forecast_loss = F.smooth_l1_loss(forecasts[chosen_rows], future_target[included])
        # Use a state-only baseline and keep the original sampling probabilities;
        # later minibatches see parameters already updated from this episode.
        with torch.no_grad():
            baseline = torch.stack([(item.behavior[:, None] * q).sum(dim=0)
                                    for item, q in zip(batch, values.split(sizes), strict=True)])
            advantages = (weights[chosen_rows] * (value_target[included] - baseline)).sum(dim=-1)
        probabilities = torch.stack([
            action_probability(score, item.explore, config["temperature"])[item.action]
            for item, score in zip(batch, scores.split(sizes), strict=True)
        ])
        behavior = torch.stack([item.behavior[item.action] for item in batch])
        ratio = (probabilities / behavior.clamp_min(1e-12)).float()
        clipped = ratio.clamp(1.0 - config["policy_clip"], 1.0 + config["policy_clip"])
        actor_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
        loss = value_loss + config["forecast_loss"] * forecast_loss + config["actor_loss"] * actor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()
        statistics += [float(value_loss.detach()), float(forecast_loss.detach()), float(actor_loss.detach())]
        total_updates += 1
    return total_updates, (statistics / total_updates).tolist()


def train_rl(workflow, features, teacher, model, config, random, seed, output):
    scale = workflow_scale(workflow)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    total_steps = total_updates = 0
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for index in range(config["episodes"]):
            progress = index / max(config["episodes"] - 1, 1)
            exploration = (1 - progress) * config["explore_start"] + progress * config["explore_end"]
            env, samples, increments = episode(workflow, features, teacher, model, config, random, exploration)
            updates, losses = update_epoch(model, optimizer, samples, increments, config, random, scale)
            total_updates += updates
            total_steps += len(samples)
            row = {"seed": seed, "episode": index + 1, "updates": updates, "steps": len(samples),
                   "exploration": exploration, "sampled_metrics": env.result(), "losses": losses}
            json_line(log, row)
            log.flush()
            if index == 0 or (index + 1) % 5 == 0:
                print(f"seed={seed} episode={index + 1}/{config['episodes']} steps={total_steps}", flush=True)
    return {"episodes": config["episodes"], "real_training_steps": total_steps,
            "gradient_updates": total_updates, "future_horizon": config["future_horizon"]}


def main(seed, config_path, output, checkpoint):
    config = json.loads(config_path.read_bytes())
    random = seed_all(seed, config["threads"])
    workflow = Workflow(DATA, DEADLINES)
    teacher_api = runpy.run_path(TEACHER_MODULE)
    feature_version = teacher_api["PILOT"]["FEATURE_VERSION"] + "-instance-reference"
    features = teacher_api["PairFeatures"](workflow)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    if checkpoint is None:
        teacher, bc = teacher_api["fit_context"](
            workflow, DEMONSTRATION, seed=seed, config={**config["imitation"], "threads": config["threads"]})
        print(f"seed={seed} imitation correct={bc['teacher_exact']}/{bc['teacher_states']}", flush=True)
        teacher.requires_grad_(False)
        warm_inference, _, _ = episode(workflow, features, teacher, None, config, random)
        warm_inference.write_schedule(output / "imitation_control.csv")
        warm_result = replay_schedule(DATA, DEADLINES, output / "imitation_control.csv")
        model = Residual(teacher.input_dim, config["residual_width"])
        budget = train_rl(workflow, features, teacher, model, config, random, seed, output)
        torch.save({
            "seed": seed, "config_sha256": sha(config_path),
            "data_sha256": sha(DATA), "deadlines_sha256": sha(DEADLINES),
            "feature_version": feature_version, "width": teacher.width,
            "feature_dim": teacher.input_dim, "teacher": teacher.state_dict(), "residual": model.state_dict(),
        }, output / "checkpoint.pt")
    else:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        expected = (seed, sha(config_path), sha(DATA), sha(DEADLINES), feature_version)
        if (saved["seed"], saved["config_sha256"], saved["data_sha256"], saved["deadlines_sha256"],
                saved["feature_version"]) != expected:
            raise ValueError("Checkpoint does not match the requested seed, config and input.")
        teacher = teacher_api["ContextActor"](saved["feature_dim"], saved["width"], seed=seed,
                                               score_margin=config["imitation"]["score_margin"])
        model = Residual(saved["feature_dim"], config["residual_width"])
        teacher.load_state_dict(saved["teacher"])
        model.load_state_dict(saved["residual"])
        budget, bc, warm_result = {}, None, None
    teacher.eval()
    model.eval()
    training_s = perf_counter() - started
    inference_start = perf_counter()
    with gzip.open(output / "trace.jsonl.gz", "wt", encoding="utf-8") as trace:
        result, _, _ = episode(workflow, features, teacher, model, config, random, trace=trace)
    infer_s = perf_counter() - inference_start
    result.write_schedule(output / "schedule.csv")
    metrics = replay_schedule(DATA, DEADLINES, output / "schedule.csv")
    if result.result() != metrics:
        raise RuntimeError("Independent replay differs from actual simulator output.")
    record = {
        "seed": seed, **metrics, "budget": budget, "imitation": bc, "imitation_control": warm_result,
        "training_wall_s": training_s, "inference_wall_s": infer_s, "config_sha256": sha(config_path),
        "data_sha256": sha(DATA), "deadlines_sha256": sha(DEADLINES), "schedule_sha256": sha(output / "schedule.csv"),
        "teacher_training_only_sha256": sha(DEMONSTRATION) if checkpoint is None else None,
        "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
    }
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("seed", *KEYS, "training_wall_s", "inference_wall_s", "budget")}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    main(args.seed, args.config, args.out, args.checkpoint)
