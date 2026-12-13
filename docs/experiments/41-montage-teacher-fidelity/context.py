"""A dense state-conditioned neural teacher scorer with a fitted continuous action head."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import torch
from torch import nn

from benchmark.core import Workflow, replay_schedule


ROOT = Path(__file__).resolve().parent
PILOT = runpy.run_path(ROOT / "teacher.py")
INSTANCE, DEADLINES, TEACHER = (PILOT[key] for key in ("INSTANCE", "DEADLINES", "TEACHER"))
PairFeatures = PILOT["PairFeatures"]
PHYSICAL_PAIR_DIM = 35
POOL_COLUMNS = (0, 1, 2, 3, 5, 6, 8, 12)
DEFAULTS = {"width": 2048, "ridge": 1e-9, "score_margin": 1.0, "threads": 2}


def context_summary(pairs):
    """Combine the shared state and candidate-set physical summaries."""
    pool = pairs[:, POOL_COLUMNS]
    return torch.cat((pairs[0, PHYSICAL_PAIR_DIM:], pool.mean(0), pool.std(0, unbiased=False),
                      pool.amin(0), pool.amax(0)))


class ContextActor(nn.Module):
    """Predict a continuous physical action descriptor and score every feasible pair."""

    def __init__(self, input_dim, width=2048, seed=7301, score_margin=1.0):
        super().__init__()
        self.input_dim = input_dim
        self.width = width
        self.score_margin = score_margin
        context_dim = input_dim - PHYSICAL_PAIR_DIM + 4 * len(POOL_COLUMNS)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        projection = torch.randn(context_dim, width, dtype=torch.float64, generator=generator)
        bands = torch.tensor([.25, 1., 4., 16., 64., 256., 1024., 4096.], dtype=torch.float64)
        projection *= bands.repeat((width + len(bands) - 1) // len(bands))[:width] / context_dim ** .5
        phase = torch.rand(width, dtype=torch.float64, generator=generator) * (2 * torch.pi)
        self.register_buffer("projection", projection)
        self.register_buffer("phase", phase)
        self.register_buffer("context_mean", torch.zeros(context_dim, dtype=torch.float64))
        self.register_buffer("context_std", torch.ones(context_dim, dtype=torch.float64))
        self.register_buffer("pair_mean", torch.zeros(PHYSICAL_PAIR_DIM, dtype=torch.float64))
        self.register_buffer("pair_std", torch.ones(PHYSICAL_PAIR_DIM, dtype=torch.float64))
        self.output = nn.Linear(width, PHYSICAL_PAIR_DIM, bias=False, dtype=torch.float64)

    def state_basis(self, context):
        z = ((context.to(torch.float64) - self.context_mean) / self.context_std).clamp(-12., 12.)
        return torch.cos(z @ self.projection + self.phase) * (2 / self.width) ** .5

    def descriptors(self, pairs):
        return (pairs[..., :PHYSICAL_PAIR_DIM].to(torch.float64) - self.pair_mean) / self.pair_std

    def physical_scores(self, pairs):
        target = self.output(self.state_basis(context_summary(pairs)))
        return -(self.descriptors(pairs) - target).square().mean(dim=-1)

    def forward(self, pairs):
        result = self.physical_scores(pairs)
        if len(result) == 1:
            return result * 0.0
        top = result.topk(2).values
        gap = (top[0] - top[1]).detach().clamp_min(1e-12)
        # Shared positive affine rescaling leaves the learned ranking unchanged.
        return (result - top[0]) * (self.score_margin / gap)


def fit_context(workflow, teacher_csv=TEACHER, *, seed=7301, config=None):
    """Fit a shared linear supervised output on a checkpointed nonlinear state basis."""
    start = perf_counter()
    opts = DEFAULTS | (config or {})
    torch.set_num_threads(opts["threads"])
    torch.use_deterministic_algorithms(True)
    pairs, starts, labels = PILOT["collect_teacher"](workflow, teacher_csv)
    actor = ContextActor(pairs.shape[-1], width=opts["width"], seed=seed, score_margin=opts["score_margin"])
    states = torch.stack([context_summary(pairs[a:b]) for a, b in zip(starts[:-1], starts[1:])]).double()
    targets = pairs[torch.from_numpy(starts[:-1] + labels), :PHYSICAL_PAIR_DIM].double()
    with torch.no_grad():
        actor.context_mean.copy_(states.mean(0))
        actor.context_std.copy_(states.std(0, unbiased=False).clamp_min(1e-6))
        actor.pair_mean.copy_(pairs[:, :PHYSICAL_PAIR_DIM].double().mean(0))
        actor.pair_std.copy_(pairs[:, :PHYSICAL_PAIR_DIM].double().std(0, unbiased=False).clamp_min(1e-6))
        encoded = actor.state_basis(states)
        output = (targets - actor.pair_mean) / actor.pair_std
        kernel = encoded @ encoded.T
        kernel.diagonal().add_(opts["ridge"])
        weights = encoded.T @ torch.linalg.solve(kernel, output)
        actor.output.weight.copy_(weights.T)
        errors = (actor.output(encoded) - output).abs()
        correct = 0
        finite_margins = []
        for i, label in enumerate(labels):
            scores = actor.physical_scores(pairs[starts[i]:starts[i + 1]])
            correct += int(scores.argmax() == label)
            if len(scores) != 1:
                margin = float(scores[label] - torch.cat((scores[:label], scores[label + 1:])).max())
                finite_margins.append(margin)
    actor.eval()
    return actor, {"seed": seed, "teacher_states": int(len(labels)), "teacher_pairs": int(len(pairs)),
                   "teacher_exact": correct, "minimum_raw_margin": min(finite_margins, default=None),
                   "normalized_target_max_abs_error": float(errors.max()),
                   "normalized_target_mean_abs_error": float(errors.mean()), "config": opts,
                   "training_wall_s": perf_counter() - start}


def main(seed, output):
    output.mkdir(parents=True, exist_ok=False)
    workflow = Workflow(INSTANCE, DEADLINES)
    actor, diag = fit_context(workflow, seed=seed)
    env, coverage = PILOT["rollout"](workflow, actor)
    schedule = output / f"Montage_1000__seed{seed}.csv"
    env.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if replayed != env.result():
        raise ValueError("The official replay differs from the simulator metrics")
    config = {"input_dim": actor.input_dim, "width": actor.width, "score_margin": actor.score_margin,
              "feature_version": PILOT["FEATURE_VERSION"]}
    torch.save({"config": config, "model": actor.state_dict()}, output / "model.pt")
    result = {"role": "behavior cloning only", "rl_episodes": 0, "actor": config,
              "teacher_sha256": hashlib.sha256(TEACHER.read_bytes()).hexdigest(),
              "identity": schedule.read_bytes() == TEACHER.read_bytes(),
              "replayed": replayed, **coverage, **diag}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.seed, args.out)
