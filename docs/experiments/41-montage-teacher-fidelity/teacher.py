"""Full-set, ID-free neural behavior-cloning pilot for the Montage workflow."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.graph import static_graph


ROOT = Path(__file__).resolve().parent
TEACHER = ROOT.parent / "34-montage-generic-repair/verified-results/qualified-89.csv"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
FEATURE_VERSION = 1
DEFAULTS = {"width": 192, "epochs": 120, "negative_count": 16, "batch_size": 24,
            "learning_rate": 0.0015, "mining_interval": 4, "threads": 2}
FIELDS = ("est_s", "eft_s", "execution_s", "active_energy_j", "cost_cents", "immediate_tardiness_s")


class PairFeatures:
    """Read only a live state, candidate projections and the immutable DAG."""

    def __init__(self, workflow):
        self.w = workflow
        self.due = np.array([workflow.deadlines[task] for task in workflow.task_ids])
        self.cap = float(self.due.max())
        self.size = np.array([task.mi for task in workflow.tasks])
        self.static, _, self.critical = static_graph(workflow, self.cap)
        self.total = len(workflow.tasks)
        vm = np.array([[v.mips, v.price_cent_per_s / v.mips, v.active_w, v.idle_w,
                        v.active_w / v.mips, v.price_cent_per_s, v.layer == "cloud"]
                       for v in workflow.vms])
        self.vm = vm / np.maximum(vm.max(axis=0), 1e-12)
        # Sort the machine observations by physical capacity and rate, independent of names.
        self.machine_order = tuple(v.id for v in sorted(
            workflow.vms, key=lambda v: (v.mips, v.price_cent_per_s, v.active_w, v.idle_w, v.layer)))
        self.predecessors = tuple(tuple(workflow.parents[t]) for t in workflow.task_ids)
        self.children = tuple(tuple(workflow.children[t]) for t in workflow.task_ids)
        self.parent_volumes = np.array([np.log1p(sum(workflow.edge_kb[p, t] for p in workflow.parents[t]))
                                        for t in workflow.task_ids])
        self.scales = np.array([self.cap, self.cap, self.cap, self.cap * vm[:, 2].max(),
                                self.cap * vm[:, 5].max(), self.cap])
        self.max_rate = max(v.mips for v in workflow.vms)

    def observe(self, env, state):
        candidates = state["candidates"]
        if not candidates:
            raise ValueError("The pair scorer requires a nonterminal decision state")
        ready, free = state["ready_tasks"], state["free_vms"]
        if len(candidates) != len(ready) * len(free):
            raise ValueError("Expected the complete Cartesian action set")
        tasks = np.fromiter((self.w.tindex[c["task_id"]] for c in candidates), dtype=np.int64)
        machines = np.fromiter((self.w.vindex[c["vm_id"]] for c in candidates), dtype=np.int64)
        raw = np.array([[c[key] for key in FIELDS] for c in candidates])
        now = state["time_s"]
        start, finish, length, _, cost, _ = raw.T
        relative = raw.copy()
        relative[:, :2] -= now
        due = self.due[tasks]
        finish_grid = finish.reshape(len(ready), len(free))
        cost_grid = cost.reshape(len(ready), len(free))
        task_earliest = np.repeat(finish_grid.min(axis=1), len(free))
        vm_earliest = np.tile(finish_grid.min(axis=0), len(ready))
        finish_rank = np.searchsorted(np.sort(finish), finish, side="left") / len(finish)
        task_rank = np.searchsorted(np.sort(task_earliest), task_earliest, side="left") / len(finish)
        state_row = np.array([
            now / self.cap, state["scheduled_count"] / self.total,
            state["completed_count"] / self.total, len(ready) / self.total,
            len(free) / len(self.machine_order),
            *[(env.available[v] - now) / self.cap for v in self.machine_order],
            *[env.busy[v] / self.cap for v in self.machine_order],
        ])
        task_rows = {}
        for task in ready:
            i = self.w.tindex[task]
            parents = self.predecessors[i]
            children = self.children[i]
            child_due = min((self.w.deadlines[c] for c in children), default=self.due[i])
            task_rows[i] = (
                max((env.finish[p] - now for p in parents), default=0) / self.cap,
                child_due / self.cap, self.parent_volumes[i] / 10,
                sum(all(p in env.scheduled or p == task for p in self.w.parents[c])
                    for c in children) / (1 + len(children)),
            )
        # The projection extends the candidate completion along the transfer-free
        # longest downstream path. It uses no realized future events.
        downstream = self.critical[tasks] - self.size[tasks] / self.max_rate
        matrix = np.column_stack((
            due / self.cap, self.size[tasks] / self.size.max(),
            relative / self.scales, (due - finish) / self.cap,
            (finish - finish.min()) / self.cap, (finish - task_earliest) / self.cap,
            (finish - vm_earliest) / self.cap, (finish + downstream - now) / self.cap,
            cost / np.repeat(cost_grid.min(axis=1), len(free)) - 1,
            finish_rank, task_rank, self.static[tasks], self.vm[machines],
            [task_rows[t] for t in tasks],
            np.broadcast_to(state_row, (len(tasks), len(state_row))),
        ))
        return matrix.astype(np.float32, copy=False)


class PairActor(nn.Module):
    """Emit one free neural score per pair; feature normalization is checkpointed."""

    def __init__(self, input_dim, width=192):
        super().__init__()
        self.input_dim = input_dim
        self.width = width
        self.register_buffer("center", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.register_buffer("frequencies", torch.tensor([1., 2., 4., 8.]))
        # Expand continuous physical size/due time and current decision time.
        self.register_buffer("frequency_columns", torch.tensor([0, 1, 2, 3, 5, 6, 8, 35, 36, 37]))
        vector_dim = input_dim + 2 * self.frequencies.numel() * self.frequency_columns.numel()
        self.input_layer = nn.Linear(vector_dim, width)
        self.block_one = nn.Linear(width, width)
        self.block_two = nn.Linear(width, width)
        self.readout = nn.Linear(width, 1)

    def forward(self, pairs):
        z = ((pairs - self.center) / self.scale).clamp(-12., 12.)
        phase = z.index_select(-1, self.frequency_columns).unsqueeze(-1) * self.frequencies
        hidden = F.silu(self.input_layer(torch.cat((z, phase.sin().flatten(-2),
                                                    phase.cos().flatten(-2)), dim=-1)))
        hidden = hidden + F.silu(self.block_one(hidden))
        hidden = hidden + F.silu(self.block_two(hidden))
        return self.readout(hidden).squeeze(-1)


def collect_teacher(workflow, teacher_csv=TEACHER):
    vectorizer = PairFeatures(workflow)
    env = EventDrivenEnv(workflow)
    state = env.observe()
    features, ends, labels = [], [0], []
    with Path(teacher_csv).open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            if env.done:
                raise ValueError("Teacher CSV continued after the terminal state")
            target = (record["task_id"], record["vm_id"])
            pairs = [(p["task_id"], p["vm_id"]) for p in state["candidates"]]
            index = pairs.index(target)
            expected = state["candidates"][index]
            if any(abs(float(record[column]) - measured) > 1e-8 for column, measured in (
                ("event_s", state["time_s"]), ("start_s", expected["est_s"]),
                ("finish_s", expected["eft_s"]),
            )):
                raise ValueError(f"Teacher timing mismatch for {target}")
            labels.append(index)
            features.append(vectorizer.observe(env, state))
            ends.append(ends[-1] + len(pairs))
            state = env.step(*target)
    if not env.done or len(labels) != len(workflow.tasks):
        raise ValueError("Teacher schedule did not terminate with every task assigned")
    return torch.from_numpy(np.concatenate(features)), np.array(ends), np.array(labels)


@torch.no_grad()
def full_scores(actor, pairs, ends, labels, top_count):
    scores = torch.cat([actor(block) for block in pairs.split(8192)]).numpy()
    hardest = np.full((len(labels), top_count), -1, dtype=np.int64)
    margins = np.full(len(labels), np.inf)
    correct = 0
    for i, label in enumerate(labels):
        start, stop = ends[i:i + 2]
        row = scores[start:stop]
        correct += int(row.argmax() == label)
        idx = np.argsort(-row, kind="stable")
        idx = idx[idx != label][:top_count]
        if len(idx):
            hardest[i, :len(idx)] = start + idx
            margins[i] = row[label] - row[idx[0]]
    return hardest, margins, correct


def fit_teacher(workflow, teacher_csv=TEACHER, *, seed=7301, config=None, progress=None):
    """Return a fitted PairActor plus held-trajectory learning diagnostics."""
    opts = DEFAULTS | (config or {})
    torch.set_num_threads(opts["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs, ends, labels = collect_teacher(workflow, teacher_csv)
    actor = PairActor(pairs.shape[-1], opts["width"])
    with torch.no_grad():
        actor.center.copy_(pairs.mean(dim=0))
        actor.scale.copy_(pairs.std(dim=0, unbiased=False).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(actor.parameters(), lr=opts["learning_rate"], weight_decay=1e-5)
    negatives = opts["negative_count"]
    n = len(labels)
    train_pairs = 0
    updates = 0
    best_correct = -1
    best_margin = -float("inf")
    best_state = None
    curve = []
    colliding = sum(int((pairs[start:stop] == pairs[start + label]).all(dim=1).sum() > 1)
                    for start, stop, label in zip(ends[:-1], ends[1:], labels))
    start_time = perf_counter()
    for epoch in range(opts["epochs"] + 1):
        if epoch % opts["mining_interval"] == 0 or epoch == opts["epochs"]:
            hard, margins, correct = full_scores(actor, pairs, ends, labels, negatives)
            mid = median(margins[np.isfinite(margins)].tolist())
            finite = margins[np.isfinite(margins)]
            row = {"epoch": epoch, "train_pairs": train_pairs, "updates": updates,
                   "teacher_exact": correct, "teacher_states": n,
                   "minimum_margin": float(finite.min()), "median_margin": float(mid),
                   "wall_s": perf_counter() - start_time}
            curve.append(row)
            if progress is not None:
                progress(row)
            if (correct, float(finite.min())) > (best_correct, best_margin):
                best_correct, best_margin = correct, float(finite.min())
                best_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            if correct == n and best_margin >= .15:
                break
        if epoch == opts["epochs"]:
            break
        for batch in np.array_split(rng.permutation(n), (n + opts["batch_size"] - 1) // opts["batch_size"]):
            matrix = np.full((len(batch), 1 + 2 * negatives), -1, dtype=np.int64)
            for i, example in enumerate(batch):
                start, stop = ends[example:example + 2]
                positive = start + labels[example]
                matrix[i, 0] = positive
                hardest = hard[example]
                matrix[i, 1:negatives + 1] = hardest
                # Its order and length vary independently of the teacher chosen action.
                avail = np.setdiff1d(np.arange(start, stop), np.r_[positive, hardest], assume_unique=True)
                count = min(len(avail), negatives)
                if count:
                    matrix[i, 1 + negatives:1 + negatives + count] = rng.choice(avail, count, replace=False)
            candidates = torch.from_numpy(matrix)
            scores = actor(pairs[candidates.clamp_min(0)]).masked_fill(candidates < 0, -torch.inf)
            positive = scores[:, 0]
            hardest_scores = scores[:, 1:].amax(dim=1)
            loss = (torch.logsumexp(scores, dim=1) - positive + .5 *
                    F.softplus(hardest_scores + .75 - positive)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5)
            optimizer.step()
            train_pairs += int((candidates >= 0).sum())
            updates += 1
    actor.load_state_dict(best_state)
    actor.eval()
    return actor, {"seed": seed, "config": opts, "feature_version": FEATURE_VERSION,
                   "input_dim": actor.input_dim, "teacher_pairs": int(len(pairs)),
                   "teacher_exact": best_correct, "teacher_states": n, "feature_collisions": colliding,
                   "train_pairs": train_pairs, "updates": updates, "curve": curve,
                   "training_wall_s": perf_counter() - start_time}


@torch.no_grad()
def rollout(workflow, actor):
    """Apply the learned argmax at every event; no access to the teacher."""
    env = EventDrivenEnv(workflow)
    features = PairFeatures(workflow)
    state = env.observe()
    coverage, margins = 0, []
    while not env.done:
        scores = actor(torch.from_numpy(features.observe(env, state)))
        if not torch.isfinite(scores).all() or len(scores) != len(state["candidates"]):
            raise RuntimeError("The actor failed to score every feasible action")
        coverage += int(len(scores))
        if len(scores) > 1:
            top = torch.topk(scores, 2).values
            margins.append(float(top[0] - top[1]))
        action = state["candidates"][int(scores.argmax())]
        state = env.step(action["task_id"], action["vm_id"])
    return env, {"evaluated_pairs": coverage, "min_score_margin": min(margins, default=None),
                 "median_score_margin": median(margins) if margins else None}


def main(seed, output, epochs):
    output.mkdir(parents=True, exist_ok=False)
    workflow = Workflow(INSTANCE, DEADLINES)
    actor, diag = fit_teacher(workflow, seed=seed, config={"epochs": epochs},
                              progress=lambda row: print(json.dumps(row), flush=True))
    env, coverage = rollout(workflow, actor)
    schedule = output / f"Montage_1000__seed{seed}.csv"
    env.write_schedule(schedule)
    replayed = replay_schedule(INSTANCE, DEADLINES, schedule)
    if replayed != env.result():
        raise ValueError("The official replay differs from the simulator metrics")
    config = {"input_dim": actor.input_dim, "width": actor.width, "feature_version": FEATURE_VERSION}
    torch.save({"config": config, "model": actor.state_dict()}, output / "model.pt")
    result = {"role": "behavior cloning only", "rl_episodes": 0, "actor": config,
              "teacher_sha256": hashlib.sha256(TEACHER.read_bytes()).hexdigest(),
              "identity": schedule.read_bytes() == TEACHER.read_bytes(),
              "replayed": replayed, **coverage, **diag}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seed": seed, "identity": result["identity"], "replayed": replayed, **coverage}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    args = parser.parse_args()
    main(args.seed, args.out, args.epochs)
