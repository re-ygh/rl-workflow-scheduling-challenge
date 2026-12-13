"""Reproduce the observed trajectory and measure how score terms affect choices."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines import mineft
from rlsched.train import Trainer


ROOT = Path(__file__).resolve().parent
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
STEM = "Montage_1000__seed42"
BASELINES = {
    "0025": "08-eacr-montage-seed42",
    "0005": "09-eacr-montage-imitation-0005",
}
TERMS = ("imitation", "short", "long", "future")
OBJECTIVES = ("makespan", "energy", "cost", "tardiness")
NOISE = np.zeros((1, 4), dtype=np.float32)


def forward(trainer, decision, scale):
    model = trainer.model
    original = model.imitation_scale
    try:
        model.imitation_scale = scale
        return trainer.batch([decision], NOISE)
    finally:
        model.imitation_scale = original


def score_terms(model, decision, output):
    weights = output["weights"][0]
    mixing = output["mix"][0, 0]
    mean, logvar = output["mean"], output["logvar"]
    correction = model.correction(torch.cat((mean, (0.5 * logvar).exp()), dim=-1))[0]
    objective_values = output["values"][0] * weights
    terms = {
        "imitation": model.imitation_scale
        * model.imitation(torch.from_numpy(decision.observation.pairs[:, -4:].copy())).squeeze(-1),
        "short": ((1 - mixing) * output["short"][0] * weights).sum(-1),
        "long": (mixing * output["long"][0] * weights).sum(-1),
        "future": (mixing * correction * weights).sum(-1),
    }
    return terms, objective_values


def mode_scores(trainer, decision, output, terms):
    scores = output["scores"][0]
    return {
        "no_imitation": forward(trainer, decision, 0)["scores"][0],
        "remove_readout_fixed_anchor": scores - terms["imitation"],
        "imitation_only": terms["imitation"],
        "no_short": scores - terms["short"],
        "no_long": scores - terms["long"],
        "no_future": output["without_future"][0],
        "equal_objectives_fixed_anchor": output["values"][0].mean(-1) + terms["imitation"],
        "no_cost_head_fixed_anchor": scores - output["values"][0, :, 2] * output["weights"][0, 2],
    }


def chosen_pair(state, action):
    pair = state["candidates"][action]
    return pair["task_id"], pair["vm_id"]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    data = np.asarray(values, dtype=float)
    return {
        "mean": float(data.mean()),
        "median": float(np.median(data)),
        "p95": float(np.quantile(data, 0.95)),
        "max": float(data.max()),
    }


def observed_path(trainer, trace, swapped_scale):
    env = EventDrivenEnv(trainer.features.w)
    state = env.observe()
    partial = np.zeros(4)
    memory, previous = trainer.initial_history()
    records = []
    with gzip.open(trace, "rt", encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            decision = trainer.decision(env, state, partial, memory, previous)
            output = trainer.batch([decision], NOISE)
            scores = output["scores"][0]
            weight = float(trainer.model.imitation_scale)
            terms, objective_values = score_terms(trainer.model, decision, output)
            # Use original scores for winners and restrict the rounding check to float32 error.
            torch.testing.assert_close(sum(terms.values()), scores, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(terms["imitation"] + objective_values.sum(-1), scores)
            action = int(scores.argmax())
            logged = event["scores"]
            pairs = [chosen_pair(state, i) for i in range(len(scores))]
            assert pairs == [tuple(row[:2]) for row in logged]
            np.testing.assert_array_equal(scores.numpy(), [row[2] for row in logged])
            assert pairs[action] == (event["selected_task"], event["selected_vm"])

            modes = mode_scores(trainer, decision, output, terms)
            swapped = forward(trainer, decision, swapped_scale)
            modes["swap_scale"] = swapped["scores"][0]
            modes["swap_scale_fixed_anchor"] = scores + (swapped_scale / weight - 1) * terms["imitation"]
            modes["zero_cost_weight_renormalized_fixed_anchor"] = (
                (output["values"][0, :, [0, 1, 3]] * output["weights"][0, [0, 1, 3]]).sum(-1)
                / (1 - output["weights"][0, 2]) + terms["imitation"]
            )
            row = {
                "decision": event["decision_idx"], "candidates": len(scores),
                "winner_task": pairs[action][0], "winner_vm": pairs[action][1],
                "full_selects_minimum_eft": action == mineft.choose(state["candidates"]),
                "forecast_anchor_winner_changed_after_scale_swap":
                    int(output["without_future"][0].argmax()) != int(swapped["without_future"][0].argmax()),
                "full_max_abs_score_change_after_scale_swap": float((scores - modes["swap_scale"]).abs().max()),
                "mix": float(output["mix"][0, 0]),
            }
            for name, result in modes.items():
                row[f"{name}_changes_choice"] = int(result.argmax()) != action
            for name, values in zip(OBJECTIVES, objective_values.T):
                row[f"{name}_weight"] = float(output["weights"][0, OBJECTIVES.index(name)])
                row[f"{name}_spread"] = float(values.max() - values.min())
            for name, values in terms.items():
                row[f"{name}_spread"] = float(values.max() - values.min())
            runner = action
            if len(scores) > 1:
                remaining = scores.clone()
                remaining[action] = -torch.inf
                runner = int(remaining.argmax())
            row["winner_margin"] = float(scores[action] - scores[runner])
            row["swap_winner_margin"] = float(modes["swap_scale"][action] - modes["swap_scale"][runner])
            for name, values in terms.items():
                row[f"{name}_margin"] = float(values[action] - values[runner])
            for name, values in zip(OBJECTIVES, objective_values.T):
                row[f"{name}_objective_margin"] = float(values[action] - values[runner])
            for prefix, after in (
                ("original", scores),
                ("swapped", modes["swap_scale"]),
            ):
                row[f"{prefix}_winner_is_strict"] = (
                    len(scores) > 1 and int((after == after.max()).sum()) == 1
                )
            records.append(row)
            memory, previous = trainer.history(output)
            partial += trainer.features.increment(partial, state["candidates"][action])
            state = env.step(*pairs[action])
    assert env.done and len(records) == 1000
    return records, env.result()


def rollout(trainer, mode, destination):
    env = EventDrivenEnv(trainer.features.w)
    state = env.observe()
    partial = np.zeros(4)
    memory, previous = trainer.initial_history()
    while not env.done:
        decision = trainer.decision(env, state, partial, memory, previous)
        if mode == "no_imitation":
            output = forward(trainer, decision, 0)
            scores = output["scores"][0]
        else:
            output = trainer.batch([decision], NOISE)
            if mode == "no_future":
                scores = output["without_future"][0]
            else:
                pairs = torch.from_numpy(decision.observation.pairs[:, -4:].copy())
                scores = trainer.model.imitation(pairs).squeeze(-1)
        action = int(scores.argmax())
        memory, previous = trainer.history(output)
        partial += trainer.features.increment(partial, state["candidates"][action])
        state = env.step(*chosen_pair(state, action))
    env.write_schedule(destination)
    result = replay_schedule(INSTANCE, DEADLINES, destination)
    assert result == env.result()
    return result


@torch.no_grad()
def main(output):
    output.mkdir()
    summary = {}
    for label, folder in BASELINES.items():
        start = perf_counter()
        source = ROOT.parent / folder
        checkpoint = source / "full/models" / f"{STEM}.pt"
        trace = source / "full/evidence" / f"{STEM}.jsonl.gz"
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        trainer = Trainer(Workflow(INSTANCE, DEADLINES), saved["config"], 42, "full", lambda _: None)
        trainer.model.load_state_dict(saved["model"], strict=True)
        trainer.refresh_graph()
        changed_scale = 0.005 if label == "0025" else 0.025
        rows, original = observed_path(trainer, trace, changed_scale)
        schedule = source / "full/schedules" / f"{STEM}.csv"
        assert replay_schedule(INSTANCE, DEADLINES, schedule) == original
        write_rows(output / f"decisions_{label}.csv", rows)
        competing = [row for row in rows if row["candidates"] > 1]
        changes = {
            key: sum(row[key] for row in competing)
            for key in rows[0]
            if key.endswith("_changes_choice") or key.endswith("_strict") or "_changed_" in key
        }
        stats = {
            key: distribution([row[key] for row in competing])
            for key in rows[0]
            if key.endswith(("_margin", "_spread", "_weight")) or key in
            ("mix", "full_max_abs_score_change_after_scale_swap")
        }
        policy_metrics = {"original": original}
        for mode in ("no_imitation", "imitation_only", "no_future"):
            policy_metrics[mode] = rollout(trainer, mode, output / f"{label}_{mode}.csv")
        summary[label] = {
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
            "decisions": len(rows),
            "competing_decisions": len(competing),
            "full_selects_minimum_eft_on_observed_states":
                sum(row["full_selects_minimum_eft"] for row in competing),
            "counts": changes,
            "score_stats": stats,
            "closed_loop_metrics": policy_metrics,
            "analysis_wall_s": perf_counter() - start,
        }
        print(label, changes, policy_metrics, flush=True)
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    main(parser.parse_args().out)
