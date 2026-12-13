"""Check child forecasts against bounded replays on independent simulator forks."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from run import Actor, DEFAULT, EventDrivenEnv, Features, ROOT, Workflow, episode, np
from benchmark.batch_validate import evaluation_plan

HORIZON = 32
GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")


def forecast_rows(out):
    plan = evaluation_plan(ROOT / "data")
    for group in GROUPS:
        instance, _, seed, name = next(item for item in plan if item[1] == group)
        stem = Path(name).stem
        workflow = Workflow(instance, ROOT / "deadlines" / (instance.stem + ".csv"))
        model = Actor(seed, "full")
        with np.load(out / "models" / "full" / (stem + ".npz"), allow_pickle=False) as saved:
            model.heads[:] = saved["heads"]
            model.gate[:] = saved["gate"]
        rows = []
        env = EventDrivenEnv(workflow)
        features = Features(workflow)
        n = len(workflow.tasks)
        milestones = {int(n * p) for p in (0.0, 0.15, 0.33, 0.5, 0.66, 0.8)}

        def sample(live, state, features, forecasts, chosen):
            if len(live.decisions) not in milestones:
                return
            pairs, ti, vi, finishes, _, _, _ = features.encode(state, "full")
            available = [i for i, t in enumerate(ti) if features.children[t]]
            if not available:
                return
            first = chosen if chosen in available else available[0]
            alternatives = [i for i in available if i != first and ti[i] == ti[first]]
            if not alternatives:
                alternatives = [i for i in available if i != first]
            selected = [first]
            if alternatives:
                selected.append(max(alternatives, key=lambda i: abs(forecasts[i, 0] - forecasts[first, 0])))
            for index in selected:
                t = ti[index]
                pair = pairs[index]
                targets = [workflow.task_ids[c] for c, _ in features.children[t]]
                before = len(live.decisions)
                fork = live.fork()
                next_state = fork.step(pair["task_id"], pair["vm_id"])
                steps = 1
                while any(child not in fork.finish for child in targets) and steps < HORIZON:
                    if fork.done:
                        break
                    action = min(next_state["candidates"], key=lambda p: (
                        p["eft_s"], p["immediate_tardiness_s"], p["task_id"], p["vm_id"]
                    ))
                    next_state = fork.step(action["task_id"], action["vm_id"])
                    steps += 1
                assert len(live.decisions) == before
                simple = features.forecast(t, vi[index:index + 1], finishes[index:index + 1],
                                           state["time_s"], "simple_forecast", {})[0]
                observed = all(child in fork.finish for child in targets)
                row = {
                    "group": group, "instance": instance.stem, "seed": seed, "decision": before + 1,
                    "task": pair["task_id"], "vm": pair["vm_id"], "selected_by_actor": index == chosen,
                    "children": len(targets), "fork_steps": steps, "observed": observed,
                    "full_s": forecasts[index, 0], "simple_s": simple[0],
                    "reference_s": max(fork.finish[c] for c in targets) - live.time if observed else "",
                }
                rows.append(row)

        episode(env, features, model, training=False, diagnostics=sample)
        yield from rows


def check_traces(out):
    audits = []
    for instance, group, seed, name in evaluation_plan(ROOT / "data"):
        with (out / "schedules" / name).open(newline="", encoding="utf-8") as stream:
            schedule = list(csv.DictReader(stream))
        trace = out / "traces" / (Path(name).stem + ".jsonl.gz")
        workflow = Workflow(instance, ROOT / "deadlines" / (instance.stem + ".csv"))
        replay_env = EventDrivenEnv(workflow)
        replay_state = replay_env.observe()
        max_mips = max(vm.mips for vm in workflow.vms)
        time_scale = max(1.0, float(np.median([task.mi / max_mips for task in workflow.tasks])))
        model_path = out / "models" / "full" / (Path(name).stem + ".npz")
        with np.load(model_path, allow_pickle=False) as saved:
            # The deadline-priority actor appends its urgency feature after these three forecasts.
            forecast_heads = saved["heads"][7:10].copy()
        weights, max_pairs, total_pairs, count = [], 0, 0, 0
        occupancy_pairs, occupancy_events, forecast_flips = 0, 0, 0
        with gzip.open(trace, "rt", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                count += 1
                assert r["decision"] == count
                assert r["feasible"] == r["scored"] == len(r["pairs"])
                assert r["scored"] == len(r["ready_tasks"]) * len(r["free_vms"])
                assert r["ready_tasks"] == replay_state["ready_tasks"]
                assert r["free_vms"] == replay_state["free_vms"]
                assert r["masked"] == 0
                expected = [(t, v) for t in r["ready_tasks"] for v in r["free_vms"]]
                assert [tuple(pair[:2]) for pair in r["pairs"]] == expected
                chosen = max(range(len(expected)), key=lambda i: r["pairs"][i][2])
                assert chosen == r["selected_index"]
                actual = schedule[count - 1]
                assert list(expected[chosen]) == r["selected_pair"] == [actual["task_id"], actual["vm_id"]]
                assert abs(float(actual["event_s"]) - r["event_s"]) < 1e-8
                assert abs(replay_state["time_s"] - r["event_s"]) < 1e-8
                replay_state = replay_env.step(actual["task_id"], actual["vm_id"])
                candidate_data = np.asarray([p[2:] for p in r["pairs"]])
                assert np.isfinite(candidate_data).all()
                weights.append(r["weights_M_E_C_L"])
                assert abs(sum(weights[-1]) - 1) < 1e-12 and min(weights[-1]) >= 0.05
                positives = np.count_nonzero(candidate_data[:, -1] > 1e-9)
                occupancy_pairs += int(positives)
                occupancy_events += bool(positives)
                forecast_contribution = np.log1p(candidate_data[:, 1:] / time_scale) @ forecast_heads @ weights[-1]
                zero_forecast_choice = int((candidate_data[:, 0] - forecast_contribution).argmax())
                forecast_flips += zero_forecast_choice != chosen
                max_pairs = max(max_pairs, r["scored"])
                total_pairs += r["scored"]
        assert count == len(schedule) and replay_env.done
        widths = np.ptp(weights, axis=0)
        audits.append({
            "instance": instance.stem, "group": group, "seed": seed, "decisions": count,
            "max_pairs": max_pairs, "total_pairs": total_pairs,
            "occupancy_positive_pairs": occupancy_pairs, "occupancy_positive_events": occupancy_events,
            "full_actor_forecast_zeroed_choice_changes": forecast_flips,
            **{f"range_{metric}": x for metric, x in zip("MECL", widths)},
        })
    return audits


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    output = args.output
    rows = list(forecast_rows(output))
    audits = check_traces(output)
    write(output / "counterfactual_diagnostics.csv", rows)
    write(output / "action_coverage.csv", audits)
    print(f"Audited {len(audits)} traces and {sum(r['decisions'] for r in audits)} decisions")
    print(f"Ran {len(rows)} diagnostic forks and {sum(r['fork_steps'] for r in rows)} fork steps")


if __name__ == "__main__":
    main()
