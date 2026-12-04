"""Join archived comparators to replayed reservation-policy outcomes."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import multi_rival as policy
from analyze import GROUPS, METRICS, PAPER, key, paired, rows, write
from benchmark import EventDrivenEnv, Workflow
from benchmark.batch_validate import evaluation_plan
from run import ROOT, np


def summarize(out):
    replay = out / "validated_metrics.csv"
    subprocess.run([sys.executable, "-B", "-m", "benchmark.batch_validate", "--schedules",
                    str(out / "schedules"), "--output", str(replay)], check=True)
    full = rows(replay)
    pressure = rows(ROOT / "pressure-results/validated_metrics.csv")
    interval = [r for r in rows(ROOT / "reward-timing-results/official/runs.csv") if r["arm"] == "interval"]
    for arm in (pressure, interval):
        if {key(r) for r in full} != {key(r) for r in arm}:
            raise ValueError("Mismatched schedule identifiers")
    table = []
    for group in GROUPS:
        for index, metric in enumerate(METRICS):
            values = {}
            for label, cohort in (("new", full), ("exposure", pressure), ("interval", interval)):
                sample = np.array([float(r[metric]) for r in cohort if r["group"] == group])
                values[label] = sample.mean()
                values[label + "_sd"] = sample.std(ddof=1)
            values["printed"] = PAPER[group][index]
            write_row = dict(group=group, metric=metric, **values)
            for ref in ("exposure", "interval", "printed"):
                write_row["gain_vs_" + ref] = 100 * (1 - values["new"] / values[ref]) if values[ref] else ""
            table.append(write_row)
    write(out / "groups.csv", table)
    write(out / "paired.csv", paired(full, pressure, "exposure") + paired(full, interval, "interval"))


def audit(out, count, penalty):
    evidence = []
    directory = out / "reservation_forecasts"
    directory.mkdir(exist_ok=True)
    for instance, group, seed, name in evaluation_plan(ROOT / "data"):
        stem = Path(name).stem
        workflow = Workflow(instance, ROOT / "deadlines" / instance.with_suffix(".csv").name)
        env = EventDrivenEnv(workflow)
        estimator = policy.MultiRivalFeatures(workflow, count)
        estimator.reset()
        actor = policy.MultiRivalActor(seed, "full", penalty)
        with np.load(out / "models/full" / (stem + ".npz")) as stored:
            actor.heads[:] = stored["heads"]
            actor.gate[:] = stored["gate"]
        state = env.observe()
        selected_changes = pairs_total = decisions = positive = 0
        with gzip.open(out / "traces" / (stem + ".jsonl.gz"), "rt") as recorded, gzip.open(
                directory / (stem + ".jsonl.gz"), "wt", compresslevel=3) as export:
            for line in recorded:
                trace = json.loads(line)
                pairs, tasks, vms, finish, _, features, context = estimator.encode(state, "full")
                scores, weights, _ = actor.score(features, context)
                expected = [(p["task_id"], p["vm_id"]) for p in pairs]
                assert expected == [(p[0], p[1]) for p in trace["pairs"]]
                np.testing.assert_allclose(scores, [p[2] for p in trace["pairs"]], atol=1e-10)
                np.testing.assert_allclose(weights, trace["weights_M_E_C_L"], atol=1e-12)
                chosen = int(scores.argmax())
                assert chosen == trace["selected_index"]
                assert tuple(trace["selected_pair"]) == expected[chosen]
                reduced = scores - features[:, 11] * (actor.heads[11] @ weights)
                selected_changes += int(reduced.argmax()) != chosen
                loss = np.expm1(features[:, 11]) * estimator.time_scale
                positive += int(np.count_nonzero(loss > 1e-9))
                decisions += 1
                pairs_total += len(pairs)
                export.write(json.dumps({"decision": decisions, "rival_overrun_s": loss.tolist()},
                                        separators=(",", ":")) + "\n")
                estimator.update(tasks[chosen], vms[chosen], finish[chosen])
                state = env.step(*expected[chosen])
        assert env.done and decisions == len(workflow.tasks)
        evidence.append(dict(group=group, instance=instance.stem, seed=seed, decisions=decisions,
                             scored=pairs_total, positive_forecasts=positive, choices_changed=selected_changes))
    write(out / "reservation_audit.csv", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--penalty", type=float, required=True)
    args = parser.parse_args()
    summarize(args.output)
    audit(args.output, args.count, args.penalty)


if __name__ == "__main__":
    main()

