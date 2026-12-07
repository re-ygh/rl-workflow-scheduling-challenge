"""Replay the five cohorts, audit the full policy and report paired effects."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import queue_policy as policy
# Import after the policy sets the actor classes used for diagnostic inference.
import diagnose
from analyze import GROUPS, METRICS, PAPER, paired, rows, write
from benchmark import EventDrivenEnv, Workflow
from benchmark.batch_validate import evaluation_plan
from run import episode, np, ROOT

OUT = ROOT / "queue-results"


def rival_probes():
    """Fork a current event, force a pair, then attempt to serve its rival next."""
    results = []
    plan = evaluation_plan(ROOT / "data")
    for group in GROUPS:
        instance, _, seed, name = next(item for item in plan if item[1] == group)
        workflow = Workflow(instance, ROOT / "deadlines" / instance.with_suffix(".csv").name)
        env = EventDrivenEnv(workflow)
        features = policy.run.Features(workflow)
        actor = policy.run.Actor(seed, "full")
        with np.load(OUT / "models/full" / Path(name).with_suffix(".npz")) as saved:
            actor.heads[:] = saved["heads"]
            actor.gate[:] = saved["gate"]

        def probe(live, state, features, _, chosen):
            if len(live.decisions) % 25 or len(state["ready_tasks"]) < 2:
                return
            pairs, task, _, finishes, _, x, context = features.encode(state, "full")
            width = len(state["free_vms"])
            due = features.effective_due[task[::width]]
            matrix = finishes.reshape(-1, width)
            forecast = policy.displacement(matrix, due, state["time_s"]).ravel()
            for index in sorted({chosen, int(forecast.argmax())}):
                rivals = np.argsort(due, kind="stable")
                rival = next(i for i in rivals if i != index // width)
                rival_id = state["ready_tasks"][rival]
                fork = live.fork()
                action = pairs[index]
                next_state = fork.step(action["task_id"], action["vm_id"])
                options = [p for p in next_state["candidates"] if p["task_id"] == rival_id]
                # A ready rival stays ready until scheduled.
                best = min(options, key=lambda p: p["eft_s"])
                fork.step(rival_id, best["vm_id"])
                base = max(0, matrix[rival].min() - due[rival])
                actual = max(0, fork.finish[rival_id] - due[rival]) - base
                weights = actor.score(x, context)[1]
                logits = x @ actor.heads @ weights
                reduced = logits - x[:, 11:] @ (actor.heads[11:] @ weights)
                results.append(dict(group=group, instance=instance.stem, seed=seed,
                                    decision=len(live.decisions)+1, task=action["task_id"],
                                    vm=action["vm_id"], rival=rival_id, chosen=index==chosen,
                                    forecast_s=forecast[index], observed_s=actual,
                                    fork_steps=2, score=logits[index],
                                    choice_changes_without_feature=int(reduced.argmax())!=chosen))
        episode(env, features, actor, False, diagnostics=probe)
    return results


def evaluate():
    baseline = [r for r in rows(ROOT / "reward-timing-results/official/runs.csv") if r["arm"]=="interval"]
    records = {"prior_interval":baseline}
    chance = OUT / "chance" / "metrics.csv"
    if chance.exists():
        records["uniform_chance"] = rows(chance)
    runtime = []
    for arm in policy.run.VARIANTS:
        schedules = OUT / ("schedules" if arm == "full" else "ablations/" + arm)
        output = OUT / ("validated_metrics.csv" if arm=="full" else arm+"_replay.csv")
        subprocess.run([sys.executable,"-B","-m","benchmark.batch_validate","--schedules",str(schedules),
                        "--output",str(output)],cwd=ROOT,check=True)
        validated = rows(output)
        records[arm] = validated
        for row in validated:
            filename = f"{row['instance']}__seed{row['seed']}.json"
            log = json.loads((OUT / "runs" / arm / filename).read_text())
            assert all(np.isclose(float(row[m]),log[m],rtol=1e-12) for m in METRICS)
            runtime.append({k:log[k] for k in ("variant","instance","seed","episodes","train_steps","train_pairs",
                            "gradient_updates","selection_parameters","critic_parameters","train_s","inference_s",
                            "score_ms_mean","score_ms_p95","online_fork_steps")})
    write(OUT/"runtime.csv",runtime)
    write(OUT/"paired.csv",[r for arm, data in records.items() if arm!="full" for r in paired(records["full"],data,arm)])
    groups = []
    for group in GROUPS:
        for i, m in enumerate(METRICS):
            row = dict(group=group, metric=m, published=PAPER[group][i])
            for arm, data in records.items():
                vals = [float(r[m]) for r in data if r["group"]==group]
                row[arm] = np.mean(vals)
                row[arm+"_sd"] = np.std(vals,ddof=1)
            for ref in ("published","prior_interval"):
                row["gain_vs_"+ref] = 100*(row[ref]-row["full"])/row[ref]
            groups.append(row)
    write(OUT/"groups.csv",groups)


def diagnostics():
    write(OUT/"action_coverage.csv",diagnose.check_traces(OUT))
    write(OUT/"child_probes.csv",list(diagnose.forecast_rows(OUT)))
    write(OUT/"rival_probes.csv",rival_probes())


if __name__ == "__main__":
    evaluate()
    diagnostics()



