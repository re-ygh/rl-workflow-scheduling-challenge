"""Compare point forecasts with independently forked rival continuations."""
import argparse
from pathlib import Path

from analyze import GROUPS, write
from benchmark import EventDrivenEnv, Workflow
from benchmark.batch_validate import evaluation_plan
from multi_rival import MultiRivalActor, MultiRivalFeatures
from queue_displacement import displacement
from run import ROOT, episode, np


def sample(out, penalty):
    plan = evaluation_plan(ROOT / "data")
    for group in GROUPS:
        instance, _, seed, name = next(row for row in plan if row[1] == group)
        workflow = Workflow(instance, ROOT / "deadlines" / instance.with_suffix(".csv").name)
        env = EventDrivenEnv(workflow)
        actor = MultiRivalActor(seed, "full", penalty)
        features = MultiRivalFeatures(workflow, 1)
        with np.load(out / "models/full" / Path(name).with_suffix(".npz")) as stored:
            actor.heads[:] = stored["heads"]
            actor.gate[:] = stored["gate"]
        probes = []
        def observe(live, state, estimator, _forecasts, selected):
            if len(live.decisions) % 25 or len(state["ready_tasks"]) < 2:
                return
            pairs, tasks, vms, finish, _, design, _ = estimator.encode(state, "full")
            width = len(state["free_vms"])
            ready = tasks[::width]
            due = estimator.effective_due[ready]
            positions = np.argsort(due, kind="stable")[:2]
            new = np.expm1(design[:, 11]) * estimator.time_scale
            old = displacement(finish.reshape(-1, width), due, state["time_s"]).ravel()
            for index in sorted({selected, int(new.argmax()), int(old.argmax())}):
                rival_pos = positions[1] if positions[0] == index // width else positions[0]
                rival_id = state["ready_tasks"][rival_pos]
                before = finish.reshape(-1, width)[rival_pos].min()
                fork = live.fork()
                new_state = fork.step(pairs[index]["task_id"], pairs[index]["vm_id"])
                alternative = min((p for p in new_state["candidates"] if p["task_id"] == rival_id),
                                  key=lambda p: p["eft_s"])
                fork.step(rival_id, alternative["vm_id"])
                observed = max(0.0, fork.finish[rival_id] - due[rival_pos]) - max(0.0, before - due[rival_pos])
                # Both forecasts are evaluated relative to the same best currently free VM.
                rival = ready[rival_pos]
                arrivals = np.full(estimator.m, state["time_s"])
                for parent, transfer in estimator.parents[rival]:
                    arrivals = np.maximum(arrivals, estimator.assigned_finish[parent] +
                                          transfer[estimator.assigned_vm[parent]])
                free_after = estimator.available.copy()
                free_after[vms[index]] = finish[index]
                projected = (np.maximum(arrivals, free_after) + estimator.duration[rival]).min()
                new_common = max(0.0, projected - due[rival_pos]) - max(0.0, before - due[rival_pos])
                probes.append(dict(group=group, instance=instance.stem, seed=seed, decision=len(live.decisions)+1,
                                   candidate=index, chosen=index==selected, rival=rival_id, old_s=old[index],
                                   marginal_policy_s=new[index], comparable_new_s=new_common, observed_s=observed,
                                   fork_steps=2))
        episode(env, features, actor, False, diagnostics=observe)
        yield from probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--penalty", type=float, default=4.0)
    args = parser.parse_args()
    write(args.output / "reservation_probes.csv", list(sample(args.output, args.penalty)))

