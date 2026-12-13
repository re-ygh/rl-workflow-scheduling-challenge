"""Uniform feasible-pair behavioral control on the 45 official instance/seed pairs."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark import EventDrivenEnv, Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from analyze import write
from run import ROOT

def main():
    out = ROOT / "pressure-results" / "chance"
    schedules = out / "schedules"
    schedules.mkdir(parents=True, exist_ok=True)
    rows = []
    for instance, group, seed, filename in evaluation_plan(ROOT / "data"):
        deadlines = ROOT / "deadlines" / instance.with_suffix(".csv").name
        env = EventDrivenEnv(Workflow(instance, deadlines))
        rng = np.random.default_rng(seed)
        state = env.observe()
        start = perf_counter()
        while not env.done:
            pairs = state["candidates"]
            pair = pairs[int(rng.integers(len(pairs)))]
            state = env.step(pair["task_id"], pair["vm_id"])
        runtime = perf_counter() - start
        schedule = schedules / filename
        env.write_schedule(schedule)
        measured = replay_schedule(instance, deadlines, schedule)
        assert measured == env.result()
        rows.append(dict(instance=instance.stem, group=group, seed=seed, episodes=0,
                         inference_s=runtime, **measured))
    write(out / "metrics.csv", rows)

if __name__ == "__main__":
    main()

