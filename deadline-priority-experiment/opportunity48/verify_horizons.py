"""Independent checks on the saved schedules, per-action forecasts and selection data."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from benchmark.core import Workflow, replay_schedule
from .analyze_horizons import read
from .audit import write
from .horizons import HORIZONS, METHODS, TASKS
from .policy import ROOT, METRICS
from .run import sha


def verify(out):
    protocol = json.loads((out / "protocol.json").read_text())
    for name, digest in protocol["code"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Source mismatch: " + name)
    runs = read(out / "trajectories.csv")
    branches = read(out / "forks.csv")
    checks = dict(trajectories=0, shared=0, forks=0, grid_and_changed_states=0,
                  forecast_values=0, rival_checks=0, originals=0)
    for case in protocol["cases"]:
        seed = str(case["seed"])
        instance = out / "inputs" / f"dev_{TASKS}_{seed}.json"
        paths = instance, instance.with_suffix(".csv")
        workflow = Workflow(*paths)
        rate = [v.price_cent_per_s / v.mips for v in workflow.vms]
        subset = [r for r in branches if r["seed"] == seed]
        shared = {}
        for r in runs:
            if r["seed"] != seed:
                continue
            arm = r["arm"]
            target = "full" if arm == "shared" else arm
            stem = out / "trajectories" / f"{seed}-{arm}"
            check_metrics(paths, stem.with_suffix(".csv"), r)
            checks["shared" if arm == "shared" else "trajectories"] += 1
            actions = read(stem.with_suffix(".csv"))
            count = steps = copies = 0
            with gzip.open(stem.with_suffix(".jsonl.gz"), "rt") as log:
                for step, (line, action) in enumerate(zip(log, actions, strict=True)):
                    row = json.loads(line)
                    if arm == "shared":
                        shared[step] = row
                    n = len(row["ready"]) * len(row["free"])
                    count += n
                    assert all(len(x) == n for x in row["scores"].values())
                    assert all(np.argmax(row["scores"][k]) == v for k, v in row["picks"].items())
                    u, v = divmod(row["picks"][target], len(row["free"]))
                    assert (row["ready"][u], row["free"][v]) == (action["task_id"], action["vm_id"])
                    if not row["probes"]:
                        assert arm not in (*HORIZONS, "shared")
                        continue
                    for i, (calls, vm, value) in enumerate(row["probes"]):
                        rival, best, _ = row["rivals"][i]
                        copies += int(bool(calls))
                        steps += calls
                        limit = HORIZONS.get(arm, 16)
                        assert (calls == 0) == (rival is None)
                        assert 0 <= calls <= limit + 1
                        if calls and vm is None:
                            assert calls == limit + 1
                        if vm is not None:
                            price = rate[workflow.vindex[vm]] - rate[best]
                            size = workflow.tasks[workflow.tindex[rival]].mi
                            scale = np.mean(rate) * np.mean([t.mi for t in workflow.tasks])
                            assert abs(price * size / scale - value) < 1e-8
                        for key, h in HORIZONS.items():
                            if key not in row["forecasts"]:
                                continue
                            prediction = row["forecasts"]["full"][i]
                            if vm is not None and calls <= h + 1:
                                prediction = value
                            assert row["forecasts"][key][i] == prediction
                            checks["forecast_values"] += 1
            assert (count, steps, copies) == tuple(int(r[k]) for k in ("pairs", "rollout_steps", "forks"))
        assert len(shared) == TASKS
        expected = {i for i, row in shared.items() if len(set(row["picks"].values())) > 1
                    or (i % protocol["stride"] == 0 and len(row["scores"]["full"]) > 1)}
        assert expected == {int(r["step"]) for r in subset}
        checks["grid_and_changed_states"] += len(expected)
        with ZipFile(out / f"{seed}.zip") as archive, TemporaryDirectory() as tmp:
            assert len(archive.namelist()) == len(subset)
            schedule = Path(tmp) / "schedule.csv"
            for r in subset:
                schedule.write_bytes(archive.read(r["schedule"]))
                check_metrics(paths, schedule, r)
                checks["forks"] += 1
                step, index = int(r["step"]), int(r["candidate"])
                row = shared[step]
                actions = read(schedule)
                assert (actions[step]["task_id"], actions[step]["vm_id"]) == (r["task"], r["vm"])
                if r["pick_full"] == "1":
                    assert schedule.read_bytes() == (out / "trajectories" / f"{seed}-full.csv").read_bytes()
                    checks["originals"] += 1
                for a in METHODS:
                    assert int(r["pick_" + a]) == (row["picks"][a] == index)
                    assert float(r["score_" + a]) == row["scores"][a][index]
                    assert float(r["forecast_" + a]) == row["forecasts"][a][index]
                rival, best, _ = row["rivals"][index]
                if rival:
                    depth, vm = next((i, x["vm_id"]) for i, x in enumerate(actions[step+1:], 1)
                                     if x["task_id"] == rival)
                    assert r["resolved_at"] == (str(depth) if depth <= 16 else "")
                    actual = (rate[workflow.vindex[vm]] - rate[best]) * workflow.tasks[workflow.tindex[rival]].mi
                    assert abs(actual - float(r["actual_spill"]) * float(r["cents_per_unit"])) < 1e-7
                    checks["rival_checks"] += 1
    assert checks["originals"] == checks["grid_and_changed_states"]
    (out / "verification.json").write_text(json.dumps(checks, indent=2))
    print(checks)


def check_metrics(paths, schedule, row):
    metrics = replay_schedule(*paths, schedule)
    if any(metrics[m] != float(row[m]) for m in (*METRICS, "assignments")):
        raise ValueError("Metric mismatch: " + str(schedule))


def sensitivity(out):
    """Post hoc paired bootstrap. Sample whole DAGs, never individual branches."""
    runs = {(r["seed"], r["arm"]): r for r in read(out / "trajectories.csv")}
    graphs = read(out / "graphs.csv")
    rng = np.random.default_rng(52100)
    indices = rng.integers(0, len(graphs), size=(20000, len(graphs)))
    rows, gains = [], []
    for method in HORIZONS:
        for metric in ("rank_pp", *METRICS):
            values = []
            for g in graphs:
                seed = g["seed"]
                if metric == "rank_pp":
                    value = 100 * (float(g[method]) - float(g["full"]))
                else:
                    ref = float(runs[seed, "full"][metric])
                    value = 100 * (1 - float(runs[seed, method][metric]) / ref)
                values.append(value)
                gains.append(dict(seed=seed, method=method, metric=metric, gain=value))
            x = np.array(values)
            low, high = np.quantile(x[indices].mean(1), [.025, .975])
            loo = (x.sum() - x) / (len(x) - 1)
            rows.append(dict(method=method, metric=metric, mean=x.mean(), median=np.median(x),
                             low=low, high=high, min_loo=loo.min(), max_loo=loo.max()))
    write(out / "sensitivity.csv", rows)
    write(out / "gains.csv", gains)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    target = parser.parse_args().results
    verify(target)
    sensitivity(target)
