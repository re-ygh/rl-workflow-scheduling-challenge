"""Recompute development study effects, prediction errors and DAG-level sensitivity."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .audit import write
from .policy import METRICS, ROOT
from .run import sha


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def errors(out, run):
    rows = []
    trace = out / "paths" / (run["seed"] + "-" + run["arm"] + ".jsonl.gz")
    with gzip.open(trace, "rt") as stream:
        for r in map(json.loads, stream):
            k = r["pick"]
            forecast = r["predictions"][k]
            if r["base_pick"] != int(np.argmax(r["current"])) or r["cash_pick"] != int(np.argmax(r["cash"])):
                raise ValueError("Reference pick mismatch")
            if [f["steps"] for f in r["predictions"]] != r["rollout"]:
                raise ValueError("Forecast records missing")
            actual = r["actual_cost"]
            cost = None if actual is None else (forecast["cost"] - actual) * r["cents_per_unit"]
            late = None if forecast["late"] is None else forecast["late"] - r["actual_late"]
            rows.append(dict(seed=run["seed"], arm=run["arm"], step=r["step"],
                             current=r["base_pick"], cash=r["cash_pick"], pick=k,
                             error_cents=cost, error_late_s=late, ready=len(r["ready"]),
                             unresolved=forecast["unresolved"]))
    return rows


def summarize(out):
    protocol = json.loads((out / "protocol.json").read_text())
    for path, digest in protocol["code"].items():
        if sha(ROOT / path) != digest:
            raise ValueError("Source changed: " + path)
    verified = json.loads((out / "verification.json").read_text())
    seeds = protocol["seeds"]
    runs = read(out / "runs.csv")
    table = {(int(r["seed"]), r["arm"]): r for r in runs}
    rng = np.random.default_rng(100000 + protocol["number"])
    sample = rng.integers(0, len(seeds), size=(20000, len(seeds)))
    gains, decisions, report = [], [], {}
    for arm in protocol["arms"]:
        cases = [table[s, arm] for s in seeds]
        choices = [r for c in cases for r in errors(out, c)]
        decisions.extend(choices)
        stats = dict(ms=1000 * sum(float(c["inference_s"]) for c in cases) / len(choices),
                     steps=sum(int(c["rollout_steps"]) for c in cases),
                     changes=sum(r["pick"] != r["current"] for r in choices),
                     vs_cash=sum(r["pick"] != r["cash"] for r in choices))
        for key in ("error_cents", "error_late_s"):
            values = [abs(r[key]) for r in choices if r[key] is not None]
            stats[key] = mean(values) if values else None
            stats[key + "_n"] = len(values)
        report[arm] = stats
        if arm == "full":
            continue
        for metric in METRICS:
            values = []
            for seed, c in zip(seeds, cases, strict=True):
                base = float(table[seed, "full"][metric])
                delta = base - float(c[metric])
                pct = 100 * delta / base if base else None
                gains.append(dict(arm=arm, seed=seed, profile=c["profile"], metric=metric,
                                  full=base, observed=float(c[metric]), delta=delta, pct=pct))
                values.append(pct)
            recorded = verified["vs_full"][arm][metric]
            if None not in values:
                x = np.array(values)
                if not np.isclose(x.mean(), recorded["mean_pct"]):
                    raise ValueError("Verifier disagrees")
                low, high = np.quantile(x[sample].mean(1), [.025, .975])
                loo = (x.sum() - x) / (len(x) - 1)
                stats[metric] = dict(**recorded, low=low, high=high,
                                     min_loo=loo.min(), max_loo=loo.max())
            else:
                stats[metric] = dict(**recorded, low=None, high=None)
        stats["joint"] = verified["vs_full"][arm]["joint_wins"]
    write(out / "gains.csv", gains)
    write(out / "decisions.csv", decisions)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    summarize(parser.parse_args().results)
