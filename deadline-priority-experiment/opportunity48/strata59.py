"""Experiment 59: paired DAG bootstrap and exact signed-rank inference."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
TOL = 1e-8  # Raw-unit tolerance used by verify_cycle for descriptive win counts.
SEEDS = list(range(59001, 59037))
ARMS = ("full", "cost", "safe", "previous", "learned")
STRATA = list(product(("uniform", "heavy_tail", "narrow"), (0.5, 3, 10)))


def signed_rank(values):
    """Drop exact zero gains. Integer doubled midranks preserve ties in the null."""
    differences = sorted((abs(x), x > 0) for x in values if x != 0)
    n = len(differences)
    positive = 0
    counts = [1]
    i = 0
    while i < n:
        j = i + 1
        while j < n and differences[j][0] == differences[i][0]:
            j += 1
        rank = i + 1 + j
        for _, plus in differences[i:j]:
            if plus:
                positive += rank
            # Each sign assignment either adds this rank or leaves the sum unchanged.
            counts.extend([0] * rank)
            for k in range(len(counts) - 1, rank - 1, -1):
                counts[k] += counts[k - rank]
        i = j
    negative = n * (n + 1) - positive
    tail = min(positive, negative)
    p = min(1., 2 * sum(counts[:tail + 1]) / (2 ** n))
    return dict(nonzero=n, w_plus=positive / 2, w_minus=negative / 2, p=p)


def holm(tests):
    """Control the family of four learned-vs-full tests only."""
    adjusted = 0.
    for i, test in enumerate(sorted(tests.values(), key=lambda item: item["p"])):
        adjusted = min(1., max(adjusted, (len(tests) - i) * test["p"]))
        test["holm"] = adjusted
        test["positive"] = test["w_plus"] > test["w_minus"] and adjusted < .05


def load_runs(out):
    plan = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    cases = [tuple(case) for case in plan["cases"]]
    if (plan["number"] != 59 or plan["seeds"] != SEEDS or cases != STRATA * 4
            or sorted(plan["arms"]) != sorted(ARMS)):
        raise ValueError("Expected four complete blocks of experiment 59")
    with (out / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    table = {(int(r["seed"]), r["arm"]): r for r in rows}
    if len(rows) != len(table) or set(table) != set(product(SEEDS, ARMS)):
        raise ValueError("Missing, duplicate or unexpected seed/arm")
    for (seed, _), r in table.items():
        if r["profile"] != STRATA[(seed - SEEDS[0]) % 9][0]:
            raise ValueError(f"Unexpected profile at {seed}")
    data = {a: np.array([[float(table[s, a][k]) for k in METRICS] for s in SEEDS])
            for a in ARMS}
    if any(not np.isfinite(x).all() or (x < 0).any() for x in data.values()):
        raise ValueError("Expected finite nonnegative metrics")
    return data


def analyze(out):
    data = load_runs(out)
    rng = np.random.default_rng(59000)
    # One index matrix shared by all metrics and arms. Each row samples four
    # replicates of every profile/communication combination, retaining pairs.
    indices = (9 * rng.integers(0, 4, size=(20000, 9, 4))
               + np.arange(9)[None, :, None]).reshape(20000, 36)
    same = [s for s in SEEDS if (out / "paths" / f"{s}-safe.csv").read_bytes()
            == (out / "paths" / f"{s}-learned.csv").read_bytes()]
    comparisons, tests = {}, {}
    for arm in ARMS[1:]:
        delta = data["full"] - data[arm]
        losses = np.any(delta < -TOL, axis=1)
        wins = (delta[:, 2] > TOL) & ~losses
        stats = dict(joint_wins=int(wins.sum()), joint_losses=int(losses.sum()),
                     clean_ties=int((~wins & ~losses).sum()),
                     loss_seeds=[s for s, bad in zip(SEEDS, losses) if bad])
        for i, metric in enumerate(METRICS):
            base, diff = data["full"][:, i], delta[:, i]
            valid = base > 0
            gains = 100 * diff[valid] / base[valid]
            # If any percentage is undefined, do not claim a complete
            # 36-graph interval for that metric. Keep raw deltas and test n.
            low, high = None, None
            if valid.all():
                low, high = np.quantile(gains[indices].mean(axis=1), [.025, .975]).tolist()
            stats[metric] = dict(mean_pct=float(gains.mean()) if gains.size else None,
                                 median_pct=float(np.median(gains)) if gains.size else None,
                                 pct_n=len(gains), low=low, high=high,
                                 wins=int((diff > TOL).sum()), losses=int((diff < -TOL).sum()),
                                 ties=int((np.abs(diff) <= TOL).sum()),
                                 zero_base_deltas={s: float(d) for s, d, ok in zip(SEEDS, diff, valid)
                                                   if not ok})
            if arm == "learned":
                tests[metric] = signed_rank(gains)
        comparisons[arm] = stats
    holm(tests)
    report = dict(bootstrap_seed=59000, replicates=len(indices), n=len(SEEDS),
                  safe_identical=len(same), safe_identical_seeds=same,
                  vs_full=comparisons, learned_vs_full=tests)
    (out / "strata.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    analyze(parser.parse_args().results)
