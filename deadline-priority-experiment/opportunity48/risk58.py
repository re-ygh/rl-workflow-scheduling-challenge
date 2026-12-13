"""Conjunctive soft prediction with per-objective class balancing."""
import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .asym57 import ranker
from .cycle import main
from .learn56 import probability
from .policy import ROOT
from .run import sha
from .soft55 import advantages, complete, soft_window

PREVIOUS = ROOT / "docs/experiments/57-asymmetric/results/ranker.json"
MODULES = ("tail54", "soft55", "learn56", "asym57", "risk58")


def transform(terminal, ref):
    delta = terminal[ref] - terminal
    x = delta / np.maximum(terminal[ref], 1.)
    z = np.tanh(x[:, :, None] * np.array([1e2, 1e4, 1e6, 1e8]))
    return np.concatenate((np.ones((*x.shape, 1)), np.maximum(z, 0.), np.maximum(-z, 0.)), axis=2)


def classify(x, beta):
    return probability(np.einsum("nmf,mf->nm", x, beta))


def records(name, sources):
    folder = ROOT / "docs/experiments" / name / "results/paths"
    files = sorted(folder.glob("*-safe.jsonl.gz"))
    if len(files) != 9:
        raise ValueError("Missing training or tuning graphs")
    for f in files:
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
        with gzip.open(f, "rt") as trace:
            for row in map(json.loads, trace):
                if not any(row["rollout"]):
                    continue
                y = np.array([p["terminal"] for p in row["predictions"]])
                ref = row["base_pick"]
                gains = y[ref] - y
                labels = gains >= 0.
                labels[:, 2] = gains[:, 2] > 1e-8
                yield transform(y, ref), labels, ref, np.array(row["current"]), row["weights"][2]


def fit():
    start = perf_counter()
    sources = {}
    train = list(records("54-tail", sources))
    tune = list(records("55-soft-tail", sources))
    x, y = [np.concatenate([np.delete(row[i], row[2], axis=0) for row in train]) for i in (0, 1)]
    if np.any(y.all(0) | ~y.any(0)):
        raise ValueError("A binary head lacks examples")
    weights = np.where(y, .5/y.sum(0), .5/(~y).sum(0))
    beta = np.zeros(x.shape[1:])
    for _ in range(1200):
        grad = np.einsum("nmf,nm->mf", x, weights * (classify(x, beta) - y))
        beta -= .15 * (grad + .002 * beta)
    table = []
    for alpha in (0., .1, .3, 1., 3., 10.):
        good = bad = 0
        for inputs, labels, ref, base, weight in tune:
            pick = (base + 4 * weight * alpha * classify(inputs, beta).min(axis=1)).argmax()
            if pick != ref:
                if labels[pick].all():
                    good += 1
                else:
                    bad += 1
        table.append(dict(alpha=alpha, good=good, bad=bad, objective=good-3*bad))
    winner = max(table, key=lambda r: r["objective"])
    return dict(beta=beta.tolist(), alpha=winner["alpha"], tuning=table, train_n=len(y),
                train_positive=y.sum(0).tolist(), sources=sources, previous=sha(PREVIOUS),
                updates=1200, wall_s=perf_counter()-start)


@dataclass
class Risk:
    beta: list
    alpha: float
    size: int = 17
    previous: object = None

    def __call__(self, policy, theta, env, state, full, weights, spill, arm):
        args = policy, theta, env, state, full, weights, spill
        if arm == "previous":
            return self.previous(*args, "learned")
        if arm != "learned" or policy.n - len(env.decisions) > self.size:
            return soft_window(*args, arm, self.size)
        data = complete(policy, theta, env, state, spill)
        terminal = np.array([f["terminal"] for f in data])
        heads = classify(transform(terminal, full.argmax()), self.beta)
        for f, probs in zip(data, heads, strict=True):
            f["heads"] = probs.tolist()
        cash = full + advantages(policy, theta, weights, full, data)[:, 2]
        return full + self.alpha * 4. * weights[2] * heads.min(axis=1), cash, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    model = fit()
    previous = ranker(json.loads(PREVIOUS.read_text()))
    main(Risk(model["beta"], model["alpha"], previous=previous), MODULES)
    (args.out / "ranker.json").write_text(json.dumps(model, indent=2))
