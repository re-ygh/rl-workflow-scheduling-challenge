"""Train a gain/loss-separated logistic terminal scorer, using frozen 54/55 splits."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .cycle import main
from .learn56 import Ranker, examples, features, probability
from .policy import ROOT
from .run import sha
from .soft55 import advantages, complete, soft_window

OLD = ROOT / "docs/experiments/56-learned-tail/results/ranker.json"


def separate(x):
    # Reconstruct the first continuous transform of the relative improvement.
    small = np.tanh(10000 * np.sinh(x[:, 1:5]))
    z = np.column_stack((np.tanh(x[:, 1:5]), x[:, 5:], small))
    return np.column_stack((x[:, 0], np.maximum(z, 0.), np.maximum(-z, 0.)))


def fit():
    start = perf_counter()
    hashes = {}
    train = list(examples("54-tail", hashes))
    tune = list(examples("55-soft-tail", hashes))
    x, y = [np.concatenate([np.delete(row[i], row[2], axis=0) for row in train]) for i in (0, 1)]
    x = separate(x)
    if not 0 < y.sum() < len(y):
        raise ValueError("Missing class")
    weights = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    beta = np.zeros(x.shape[1])
    for _ in range(1200):
        grad = x.T @ (weights * (probability(x @ beta) - y))
        beta -= .15 * (grad + .002 * beta)
    table = []
    for alpha in (0., .1, .3, 1., 3., 10.):
        good = bad = 0
        for inputs, labels, ref, base, weight in tune:
            pick = (base + 4 * alpha * weight * probability(separate(inputs) @ beta)).argmax()
            if pick != ref:
                if labels[pick]:
                    good += 1
                else:
                    bad += 1
        table.append(dict(alpha=alpha, good=good, bad=bad, objective=good-3*bad))
    winner = max(table, key=lambda r: r["objective"])
    return dict(beta=beta.tolist(), alpha=winner["alpha"], tuning=table, train_n=len(y),
                train_positive=int(y.sum()), sources=hashes, previous=sha(OLD),
                updates=1200, wall_s=perf_counter()-start)


@dataclass
class Asymmetric:
    beta: list
    alpha: float
    previous: Ranker
    size: int = 17

    def __call__(self, policy, theta, env, state, full, weights, spill, arm):
        args = policy, theta, env, state, full, weights, spill
        if arm == "previous":
            return self.previous(*args, "learned")
        if arm != "learned" or policy.n - len(env.decisions) > self.size:
            return soft_window(*args, arm, self.size)
        data = complete(policy, theta, env, state, spill)
        terminal = np.array([f["terminal"] for f in data])
        probs = probability(separate(features(terminal, full.argmax())) @ self.beta)
        for f, p in zip(data, probs, strict=True):
            f["probability"] = float(p)
        cost = full + advantages(policy, theta, weights, full, data)[:, 2]
        return full + self.alpha * 4. * weights[2] * probs, cost, data


def ranker(model):
    old = json.loads(OLD.read_text())
    return Asymmetric(model["beta"], model["alpha"], Ranker(old["beta"], old["alpha"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    model = fit()
    main(ranker(model), ("tail54", "soft55", "learn56", "asym57"))
    (args.out / "ranker.json").write_text(json.dumps(model, indent=2))
