"""Learn a continuous terminal opportunity score on previous development data."""
import argparse
import gzip
import json
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .cycle import main
from .policy import ROOT
from .run import sha
from .soft55 import soft_window, complete


def features(terminal, reference):
    """Relative improvements, with a bounded direction signal at two scales."""
    delta = terminal[reference] - terminal
    relative = delta / np.maximum(1., terminal[reference])
    return np.column_stack([np.ones(len(delta)), np.arcsinh(100 * relative),
                            np.tanh(100 * relative), np.tanh(10000 * relative)])


def probability(z):
    return 1. / (1. + np.exp(-np.clip(z, -40., 40.)))


def examples(name, hashes):
    folder = ROOT / "docs/experiments" / name / "results/paths"
    traces = sorted(folder.glob("*-safe.jsonl.gz"))
    if len(traces) != 9:
        raise ValueError("Incomplete development block")
    for path in traces:
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
        with gzip.open(path, "rt") as log:
            for row in map(json.loads, log):
                if not any(row["rollout"]):
                    continue
                terminal = np.array([item["terminal"] for item in row["predictions"]])
                ref = row["base_pick"]
                delta = terminal[ref] - terminal
                y = (delta[:, 2] > 1e-8) & (delta >= 0.).all(axis=1)
                yield features(terminal, ref), y, ref, np.array(row["current"]), row["weights"][2]


def fit():
    start = perf_counter()
    hashes = {}
    learn = list(examples("54-tail", hashes))
    tune = list(examples("55-soft-tail", hashes))
    x, y = [np.concatenate([np.delete(row[i], row[2], axis=0) for row in learn]) for i in (0, 1)]
    if not 0 < y.sum() < len(y):
        raise ValueError("Training requires both classes")
    weights = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    beta = np.zeros(x.shape[1])
    for _ in range(1200):
        grad = x.T @ (weights * (probability(x @ beta) - y))
        beta -= .15 * (grad + .002 * beta)
    table = []
    for alpha in (.1, .3, 1., 3., 10.):
        good = bad = 0
        for inputs, label, ref, base, weight in tune:
            pick = (base + alpha * 4. * weight * probability(inputs @ beta)).argmax()
            if pick != ref:
                if label[pick]:
                    good += 1
                else:
                    bad += 1
        table.append(dict(alpha=alpha, good=good, bad=bad, objective=good-3*bad))
    winner = max(table, key=lambda r: r["objective"])
    return dict(beta=beta.tolist(), alpha=winner["alpha"], tuning=table, train_n=len(y),
                train_positive=int(y.sum()), states=[len(learn), len(tune)], sources=hashes,
                updates=1200, wall_s=perf_counter()-start)


@dataclass
class Ranker:
    beta: list
    alpha: float
    size: int = 17

    def __call__(self, policy, theta, env, state, full, weights, spill, arm):
        if arm != "learned" or policy.n - len(env.decisions) > self.size:
            return soft_window(policy, theta, env, state, full, weights, spill, arm, self.size)
        data = complete(policy, theta, env, state, spill)
        terminal = np.array([f["terminal"] for f in data])
        probabilities = probability(features(terminal, full.argmax()) @ self.beta)
        for f, p in zip(data, probabilities, strict=True):
            f["probability"] = float(p)
        from .soft55 import advantages
        cost = full + advantages(policy, theta, weights, full, data)[:, 2]
        return full + self.alpha * 4. * weights[2] * probabilities, cost, data


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    model = fit()
    main(Ranker(model["beta"], model["alpha"]), ("tail54", "soft55", "learn56"))
    (args.out / "ranker.json").write_text(json.dumps(model, indent=2))
