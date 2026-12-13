"""Cost-sensitive training of separate terminal risk heads on the frozen 54 split."""
import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .factor61 import Factor
from .replicate59 import experiment
from .risk58 import classify, records
from .policy import ROOT


def fit():
    start = perf_counter()
    sources = {}
    train = list(records("54-tail", sources))
    x, y = [np.concatenate([np.delete(row[i], row[2], axis=0) for row in train]) for i in (0, 1)]
    magnitudes = []
    for path in sources:
        with gzip.open(ROOT / path, "rt") as trace:
            for r in map(json.loads, trace):
                if not any(r["rollout"]):
                    continue
                terminal = np.array([p["terminal"] for p in r["predictions"]])
                b = r["base_pick"]
                relative = (terminal[b] - terminal) / np.maximum(1., terminal[b])
                magnitudes.append(np.delete(np.abs(relative), b, axis=0))
    importance = 1. + np.log1p(1e4 * np.concatenate(magnitudes))
    totals = np.where(y, (importance * y).sum(0), (importance * (~y)).sum(0))
    weights = .5 * importance / totals
    if not np.allclose((weights * y).sum(0), .5) or not np.allclose(weights.sum(0), 1.):
        raise ValueError("Unbalanced classes")
    beta = np.zeros(x.shape[1:])
    for _ in range(1200):
        grad = np.einsum("nmf,nm->mf", x, weights * (classify(x, beta) - y))
        beta -= .15 * (grad + .002 * beta)
    return dict(beta=beta.tolist(), train_n=len(y), sources=sources, alpha=3.,
                updates=1200, wall_s=perf_counter()-start)


class Weighted(Factor):
    def __init__(self, model):
        super().__init__()
        self.adjusted = replace(self.model, size=33, beta=model["beta"])

    def __call__(self, *args):
        arm = args[-1]
        if arm == "weighted":
            return self.adjusted(*args[:-1], "learned")
        if arm == "cost":
            return self.adjusted(*args)
        return super().__call__(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    model = fit()
    arms = "full cost flag33 learned33 weighted"
    experiment(62, arms, Weighted(model), {a: 33 for a in arms.split()[1:]}, 1,
               ("compare60", "factor61", "weighted62"))
    (args.out / "ranker.json").write_text(json.dumps(model, indent=2))
