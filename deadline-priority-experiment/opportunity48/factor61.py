"""Factorial attribution. Reuse the same calibrated logits and actor scale."""
import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .compare60 import flag
from .replicate59 import experiment, frozen

ARMS = "full flag17 learned17 flag33 learned33"


class Factor:
    def __init__(self):
        self.model = frozen()

    def __call__(self, policy, theta, env, state, full, weights, spill, arm):
        args = policy, theta, env, state, full, weights, spill
        if arm == "full" or policy.n - len(env.decisions) > int(arm[-2:]):
            return self.model(*args, "full")
        if arm.startswith("flag"):
            return flag(*args, self.model.alpha)
        return replace(self.model, size=int(arm[-2:]))(*args, "learned")


def contrast(out):
    results = {}
    for size in (17, 33):
        same = []
        differences = []
        files = sorted((out / "paths").glob(f"*-learned{size}.jsonl.gz"))
        for path in files:
            seed = int(path.name.split("-")[0])
            if (path.parent / f"{seed}-learned{size}.csv").read_bytes() == (
                path.parent / f"{seed}-flag{size}.csv").read_bytes():
                same.append(seed)
            with gzip.open(path, "rt") as src:
                for r in map(json.loads, src):
                    if not any(r["rollout"]):
                        continue
                    predictions = np.array([p["terminal"] for p in r["predictions"]])
                    diff = predictions[r["base_pick"]] - predictions
                    ok = (diff[:, 2] > 1e-8) & (diff >= 0.).all(1)
                    simple = np.array(r["current"]) + 12 * r["weights"][2] * ok
                    if simple.argmax() != r["pick"]:
                        differences.append(dict(seed=seed, step=r["step"], learned=r["pick"],
                                                flag=int(simple.argmax())))
        results[str(size)] = dict(identical=same, states=len(files)*size, differences=differences)
    (out / "contrast.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    windows = {a: int(a[-2:]) for a in ARMS.split()[1:]}
    experiment(61, ARMS, Factor(), windows, 1, ("compare60", "factor61"))
    contrast(args.out)
