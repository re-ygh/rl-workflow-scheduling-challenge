"""Evaluate a frozen development ranker on balanced, previously unused DAGs."""
import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .asym57 import ranker
from .audit import write
from .cycle import case
from .fork_ranking import GENERATOR, CASES, EPISODES, TASKS
from .policy import ROOT, PRIOR
from .risk58 import MODULES, PREVIOUS, Risk
from .run import sha

FROZEN = ROOT / "docs/experiments/58-separate-risks/results/ranker.json"


def frozen():
    model = json.loads(FROZEN.read_text())
    if model["alpha"] != 3. or sha(PREVIOUS) != model["previous"]:
        raise ValueError("Unexpected calibration")
    return Risk(model["beta"], model["alpha"], previous=ranker(json.loads(PREVIOUS.read_text())))


def experiment(number, arms, scorer, windows, blocks, sources=()):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    dest = args.out.resolve()
    if args.number != number or args.arms != arms.split() or dest.exists():
        parser.error("Use frozen number, arms and fresh destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    modules = ("cycle", "policy", "fork_ranking", "audit", "run", "horizons", "joint53", *MODULES, *sources)
    files = [Path(__file__), GENERATOR, GENERATOR.with_name("actor.py"), PRIOR, PREVIOUS, FROZEN,
             *[Path(__file__).with_name(n + ".py") for n in modules],
             *[ROOT / "deadline-priority-experiment" / n for n in
               ("benchmark/core.py", "rlsched/fastfork.py", "rlsched/baselines/mineft.py")]]
    cases = CASES * blocks
    seeds = [number * 1000 + i for i in range(1, len(cases) + 1)]
    protocol = dict(number=number, seeds=seeds, cases=cases, arms=args.arms, tasks=TASKS,
                    windows=windows, episodes=EPISODES, workers=args.workers,
                    python=platform.python_version(), numpy=np.__version__,
                    code={p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    start = perf_counter()
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "results"
        (out / "inputs").mkdir(parents=True)
        (out / "paths").mkdir()
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
        jobs = [(out, s, p, c, args.arms, scorer) for s, (p, c) in zip(seeds, cases, strict=True)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(case, jobs))
        write(out / "audit.csv", [r[0] for r in results])
        write(out / "runs.csv", [row for _, rows in results for row in rows])
        (out / "runtime.json").write_text(json.dumps({"wall_s": perf_counter() - start}))
        out.rename(dest)


if __name__ == "__main__":
    experiment(59, "full cost safe previous learned", frozen(), {}, 4)
