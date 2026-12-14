"""Assemble the final 45-run submission folder from experiments 48 and 49.

Run from deadline-priority-experiment after extracting Workflow-48.zip to W48 and running
costfloor49.trace into E49:
python -B -m costfloor49.package --w48 W48 --e49 E49 --out submission

S1, S2, S3 and Inspiral come from the experiment 48 exploratory submission.
CyberShake and Montage come from experiment 49 (see docs/experiments/49-cost-floor/combined/sources.csv).
The 10 experiment 49 runs are re-audited from their decision traces with opportunity48.audit.check.
"""
import argparse, csv, json, platform, shutil, sys
from pathlib import Path
import numpy as np
from benchmark.batch_validate import evaluation_plan
from opportunity48.audit import check, write

FROM49 = {"CyberShake", "Montage"}
COMBINED = Path("../docs/experiments/49-cost-floor/combined")


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w48", type=Path, required=True)
    ap.add_argument("--e49", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("use an empty output folder")
    audit48 = {(r["instance"], int(r["seed"])): r for r in csv.DictReader((a.w48 / "submission/audit.csv").open())}
    rows, sources = [], []
    for plan in evaluation_plan("data"):
        path, group, seed, filename = plan
        stem = Path(filename).stem
        if group in FROM49:
            src = dict(schedules=a.e49 / "schedules" / filename, models=a.e49 / "models" / f"{stem}.json",
                       records=a.e49 / "records" / f"{stem}.json", traces=a.e49 / "traces" / f"{stem}.jsonl.gz",
                       training=a.e49 / "training" / f"{stem}.json")
            row = check((a.e49, plan))
            origin = "experiment 49 cost-floor (costfloor49)"
        else:
            s = a.w48 / "submission"
            src = dict(schedules=s / "schedules" / filename, models=s / "models" / f"{stem}.json",
                       records=s / "records" / f"{stem}.json", traces=s / "traces" / f"{stem}.jsonl.gz",
                       training=a.w48 / "primary/full/training" / f"{stem}.json")
            row = audit48[(path.stem, seed)]
            origin = "experiment 48 exploratory selection (opportunity48)"
        for kind, p in src.items():
            copy(p, a.out / kind / p.name)
        rows.append(row)
        sources.append(dict(instance=path.stem, group=group, seed=seed, source=origin))
    write(a.out / "audit.csv", rows)
    write(a.out / "sources.csv", sources)
    copy(COMBINED / "scorecard.csv", a.out / "scorecard.csv")
    (a.out / "hardware.json").write_text(json.dumps(dict(
        python=sys.version, numpy=np.__version__, machine=platform.machine(), system=platform.platform(),
        note="Packaging host. Training hosts and timings are in records/*.json and the experiment docs."), indent=2))
    print(len(rows), "runs packaged;", sum(int(r["decisions"]) for r in rows), "decisions;",
          sum(int(r["pairs"]) for r in rows), "scored pairs")


if __name__ == "__main__":
    main()
