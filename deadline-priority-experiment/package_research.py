"""Assemble a portable submission, verify names and CRCs, and write a digest."""
from pathlib import Path
import argparse
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
from benchmark.batch_validate import evaluation_plan

def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    out=args.output.resolve()
    primary=root/"pressure-results"
    required=["delivery/manuscript.pdf","delivery/defense.pdf","groups.csv","paired.csv","runtime.csv",
              "validated_metrics.csv","action_coverage.csv","displacement_audit.csv","bounds.csv","outcomes.png"]
    for name in required:
        if not (primary/name).is_file():
            raise FileNotFoundError(name)
    expected={r[3] for r in evaluation_plan(root/"data")}
    if {p.name for p in (primary/"schedules").glob("*.csv")}!=expected:
        raise ValueError("Primary set must contain exactly 45 run schedules")
    paths=set(root.glob("*.py"))
    paths.update([root/"requirements.txt",root/"requirements-report.txt",root.parent/"README.md",root.parent/"AGENTS.md"])
    for folder in [root/"data",root/"deadlines",root/"benchmark",root/"tests",
                   primary,root/"pressure-replication",root/"queue-results",root/"queue-pilot",root/"pressure-pilot",root.parent/"docs"]:
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.update((root/"reward-timing-results/official").glob("*"))
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix(".tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for path in sorted(paths):
            z.write(path,path.relative_to(root.parent))
    with ZipFile(temp) as z:
        bad=z.testzip()
        if bad: raise ValueError(bad)
    temp.replace(out)
    h=hashlib.sha256()
    with out.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""): h.update(block)
    out.with_suffix(".sha256").write_text(h.hexdigest()+"  "+out.name+"\n")
    print(f"{out} ({out.stat().st_size:,} bytes), SHA-256 {h.hexdigest()}")

if __name__=="__main__":
    main()


