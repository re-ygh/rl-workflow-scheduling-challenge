"""Reconstruct one official schedule and compare all decisions with the archive."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import queue_policy as policy
from run import ROOT, infer
from benchmark import replay_schedule

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem",default="s1_big_tasks500_vms5_ccr1p0_rep1__seed42")
    parser.add_argument("--study",choices=("queue","pressure"),default="pressure")
    args=parser.parse_args()
    if args.study == "pressure":
        import queue_pressure
    stem=args.stem
    instance=stem.split("__seed")[0]
    out=ROOT/(args.study+"-results")
    with TemporaryDirectory() as directory:
        params=argparse.Namespace(model=out/"models/full"/(stem+".npz"),
            deadlines=ROOT/"deadlines"/(instance+".csv"),instance=ROOT/"data"/(instance+".json"),
            schedule=Path(directory)/"schedule.csv")
        infer(params)
        def read(path):
            with path.open(newline="") as f:
                return list(csv.DictReader(f))
        regenerated=read(params.schedule)
        assert regenerated == read(out/"schedules"/(stem+".csv"))
        print(f"Verified all {len(regenerated)} archived assignments from the saved checkpoint.")

if __name__=="__main__":
    main()


