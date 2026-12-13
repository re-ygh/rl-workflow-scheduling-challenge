"""Replay a provenance-verified DAQ schedule directory and compute paired statistics."""
import argparse
from pathlib import Path
import subprocess
import sys
from analyze import GROUPS, METRICS, key, paired, rows, values, write

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedules",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("pressure-results"))
    p.add_argument("--provenance",required=True,help="Source and version of the verified DAQ-TORL schedules")
    args=p.parse_args()
    proposed=rows(args.results/"validated_metrics.csv")
    ref=args.results/"verified_daq_replay.csv"
    subprocess.run([sys.executable,"-B","-m","benchmark.batch_validate","--schedules",
                    str(args.schedules),"--output",str(ref)],check=True)
    reference=rows(ref)
    if {key(r) for r in proposed}!={key(r) for r in reference}:
        raise ValueError("Mismatched evaluation instances")
    write(args.results/"verified_daq_paired.csv",paired(proposed,reference,"verified_daq"))
    summary=[]
    for group in GROUPS:
        for m in METRICS:
            base=values([r for r in reference if r["group"]==group],m).mean()
            actual=values([r for r in proposed if r["group"]==group],m).mean()
            summary.append(dict(group=group,metric=m,reference=base,proposed=actual,
                                gain_pct=100*(base-actual)/base if base>1e-12 else "",
                                provenance=args.provenance))
    write(args.results/"verified_daq_groups.csv",summary)

if __name__=="__main__":
    main()

