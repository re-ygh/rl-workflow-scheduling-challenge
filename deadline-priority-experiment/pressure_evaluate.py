"""Evaluate deadline exposure and reproduce the two shared training controls."""
import shutil
import sys
import queue_pressure
import queue_evaluate as common
import queue_trace
from analyze import paired, rows, write
from run import ROOT

OUT=ROOT/"pressure-results"

def setup():
    common.OUT=OUT
    prior=ROOT/"queue-results"
    for arm in ("no_displacement","no_forecast"):
        for kind in ("runs","models","ablations"):
            shutil.copytree(prior/kind/arm,OUT/kind/arm,dirs_exist_ok=True)
    shutil.copy2(prior/"bounds.csv",OUT/"bounds.csv")

def main():
    setup()
    common.evaluate()
    common.diagnostics()
    queue_trace.export(OUT)
    write(OUT/"paired_vs_first_study.csv",paired(rows(OUT/"validated_metrics.csv"),
          rows(ROOT/"queue-results/validated_metrics.csv"),"displacement_only"))

if __name__=="__main__":
    main()

