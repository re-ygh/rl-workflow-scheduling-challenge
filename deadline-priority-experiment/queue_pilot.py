"""Select one parameter setting on four reproducible development workflows."""
from pathlib import Path
import csv
import numpy as np
import queue_policy as policy
from run import develop, execute, METRICS

def main():
    root = Path("queue-pilot")
    rows = []
    scores = []
    for gamma, penalty in [(0.96, 0), (0.96, 4), (0.99, 4), (0.99, 12)]:
        policy.scheduler.GAMMA = gamma
        policy.INITIAL_PENALTY = penalty
        outcomes = []
        for n, seed, comm in [(60,8101,1),(120,8102,60),(90,8103,10),(160,8104,4)]:
            instance, deadline = develop(root,n,seed,comm)
            arm = f"g{gamma}-p{penalty}"
            variant = "no_displacement" if penalty == 0 else "full"
            job = instance,deadline,"development",seed,f"{instance.stem}__seed{seed}.csv",variant,20,root/arm
            record = execute(job,"interval")
            outcomes.append([record[m] for m in METRICS])
            rows.append(dict(arm=arm,seed=seed,**{m:record[m] for m in METRICS}))
        means = np.mean(outcomes,axis=0)
        if penalty == 0:
            reference = means
        scores.append((float(np.mean(means / np.maximum(reference,1e-12))),gamma,penalty))
    with (root/"metrics.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Equal-weight ratio of development means",scores,flush=True)
    print("Selected new arm",min(scores[1:]),flush=True)

if __name__ == "__main__":
    main()

