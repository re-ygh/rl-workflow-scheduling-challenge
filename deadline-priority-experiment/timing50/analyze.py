"""Paired comparison interval vs assignment. python -B -m timing50.analyze DIR"""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
M = ["makespan_s", "energy_j", "cost_cents", "sla_tardiness_s"]

def load(p):
    return {(r["instance"], r["seed"]): r for r in csv.DictReader(open(p))}

def main():
    root = Path(sys.argv[1])
    A, B = load(root / "assignment/validated_metrics.csv"), load(root / "interval/validated_metrics.csv")
    groups, paired = [], []
    for g in ["S1", "S2", "S3", "CyberShake", "Inspiral", "Montage"]:
        keys = [k for k in A if A[k]["group"] == g]
        row = dict(group=g, n=len(keys))
        for m in M:
            a = np.mean([float(A[k][m]) for k in keys]); b = np.mean([float(B[k][m]) for k in keys])
            row[m + "_assignment"] = a; row[m + "_interval"] = b
            row[m + "_gain_pct"] = 100 * (a - b) / a if a else 0.0
        groups.append(row)
    syn = [k for k in A if A[k]["group"] in ("S1", "S2", "S3")]
    ps = []
    for m in M:
        d = np.array([float(A[k][m]) - float(B[k][m]) for k in syn])  # positive = interval lower
        p = wilcoxon(d).pvalue if np.any(d) else 1.0
        ps.append(p)
        paired.append(dict(metric=m, n=len(d), interval_wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                           mean_diff=d.mean(), p=p))
    order = np.argsort(ps); holm = [0.0] * 4; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (4 - r) * ps[i])); holm[i] = run
    for row, h in zip(paired, holm):
        row["holm"] = h
    for name, rows in (("groups.csv", groups), ("paired_synthetic.csv", paired)):
        with (root / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in groups:
        print(f"{r['group']:11s}", " ".join(f"{r[m+'_gain_pct']:+8.3f}" for m in M))
    for r in paired:
        print(r["metric"], r["interval_wins"], "/", r["n"], "ties", r["ties"], "holm", round(r["holm"], 4))

if __name__ == "__main__":
    main()
