"""Group means vs the printed DAQ-TORL means (reporting only; never read by training or selection).
python -B -m costfloor49.scorecard VALIDATED_CSV OUT_CSV"""
import csv, sys, statistics as st
from pathlib import Path
REF = Path(__file__).resolve().parents[2] / "docs/experiments/48-opportunity/analysis/groups.csv"
M = ["makespan_s", "energy_j", "cost_cents", "sla_tardiness_s"]
paper = {(r["group"], r["metric"]): float(r["paper"]) for r in csv.DictReader(open(REF)) if r["arm"] == "full"}
rows = list(csv.DictReader(open(sys.argv[1])))
out = []
for g in ["S1", "S2", "S3", "CyberShake", "Inspiral", "Montage"]:
    sel = [r for r in rows if r["group"] == g]
    for m in M:
        mean = st.mean(float(r[m]) for r in sel)
        gain = 100 * (1 - mean / paper[g, m])
        out.append(dict(group=g, metric=m, n=len(sel), mean=mean, paper=paper[g, m], gain_pct=gain, better=int(gain > 0)))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("better cells:", sum(r["better"] for r in out), "/", len(out))
