"""Group-level LP relaxation giving an optimistic limit on joint improvements."""
from collections import defaultdict
from graphlib import TopologicalSorter
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from analyze import GROUPS, PAPER, rows, write


def bound(files, targets):
    # Variables are the common multiplier z, one makespan per instance, and
    # each machine's total execution time. Fractional assignments are allowed.
    count = 1 + sum(1 + len(d["vms"]) for d in files)
    eq, rhs, ub, limits = [], [], [], []
    totals = np.zeros((3,count))
    offset = 1
    m_floors = []
    for data in files:
        vms = data["vms"]
        speeds = np.array([v["mips"] for v in vms])
        work = {t["task_id"]:t["mi"] for t in data["tasks"]}
        parents = {t:set() for t in work}
        for e in data["edges"]:
            parents[e["dst"]].add(e["src"])
        finish = {}
        for t in TopologicalSorter(parents).static_order():
            finish[t] = work[t]/max(speeds) + max((finish[p] for p in parents[t]),default=0)
        floor = max(max(finish.values()),sum(work.values())/sum(speeds))
        m_floors.append(floor)
        r = np.zeros(count)
        r[offset] = -1
        ub.append(r); limits.append(-floor)
        busy = slice(offset+1,offset+1+len(vms))
        r = np.zeros(count); r[busy]=speeds
        eq.append(r); rhs.append(sum(work.values()))
        totals[0,offset]=1
        totals[1,offset]=sum(v["p_idle_w"] for v in vms)
        totals[1,busy]=[v["p_active_w"]-v["p_idle_w"] for v in vms]
        totals[2,busy]=[v["price_cent_per_s"] for v in vms]
        for j in range(len(vms)):
            r=np.zeros(count); r[offset]=-1; r[offset+1+j]=1
            ub.append(r); limits.append(0)
        offset += len(vms)+1
    for row,target in zip(totals,targets):
        row /= len(files)*target
        row[0] = -1
        ub.append(row); limits.append(0)
    objective = np.zeros(count); objective[0]=1
    sol=linprog(objective,A_ub=ub,b_ub=limits,A_eq=eq,b_eq=rhs,bounds=(0,None),method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.mean(m_floors),100*(1-sol.fun)


def main():
    groups=defaultdict(list)
    for p in sorted(Path("data").glob("*.json")):
        group=p.stem.split("_")[0]
        groups[group.upper() if group.startswith("s") else group].append(json.loads(p.read_text()))
    records=rows(Path("reward-timing-results/official/groups.csv"))
    table=[]
    for group in GROUPS:
        for label,targets in [("paper",PAPER[group][:3]),("prior_interval",[
            float(r["interval_mean"]) for r in records if r["group"]==group and r["metric"]!="sla_tardiness_s"])]:
            floor,gain=bound(groups[group],targets)
            table.append(dict(group=group,reference=label,makespan_floor_s=floor,
                              makespan_target_s=.95*targets[0],max_simultaneous_gain_pct=gain))
    write(Path("queue-results/bounds.csv"),table)

if __name__=="__main__":
    main()

