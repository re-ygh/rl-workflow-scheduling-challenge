"""Descriptive paper comparison and matched synthetic evidence for internal controls."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon,rankdata
from .policy import METRICS, ARMS, ROOT
from .audit import write
from benchmark.batch_validate import evaluation_plan

DOC=ROOT/"docs/experiments/48-opportunity"
PAPER={"S1":[131300,136300000,1447000,228000],"S2":[174000,209100000,2193000,131000],
       "S3":[248400,244900000,2649000,178000],"CyberShake":[575.243,675000,6890,4519],
       "Inspiral":[5454.427,6502000,69129,4373],"Montage":[324.622,369000,3439,214]}

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def holm(p):
    order=np.argsort(p)
    adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return adj

def table(path):
    data=read(path)
    plan={(p.stem,g,s) for p,g,s,_ in evaluation_plan("data")}
    result={(r["instance"],r["group"],int(r["seed"])):np.array([float(r[k]) for k in METRICS]) for r in data}
    if set(result)!=plan or len(data)!=45 or not np.isfinite(list(result.values())).all():
        raise ValueError(f"mismatched plan {path}")
    return result

def analyze(out,arms,ref=None):
    methods={k:table(out/k/"validated_metrics.csv") for k in arms}
    for old in ("archive46","archive47"):
        methods[old]=table(DOC/(old+".csv"))
    if ref:
        methods["provided_reference"]=table(ref)
    groups=[]
    seeds=[]
    tests=[]
    diffs=[]
    for arm,data in methods.items():
        for group,base in PAPER.items():
            sample=np.array([data[i] for i in sorted(data) if i[1]==group])
            avg=sample.mean(0)
            sd=sample.std(0,ddof=1)
            for j,k in enumerate(METRICS):
                gain=100*(1-avg[j]/base[j])
                groups.append(dict(arm=arm,group=group,metric=k,n=len(sample),mean=avg[j],sd=sd[j],
                                   paper=base[j],gain_pct=gain,better=int(gain>0),over5=int(gain>5)))
            if group.startswith("S"):
                continue
            for i in sorted(data):
                if i[1]==group:
                    gain=100*(1-data[i]/base)
                    seeds.append(dict(arm=arm,group=group,seed=i[2],**dict(zip(METRICS,data[i])),
                                      **dict(zip(("gain_M","gain_E","gain_C","gain_L"),gain)),
                                      better=sum(gain>0),over5=sum(gain>5)))
        if arm=="full":
            continue
        keys=sorted(i for i in data if i[1].startswith("S"))
        x=np.stack([data[i] for i in keys])
        y=np.stack([methods["full"][i] for i in keys])
        raw=x-y
        pct=np.divide(100*raw,x,where=x>1e-10,out=np.full_like(x,np.nan))
        idx=np.random.default_rng(48010).integers(0,len(keys),(20000,len(keys)))
        stats=[]
        for j,k in enumerate(METRICS):
            d=raw[:,j]
            g=pct[:,j]
            for i,(name,grp,seed) in enumerate(keys):
                diffs.append(dict(control=arm,metric=k,instance=name,group=grp,seed=seed,
                                  control_value=x[i,j],full=y[i,j],delta=d[i],gain_pct=g[i] if np.isfinite(g[i]) else ""))
            z=d[d!=0]
            ranks=rankdata(abs(z))
            effect=(np.sign(z)@ranks)/ranks.sum() if len(z) else 0
            p=float(wilcoxon(d,alternative="two-sided",method="approx").pvalue) if len(z) else 1.
            lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
            row=dict(control=arm,metric=k,n=len(d),wins=sum(d>0),ties=sum(d==0),mean_raw=d.mean(),
                     raw_low=lo,raw_high=hi,rank_biserial=effect,p=p)
            if np.isfinite(g).all():
                q=np.percentile(g[idx].mean(1),[2.5,97.5])
                row.update(mean_pct=g.mean(),median_pct=np.median(g),pct_low=q[0],pct_high=q[1])
            else:
                row.update(mean_pct="",median_pct="",pct_low="",pct_high="")
            stats.append(row)
        for row,adjusted in zip(stats,holm([s["p"] for s in stats])):
            row["holm"]=adjusted
        tests.extend(stats)
    dest=out/"analysis"
    for filename,rows in [("groups",groups),("pegasus",seeds),("paired",tests),("differences",diffs)]:
        write(dest/(filename+".csv"),rows)
    summary=[]
    for arm in arms:
        audit=read(out/arm/"audit.csv")
        def values(key):
            return np.array([float(r[key]) for r in audit])
        def total(key):
            return values(key).sum()
        def ratio(k,n):
            return total(k)/total(n) if total(n) else ""
        summary.append(dict(arm=arm,**{k:total(k) for k in ("decisions","pairs","forecast_changes",
            "nonzero_spill","n_probe","n_rivals","training_s","inference_with_logging_s","training_steps",
            "reference_steps","training_pairs","eval_forks","eval_fork_steps","updates","model_bytes")},
            score_ms=np.average(values("score_ms_mean"),weights=values("decisions")),
            release_mae=ratio("abs_error_sum_s","n_probe"),spill_mae=ratio("spill_error","n_rivals"),
            zero_mae=ratio("zero_error","n_rivals"),**{k:values(k).mean() for k in ("range_M","range_E","range_C","range_L")}))
    write(dest/"budget.csv",summary)
    for arm in methods:
        rows=[r for r in groups if r["arm"]==arm]
        print(arm,sum(r["better"] for r in rows),sum(r["over5"] for r in rows),
              np.round([r["gain_pct"] for r in rows],3).reshape(-1,4) if arm=="full" else "")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--full-only",action="store_true")
    parser.add_argument("--verified-replay",type=Path,help="Externally verified and replayed reference CSV only")
    a=parser.parse_args()
    analyze(a.out,["full"] if a.full_only else ARMS,a.verified_replay)
