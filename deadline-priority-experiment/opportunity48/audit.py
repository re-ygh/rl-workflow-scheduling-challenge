"""Audit recorded outputs against a fresh simulator trajectory and archived evidence."""
import argparse,csv,gzip,json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from benchmark.core import Workflow,EventDrivenEnv
from benchmark.batch_validate import evaluation_plan
from .policy import ARMS,METRICS
from .run import sha

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check(job, *, deadline_file=None):
    folder,plan,*reselect=job
    path,group,seed,filename=plan
    stem=Path(filename).stem
    record=json.loads((folder/"records"/(stem+".json")).read_text())
    w=Workflow(path, deadline_file or Path("deadlines")/(path.stem+".csv"))
    sim=EventDrivenEnv(w)
    state=sim.observe()
    trace=folder/"traces"/(stem+".jsonl.gz")
    sched=folder/"schedules"/filename
    model=folder/"models"/(stem+".json")
    ledger=folder/"training"/(stem+".json")
    for p in (trace,sched,model,ledger):
        if sha(p)!=record["hashes"][p.name.split(".")[-1]+p.parent.name]:
            raise ValueError(f"hash mismatch {p}")
    with sched.open() as f:
        actions=list(csv.DictReader(f))
    weights=[]
    changed=spill_count=total=0
    err=[]
    spill_err=[]
    # Realized rival placement is read only AFTER the run and only in this audit.
    placements={row["task_id"]:w.vindex[row["vm_id"]] for row in actions}
    price=np.array([v.price_cent_per_s/v.mips for v in w.vms])
    price/=price.mean()
    mi=np.array([t.mi for t in w.tasks])
    sizes=mi/mi.mean()
    with gzip.open(trace,"rt") as f:
        for i,(line,action) in enumerate(zip(f,actions,strict=True)):
            x=json.loads(line)
            ready,free=x["ready"],x["free"]
            assert state["ready_tasks"]==ready and state["free_vms"]==free
            assert x["step"]==i and state["time_s"]==x["time"] and not x["mask_excluded"]
            assert len(state["candidates"])==x["count"]==len(x["scores"])==len(x["release"])==len(x["spill"])
            assert np.isfinite(x["scores"]).all()
            theta=x["weights"]
            assert min(theta)>=0 and abs(sum(theta)-1)<1e-8
            weights.append(theta)
            k=int(np.argmax(x["scores"]))
            chosen=state["candidates"][k]
            assert x["chosen"]==[chosen["task_id"],chosen["vm_id"]]==[action["task_id"],action["vm_id"]]
            total+=x["count"]
            changed+=int(k!=x["without_forecast"])
            spill_count+=np.count_nonzero(x["spill"])
            for index,estimate,actual in x["probes"]:
                if estimate is not None:
                    assert estimate==x["release"][index] and estimate<=actual+1e-8
                    err.append(abs(actual-estimate))
                if len(ready)>1 and folder.name not in ("no_future","no_central"):
                    ti=np.array([w.tindex[t] for t in ready])
                    a,b=sorted(np.argpartition(mi[ti],-2)[-2:],key=lambda j:-mi[ti[j]])
                    rival=ready[b if a==index//len(free) else a]
                    def arrival(v):
                        return max([sim.time,sim.available[v.id]]+
                                   [sim.finish[p]+w.transfer_s(p,rival,sim.placement[p],v.id) for p in w.parents[rival]])
                    best=int(np.argmin([arrival(v)+mi[w.tindex[rival]]/v.mips for v in w.vms]))
                    if index==k:
                        cost_delta=(price[placements[rival]]-price[best])*sizes[w.tindex[rival]]
                        spill_err.append([abs(x["spill"][k]-cost_delta),abs(cost_delta)])
            state=sim.step(*x["chosen"])
    assert sim.result()=={key:record[key] for key in (*METRICS,"assignments")}
    assert total==record["eval_pairs"] and len(weights)==record["assignments"]
    hist=json.loads(ledger.read_text())
    if reselect:
        from .select48 import select
        source=reselect[0]/"full/training"/(stem+".json")
        trained=json.loads(source.read_text())
        i,_,_=select(w,trained)
        assert not hist and trained[i]["parameters"]==json.loads(model.read_text())["parameters"]
        assert all(trained[i][k]==record[k] for k in METRICS)
    elif len(hist)!=(0 if folder.name=="untrained" else 20):
        raise ValueError("unexpected training count")
    if hist:
        assert min(hist,key=lambda h:h["loss"])["parameters"]==json.loads(model.read_text())["parameters"]
    cols=["training_s","inference_with_logging_s","score_ms_mean","score_ms_p95","training_steps",
          "reference_steps","training_pairs","eval_forks","eval_fork_steps","updates","model_bytes"]
    return dict(instance=path.stem,group=group,seed=seed,decisions=len(weights),pairs=total,
                forecast_changes=changed,nonzero_spill=spill_count,n_probe=len(err),abs_error_sum_s=sum(err),
                error_p95_s=np.percentile(err,95) if err else "",n_rivals=len(spill_err),
                spill_error=sum(o[0] for o in spill_err),zero_error=sum(o[1] for o in spill_err),
                **dict(zip(("range_M","range_E","range_C","range_L"),np.ptp(weights,axis=0))),
                **{k:record[k] for k in cols})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--selection-source",type=Path)
    args=p.parse_args()
    extra=[args.selection_source] if args.selection_source else []
    if not __debug__:
        raise RuntimeError("Run without -O to retain validation assertions")
    with Pool(args.workers) as pool:
        for arm in ([args.arm] if args.arm else ARMS):
            folder=args.out/arm
            rows=pool.map(check,[(folder,j,*extra) for j in evaluation_plan("data")])
            write(folder/"audit.csv",rows)
            print(arm,len(rows),sum(r["decisions"] for r in rows),sum(r["pairs"] for r in rows),flush=True)

if __name__=="__main__":
    main()
