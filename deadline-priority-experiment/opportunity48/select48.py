"""Exploratory checkpoint selection on a completed training ledger. No test replay is read."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark.core import Workflow
from benchmark.batch_validate import evaluation_plan
from .policy import METRICS
from .audit import write

def select(w,history):
    if len(history)!=20:
        raise ValueError("20 training policies required")
    rates=np.array([v.price_cent_per_s/v.mips for v in w.vms])
    price_weight=100*(rates.std()/rates.mean())**2
    y=np.array([[h[k] for k in METRICS] for h in history])
    z=y[:,:3]/y[:,:3].mean(axis=0)
    excess=(y[:,3]-y[:,3].min())/sum(w.deadlines.values())
    loss=z[:,0]+z[:,1]+price_weight*z[:,2]+30*np.maximum(0,excess-.001)
    return int(loss.argmin()),price_weight,loss

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    if args.dest.resolve()==args.source.resolve():
        raise ValueError("Keep the initial protocol unchanged")
    folder=args.dest/"full/models"
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for p,g,s,f in evaluation_plan("data"):
        w=Workflow(p,Path("deadlines")/(p.stem+".csv"))
        name=Path(f).with_suffix(".json")
        h=json.loads((args.source/"full/training"/name).read_text())
        model=json.loads((args.source/"full/models"/name).read_text())
        i,weight,loss=select(w,h)
        model["parameters"]=h[i]["parameters"]
        (folder/name).write_text(json.dumps(model))
        records.append(dict(instance=p.stem,group=g,seed=s,selected_episode=i+1,
                            initial_episode=1+int(np.argmin([r["loss"] for r in h])),
                            price_weight=weight,objective=loss[i],**{k:h[i][k] for k in METRICS}))
    write(args.dest/"selection.csv",records)

if __name__=="__main__":
    main()
