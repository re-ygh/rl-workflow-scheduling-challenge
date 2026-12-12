"""Separate paired check of checkpoint selection on eight newly generated workflows."""
from pathlib import Path
import sys, runpy, json
from time import perf_counter
from .policy import PRIOR, Policy, train, METRICS, np
from .select48 import select
from .audit import write
from rlsched.baselines import mineft
from benchmark.core import Workflow, replay_schedule

def main(out):
    gen=runpy.run_path(str(PRIOR.parent/"develop.py"))["generate"]
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for i,(comm,profile) in enumerate([(1,"uniform"),(10,"heavy_tail"),(.5,"narrow"),(3,"uniform"),
                                      (5,"heavy_tail"),(1,"narrow"),(10,"uniform"),(1,"heavy_tail")]):
        start=perf_counter()
        seed=49001+i
        p,d=gen(out,200,seed,comm,profile)
        w=Workflow(p,d)
        policy=Policy(w)
        ref=mineft.run(w).result()
        scale=np.array([ref[k] for k in METRICS])
        scale[3]=.01*sum(w.deadlines.values())
        winner,h=train(policy,seed,"full",scale,20)
        (out/(p.stem+".ledger.json")).write_text(json.dumps(h))
        j,_,_=select(w,h)
        for label,theta in [("initial",winner),("exploratory",np.array(h[j]["parameters"]))]:
            env,_,_=policy.run(theta,"full")
            f=out/(p.stem+"_"+label+".csv")
            env.write_schedule(f)
            result=replay_schedule(p,d,f)
            assert result==env.result()
            records.append(dict(seed=seed,arm=label,communication=comm,profile=profile,**result,
                                elapsed_from_start_s=perf_counter()-start))
        print(seed,flush=True)
    write(out/"fresh.csv",records)

if __name__=="__main__":
    main(Path(sys.argv[1]))
