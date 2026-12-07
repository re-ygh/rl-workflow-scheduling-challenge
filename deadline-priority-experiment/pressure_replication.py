"""Prospective replication on eight newly seeded layered workflows."""
from pathlib import Path
import queue_pressure as pressure
from deadline_priority import DeadlineActor,DeadlineFeatures
from queue_policy import run
from analyze import METRICS,write

def main():
    root=Path("pressure-replication")
    results=[]
    for i in range(8):
        n=(80,110,140,170)[i%4]
        comm=(2,8,20,80)[(i+i//4)%4]
        seed=15011+i
        instance,deadline=run.develop(root,n,seed,comm)
        for arm,actor,features in [("prior_interval",DeadlineActor,DeadlineFeatures),
                                   ("exposure",pressure.PressureActor,pressure.PressureFeatures)]:
            run.Actor,run.Features=actor,features
            record=run.execute((instance,deadline,"replication",seed,f"{instance.stem}__seed{seed}.csv",
                                "full",20,root/arm),"interval")
            results.append(dict(arm=arm,instance=instance.stem,seed=seed,n=n,communication=comm,
                                train_s=record["train_s"],train_steps=record["train_steps"],
                                **{m:record[m] for m in METRICS}))
    write(root/"metrics.csv",results)
if __name__=="__main__":
    main()

