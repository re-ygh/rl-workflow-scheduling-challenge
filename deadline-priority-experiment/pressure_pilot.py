"""Select the finish-gap coefficient on fresh development DAGs."""
import csv
from pathlib import Path
import queue_pressure as policy
from run import execute,develop,METRICS,np

def main():
    root=Path("pressure-pilot")
    data=[]
    for coefficient in [0,4,16,48]:
        policy.INITIAL_GAP=coefficient
        outcomes=[]
        for n,seed,c in [(75,9011,2),(125,9012,80),(105,9013,8),(155,9014,20)]:
            instance,deadline=develop(root,n,seed,c)
            job=instance,deadline,"development",seed,f"{instance.stem}__seed{seed}.csv","full",20,root/f"init{coefficient}"
            r=execute(job,"interval")
            outcomes.append([r[m] for m in METRICS])
            data.append(dict(coefficient=coefficient,seed=seed,**{m:r[m] for m in METRICS}))
        avg=np.mean(outcomes,axis=0)
        if coefficient==0:
            reference=avg
        print(coefficient,avg,np.mean(avg/np.maximum(reference,1e-12)),flush=True)
    with (root/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

if __name__=="__main__":
    main()

