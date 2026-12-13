"""Run from deadline-priority-experiment with python -m opportunity48.run."""
import argparse, gzip, hashlib, json, os, platform, sys
from pathlib import Path
from multiprocessing import Pool
from time import perf_counter
from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from rlsched.baselines import mineft
from .policy import ARMS, METRICS, PRIOR, Policy, train, np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    return dict(python=sys.version, numpy=np.__version__, host=platform.processor(),
                code={str(p.name):sha(p) for p in (Path(__file__),Path(__file__).with_name("policy.py"),
                      PRIOR,Path("benchmark/core.py"),Path("rlsched/fastfork.py"),Path("rlsched/baselines/mineft.py"))},
                episodes=20,arms=list(ARMS),selection=[1,1,6,.24],probe_stride=48,
                hypothesis="Rival spill reduces cost vs no_central. Compare all four metrics separately.",
                history="Exploratory; inherited prior and known group results from experiment 47.")

def run(job):
    instance,due,seed,arm,out,episodes,checkpoint=job
    name=instance.stem+"__seed"+str(seed)
    folder=out/arm
    for part in ("schedules","models","records","training","traces"):
        (folder/part).mkdir(parents=True,exist_ok=True)
    model=folder/"models"/(name+".json")
    schedule=folder/"schedules"/(name+".csv")
    record=folder/"records"/(name+".json")
    trace=folder/"traces"/(name+".jsonl.gz")
    ledger=folder/"training"/(name+".json")
    identity=dict(instance=instance.stem,seed=seed,arm=arm,data=sha(instance),due=sha(due),
                  policy=sha(Path(__file__).with_name("policy.py")),episodes=episodes)
    if record.exists():
        saved=json.loads(record.read_text())
        if saved["identity"]!=identity or any(sha(p)!=saved["hashes"][p.name.split(".")[-1]+p.parent.name]
                                             for p in (schedule,trace,model,ledger)):
            raise ValueError("Stale evidence: "+name)
        return arm,name,"verified"
    w=Workflow(instance,due)
    start=perf_counter()
    policy=Policy(w)
    ref=0
    if checkpoint:
        saved=json.loads(checkpoint.read_text())
        if saved["identity"]!=identity:
            raise ValueError("wrong checkpoint")
        theta=np.array(saved["parameters"])
        history=[]
    else:
        scale=None
        if arm!="untrained":
            ref=1
            base=mineft.run(w).result()
            scale=np.array([base[k] for k in METRICS])
            scale[3]=.01*sum(w.deadlines.values())
        theta,history=train(policy,seed,arm,scale,episodes)
    training=perf_counter()-start
    model.write_text(json.dumps(dict(identity=identity,parameters=theta.tolist())))
    ledger.write_text(json.dumps(history))
    start=perf_counter()
    with gzip.open(trace,"wt",compresslevel=2) as log:
        env,pairs,times=policy.run(theta,arm,log)
    inference=perf_counter()-start
    env.write_schedule(schedule)
    result=replay_schedule(instance,due,schedule)
    if env.result()!=result or (history and any(result[k]!=min(history,key=lambda h:h["loss"])[k] for k in METRICS)):
        raise ValueError("deterministic replay mismatch")
    with gzip.open(trace,"rt") as log:
        forks=sum(len(json.loads(line)["probes"]) for line in log)
    data=dict(identity=identity,**result,training_s=training,inference_with_logging_s=inference,
              score_ms_mean=1000*np.mean(times),score_ms_p95=1000*np.quantile(times,.95),
              reference_steps=ref*policy.n,training_steps=len(history)*policy.n,
              updates=max(0,len(history)-1),trained_episodes=len(history),
              training_pairs=sum(h["pairs"] for h in history),eval_pairs=pairs,
              eval_forks=forks,eval_fork_steps=forks,model_bytes=model.stat().st_size,
              hashes={p.name.split(".")[-1]+p.parent.name:sha(p) for p in (schedule,trace,model,ledger)})
    temp=record.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(record)
    return arm,name,round(training,2)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--dev",action="store_true")
    parser.add_argument("--reload",type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--only",default="")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    config=freeze()
    if args.dev:
        config["episodes"]=3
        paths=sorted((PRIOR.parent/"development/data").glob("dev_300*.json"))
        cases=[(p,p.with_suffix(".csv"),48000+i) for i,p in enumerate(paths)]
    else:
        cases=[(p,Path("deadlines")/(p.stem+".csv"),s) for p,_,s,_ in evaluation_plan("data")]
    config["plan"]=[(p.stem,s) for p,d,s in cases]
    lock=args.out/"protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=config:
        raise ValueError("Protocol differs. Use fresh output directory.")
    lock.write_text(json.dumps(config,indent=2))
    jobs=[]
    for arm in ([args.arm] if args.arm else ARMS):
        for p,d,s in cases:
            name=p.stem+"__seed"+str(s)
            if args.only not in name:
                continue
            ck=args.reload/arm/"models"/(name+".json") if args.reload else None
            if ck and args.reload.resolve()==args.out.resolve():
                raise ValueError("reload into separate folder")
            jobs.append((p,d,s,arm,args.out,config["episodes"],ck))
    if not jobs:
        raise ValueError("empty plan")
    with Pool(args.workers) as pool:
        for i,result in enumerate(pool.imap_unordered(run,jobs),1):
            print(i,len(jobs),*result,flush=True)

if __name__=="__main__":
    main()
