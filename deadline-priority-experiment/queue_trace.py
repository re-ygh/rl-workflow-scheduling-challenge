"""Recover queue forecasts from each checkpoint and verify all archived logits."""
import gzip
import json
from pathlib import Path
import queue_policy as policy
from benchmark.batch_validate import evaluation_plan
from run import Workflow, ROOT, EventDrivenEnv, np
from analyze import write

def export(out):
    directory=out/"queue_forecasts"
    directory.mkdir(exist_ok=True)
    audit=[]
    for instance,group,seed,name in evaluation_plan(ROOT/"data"):
        stem=Path(name).stem
        env=EventDrivenEnv(Workflow(instance,ROOT/"deadlines"/instance.with_suffix(".csv").name))
        actor=policy.run.Actor(seed,"full")
        features=policy.run.Features(env.w)
        with np.load(out/"models/full"/(stem+".npz")) as model:
            actor.heads[:]=model["heads"]
            actor.gate[:]=model["gate"]
        state=env.reset()
        features.reset()
        flips=positive=decisions=0
        with gzip.open(out/"traces"/(stem+".jsonl.gz"),"rt") as trace, gzip.open(
                directory/(stem+".jsonl.gz"),"wt",compresslevel=3) as dest:
            for line in trace:
                event=json.loads(line)
                pairs,tasks,vms,finishes,_,x,g=features.encode(state,"full")
                logits,weights,_=actor.score(x,g)
                np.testing.assert_allclose(logits,[p[2] for p in event["pairs"]],atol=1e-10)
                chosen=int(logits.argmax())
                assert chosen==event["selected_index"]
                removal=logits-x[:,11:] @ (actor.heads[11:]@weights)
                flips+=int(removal.argmax())!=chosen
                delays=np.expm1(x[:,11])*features.time_scale
                positive+=np.count_nonzero(delays>1e-9)
                decisions+=1
                event_data=dict(decision=decisions,extra_rival_tardiness_s=delays.tolist())
                if x.shape[1]>12:
                    event_data["weighted_log_finish_gap"]=x[:,12].tolist()
                dest.write(json.dumps(event_data,
                                      separators=(",",":"))+"\n")
                features.update(tasks[chosen],vms[chosen],finishes[chosen])
                state=env.step(pairs[chosen]["task_id"],pairs[chosen]["vm_id"])
        assert env.done
        audit.append(dict(instance=instance.stem,group=group,seed=seed,decisions=decisions,
                          positive_pairs=positive,choices_changed=int(flips)))
    write(out/"displacement_audit.csv",audit)

if __name__=="__main__":
    export(ROOT/"queue-results")


