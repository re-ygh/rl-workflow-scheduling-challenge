"""Parameter-space actor critic. No paper target or prior test actions enter the policy."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmark.core import EventDrivenEnv
from rlsched.fastfork import fast_fork
from rlsched.baselines.mineft import choose

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "docs/experiments/47-single-run-scorecard/prior.json"
METRICS = ("makespan_s","energy_j","cost_cents","sla_tardiness_s")
ARMS = ("full","fixed_weights","no_central","no_future","untrained")
# Rows map progress, ready pressure, cost drift and recent lateness to preference logits.
GATE = np.array([[.15,-.06,-.11,-.10],[-.08,.08,-.13,-.08],
                 [-.12,.13,.55,-.15],[.05,-.15,-.12,.55]])
START = np.r_[np.log(json.loads(PRIOR.read_text())["weights"]), np.log([.08,.07]), GATE.ravel()]

class Policy:
    def __init__(self,w):
        self.w=w
        self.n=len(w.tasks)
        self.mi=np.array([t.mi for t in w.tasks])
        self.speed=np.array([v.mips for v in w.vms])
        self.rate=np.array([v.price_cent_per_s/v.mips for v in w.vms])
        self.price=self.rate/self.rate.mean()
        self.z=(self.rate-self.rate.mean())/(self.rate.std() or 1.)
        self.scale=self.mi.mean()/self.speed.mean()
        self.dur=self.mi[:,None]/self.speed
        self.due=np.array([w.deadlines[t] for t in w.task_ids])
        power=np.array([v.active_w-v.idle_w for v in w.vms])
        self.energy=self.dur*power/(self.scale*max(1e-12,power.mean()))
        self.cost=self.mi[:,None]/self.mi.mean()*(self.rate/np.average(self.rate,weights=self.speed)-1)
        self.size=self.mi/self.mi.mean()
        self.std=self.mi.std() or 1.
        self.path=np.zeros(self.n)
        from graphlib import TopologicalSorter
        for t in reversed(list(TopologicalSorter(w.parents).static_order())):
            self.path[w.tindex[t]]=max((self.mi[w.tindex[c]]+self.path[w.tindex[c]] for c in w.children[t]),default=0.)
        self.path/=max(1.,self.path.max())
        self.cheaper=np.maximum(0,self.price[:,None]-self.price)
        self.index=np.arange(len(self.speed))

    def run(self,theta,arm,log=None):
        return self.continue_from(EventDrivenEnv(self.w), theta, arm, log)

    def continue_from(self, env, theta, arm, log=None, *, rescore=None,
                      max_steps=None, stop_task=None):
        """Resume a simulator fork using only feedback from assignments in its prefix."""
        if log is not None and rescore is not None:
            raise ValueError("Interventions must use their own prediction trace")
        w=self.w
        state=env.observe()
        coeff=np.exp(theta[:13])
        gate=theta[13:].reshape(4,4)
        lag=drift=0.
        for decision in env.decisions:
            task = w.tindex[decision["task_id"]]
            vm = w.vindex[decision["vm_id"]]
            drift = .9 * drift + .1 * self.cost[task, vm]
            lag = .85 * lag + .15 * max(0., (decision["finish_s"] - self.due[task]) / self.scale)
        pairs=0
        arrivals=np.zeros_like(self.dur)
        seen=set()
        timing=[]
        begin_step = len(env.decisions)
        end = self.n if max_steps is None else min(self.n, begin_step + max_steps)
        for step in range(begin_step, end):
            begin=perf_counter()
            ready,free=state["ready_tasks"],state["free_vms"]
            r,f=len(ready),len(free)
            now=env.time
            for t in ready:
                if t not in seen:
                    seen.add(t)
                    for p in w.parents[t]:
                        arrivals[w.tindex[t]]=np.maximum(arrivals[w.tindex[t]],
                            [env.finish[p]+w.transfer_s(p,t,env.placement[p],v) for v in w.vm_ids])
            ti=np.array([w.tindex[t] for t in ready])
            vi=np.array([w.vindex[v] for v in free])
            avail=np.maximum(now,list(env.available.values()))
            finish=np.maximum(arrivals[ti],avail)+self.dur[ti]
            ft=finish[:,vi]
            tau=(ft-now)/self.scale
            slack=(self.due[ti,None]-ft)/self.scale
            late=np.maximum(0,-slack)
            slack=np.maximum(slack,0)
            slack/=1+slack
            path=self.path[ti,None]
            cost=self.cost[ti][:,vi]
            sized=(self.mi[ti]-self.mi[ti].mean())[:,None]/self.std
            wait=(self.cheaper[vi][None,:,:]/(1+np.maximum(0,finish[:,None,:]-ft[:,:,None])/self.scale)).max(2)
            progress=step/self.n
            context=np.array([2*progress-1,(r-f)/(r+f),np.tanh(4*drift),np.tanh(lag)])
            pref=np.ones(4) if arm=="fixed_weights" else np.exp(gate@context)
            pref/=pref.sum()
            a=coeff
            m=-tau+a[5]*path-a[6]*tau*(1+path)
            e=-a[2]*self.energy[ti][:,vi]
            c=-(a[0]+a[1]*progress+a[7]*slack+a[8]*(f/len(w.vms))**3/r)*cost
            c-=a[9]*sized*self.z[vi]+a[10]*self.size[ti,None]*wait
            l=-a[3]*late-a[4]*slack
            base=pref[0]*m+pref[1]*e+pref[2]*c+pref[3]*l
            # Conditional next VM release lower bound. If a VM remains free,
            # ready-set exhaustion may still delay the next event.
            release=spill=np.zeros_like(ft)
            if arm!="no_future":
                other=np.where(vi[:,None]==self.index,np.inf,avail).min(1)
                release=np.minimum(ft,other)-now
                # Track the largest remaining ready rival, excluding the chosen task.
                # Predict its earliest-finish VM after reserving this pair.
                if r>1 and arm!="no_central":
                    top=np.argpartition(self.mi[ti],-2)[-2:]
                    i,j=sorted(top,key=lambda k:-self.mi[ti[k]])
                    rival=np.where(np.arange(r)==i,j,i)
                    alt=finish[rival].copy()
                    best=alt.argmin(1)
                    before=alt[np.arange(r),best]
                    alt[np.arange(r),best]=np.inf
                    second=alt.argmin(1)
                    delayed=np.maximum(ft,arrivals[ti[rival]][:,vi])+self.dur[ti[rival]][:,vi]
                    switch=(best[:,None]==vi)&(delayed>alt[np.arange(r),second,None])
                    spill=switch*(self.price[second]-self.price[best])[:,None]*self.size[ti[rival],None]
            scores=base-pref[0]*a[11]*release/self.scale-pref[2]*a[12]*spill
            if scores.size!=len(state["candidates"]) or scores.size!=r*f:
                raise ValueError("coverage")
            if rescore is not None:
                scores = rescore(env, state, base.ravel(), scores.ravel(), pref,
                                 release.ravel(), spill.ravel())
                if scores.shape != (r*f,) or not np.isfinite(scores).all():
                    raise ValueError("incomplete or invalid counterfactual scores")
            pick=int(scores.argmax())
            u,v=divmod(pick,f)
            action=(ready[u],free[v])
            elapsed=perf_counter()-begin
            pairs+=r*f
            if log is not None:
                timing.append(elapsed)
                ids=[(p["task_id"],p["vm_id"]) for p in state["candidates"]]
                if ids!=[(t,b) for t in ready for b in free] or not np.isfinite(scores).all():
                    raise ValueError("invalid action set or scores")
                if not np.allclose(ft.ravel(),[p["eft_s"] for p in state["candidates"]],rtol=1e-12):
                    raise ValueError("transfer mismatch")
                audit=[]
                if step%48==0 and arm!="no_future":
                    for k in sorted({pick,(pick+len(ids)//2)%len(ids)}):
                        branch=fast_fork(env)
                        nxt=branch.step(*ids[k])
                        if not branch.done:
                            audit.append([k,float(release.flat[k]),branch.time-now])
                        else:
                            audit.append([k,None,None])
                log.write(json.dumps(dict(step=step,time=now,ready=ready,free=free,mask_excluded=[],
                    count=len(ids),scores=scores.ravel().tolist(),weights=pref.tolist(),chosen=action,
                    release=release.ravel().tolist(),spill=spill.ravel().tolist(),probes=audit,
                    without_forecast=int(base.argmax()),latency_ms=elapsed*1000),separators=(",",":"),allow_nan=False)+"\n")
            drift=.9*drift+.1*cost[u,v]
            lag=.85*lag+.15*late[u,v]
            state=env.step(*action)
            if stop_task is not None and action[0] == stop_task:
                break
        return env,pairs,timing

def train(policy,seed,arm,scale,episodes):
    rng=np.random.default_rng(seed)
    if arm=="untrained":
        return rng.normal(0,.35,len(START)),[]
    center=START.copy()
    # Vector Monte Carlo critic at the episode start; parameter-space REINFORCE.
    value=None
    ledger=[]
    best=float("inf")
    objective=np.array([1.,1.,6.,.24])
    for ep in range(episodes):
        sigma=(.52 if ep<10 else .26)*np.r_[np.ones(13),np.full(16,.25)]
        noise=rng.standard_normal(len(center)) if ep else np.zeros(len(center))
        theta=center+sigma*noise
        env,count,_=policy.run(theta,arm)
        result=env.result()
        reward=-np.array([result[k] for k in METRICS])/scale
        if value is None:
            value=reward.copy()
        adv=float(objective@(reward-value))
        loss=float(-objective@reward)
        ledger.append(dict(episode=ep+1,loss=loss,critic=value.tolist(),advantage=adv,
                           parameters=theta.tolist(),pairs=count,**result))
        # Diagonal Gaussian natural gradient; clip large reward surprises.
        center+=.12*np.tanh(adv/.03)*sigma*noise
        value+=.25*(reward-value)
        if loss<best:
            best=loss
            winner=theta.copy()
        if ep==9:
            center=winner.copy()
    return winner,ledger
