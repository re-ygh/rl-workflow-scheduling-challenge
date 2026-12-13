"""Charge a projected finish gap by the share of ready deadlines it crosses."""
import queue_policy as queue
from run import np
from scheduler import Actor

INITIAL_GAP = 4.0

class PressureFeatures(queue.QueueFeatures):
    def encode(self,state,variant):
        pairs,tasks,vms,finish,forecast,x,g=super().encode(state,variant)
        if variant in ("no_displacement", "no_forecast"):
            return pairs,tasks,vms,finish,forecast,x,g
        feature=np.zeros_like(finish)
        if variant not in ("no_displacement","no_forecast"):
            # Each distinct ready task contributes one deadline to the CDF.
            due=np.sort(self.effective_due[tasks[::len(state["free_vms"])]])
            earliest=finish.min()
            exposed=(np.searchsorted(due,finish,side="right")-np.searchsorted(due,earliest,side="right"))/len(due)
            if variant == "flat_gap":
                exposed = 0.0
            feature=np.log1p((finish-earliest)/self.time_scale)*(1+exposed)
        return pairs,tasks,vms,finish,forecast,np.column_stack((x,feature)),g


class PressureActor(queue.QueueActor):
    def __init__(self,seed,variant):
        super().__init__(seed,variant)
        if variant in ("no_displacement", "no_forecast"):
            return
        # Prior for short completion gaps. Every coefficient subsequently learns.
        self.heads=np.vstack((self.heads,np.full(4,-INITIAL_GAP)))
        self.parameters=self.heads,self.gate,self.value
        self.first[0]=np.zeros_like(self.heads)
        self.second[0]=np.zeros_like(self.heads)

queue.run.VARIANTS = (*queue.run.VARIANTS, "flat_gap")
queue.run.Actor=PressureActor
queue.run.Features=PressureFeatures
queue.run.DEFAULT=queue.run.ROOT/"pressure-results"

if __name__=="__main__":
    queue.run.main()



