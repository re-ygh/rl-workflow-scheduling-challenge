"""Measure the marginal decision effect of deadline modulation at inference."""
import gzip
import json
from pathlib import Path
import numpy as np
from benchmark import Workflow, EventDrivenEnv
from benchmark.batch_validate import evaluation_plan
from analyze import write
from run import ROOT

def main():
    out = ROOT / "pressure-results"
    audits = []
    for instance, group, seed, filename in evaluation_plan(ROOT / "data"):
        stem = Path(filename).stem
        workflow = Workflow(instance, ROOT / "deadlines" / instance.with_suffix(".csv").name)
        env = EventDrivenEnv(workflow)
        scale = max(1.0, float(np.median([t.mi for t in workflow.tasks])) / max(v.mips for v in workflow.vms))
        with np.load(out / "models/full" / (stem + ".npz")) as model:
            gap_head = model["heads"][-1]
        changes = exposed = 0
        state = env.observe()
        with gzip.open(out / "traces" / (stem + ".jsonl.gz"), "rt") as traces, gzip.open(
            out / "queue_forecasts" / (stem + ".jsonl.gz"), "rt") as forecasts:
            for trace_line, forecast_line in zip(traces, forecasts, strict=True):
                trace = json.loads(trace_line)
                forecast = json.loads(forecast_line)
                assert trace["decision"] == forecast["decision"]
                finish = np.array([p["eft_s"] for p in state["candidates"]])
                log_gap = np.log1p((finish - finish.min()) / scale)
                modulation = np.array(forecast["weighted_log_finish_gap"]) - log_gap
                assert np.all(modulation >= -1e-10)
                exposed += np.count_nonzero(modulation > 1e-9)
                scores = np.array([p[2] for p in trace["pairs"]])
                contribution = modulation * (gap_head @ trace["weights_M_E_C_L"])
                changes += int((scores - contribution).argmax()) != trace["selected_index"]
                state = env.step(*trace["selected_pair"])
        assert env.done
        audits.append(dict(group=group, instance=instance.stem, seed=seed, decisions=len(env.decisions),
                           modulated_pairs=int(exposed), choices_changed=int(changes)))
    write(out / "modulation_audit.csv", audits)

if __name__ == "__main__":
    main()

