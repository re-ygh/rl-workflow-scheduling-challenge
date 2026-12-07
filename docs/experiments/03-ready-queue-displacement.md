# Ready queue displacement experiment

Frozen on 4 December 2026. Parent commit ce69451. The question is whether pricing the delay imposed on the earliest-due competing ready task improves a full-coverage actor under exactly 20 training episodes per instance. The archived interval actor is the engineering reference. Test all four raw metrics with lower values preferred. Evaluate all 30 synthetic DAGs as paired blocks, and five seeds for each of three Pegasus topologies descriptively. Use the course inputs and deadlines, including synthetic seed 42 + 1000(k−1) and Pegasus seeds 42 through 4042 in steps of 1000.

Four development workflows used 60, 120, 90 and 160 tasks and seeds 8101–8104. Select the new arm with smallest unweighted mean of four ratios of development group means relative to the control. The control used gamma 0.96 and zero displacement. Candidate (discount, initial penalty) values were (0.96, 4), (0.99, 4) and (0.99, 12). Relative scores were 0.8611, 0.8759 and 0.8938. Freeze (0.96, 4). Validation uses independent replay. Repeated use of the official dataset in earlier research limits generalization claims.

From deadline-priority-experiment run:

```powershell
python -B queue_pilot.py
python -B queue_policy.py run --episodes 20 --workers 10 --tardiness-reward interval --output queue-results
python -B queue_evaluate.py
```

The matched controls remove the new displacement feature, both action-conditioned forecasts, or state-dependent preferences. An initialized actor runs without training. Results, models, decision traces and replayable schedules belong in queue-results. Development results are in queue-pilot. The paper's aggregate DAQ-TORL values are descriptive. A verified paired DAQ-TORL reference is external to the supplied archive.


## Outcomes

All 225 run/control schedules passed replay. Mean tardiness improved in S3, CyberShake and Inspiral and worsened in S1, S2 and Montage against the previous interval actor. None of the four synthetic comparisons with that actor passed Holm correction. Inspect [the paired tests](../../deadline-priority-experiment/queue-results/paired.csv) and [group means](../../deadline-priority-experiment/queue-results/groups.csv). The follow-up added a separately ablated deadline exposure feature.
