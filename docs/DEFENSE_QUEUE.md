# Scientific defense and live replay

> **Archived (2026-12-07).** This guide belongs to the earlier pressure study. The defense for the final 24-of-24 submission is in [`defense/README.md`](defense/README.md).

Use the PDF slide deck in deadline-priority-experiment/pressure-results/delivery. The complete talk takes about 12 minutes including the demonstration.

| Time | Slide | Speaking notes |
|---|---|---|
| 0:00–1:00 | Research question | Draw two ready tasks and two free VMs. A task may be urgent because a descendant has a tight deadline. Scheduling another task on its best VM can change that urgent task's earliest finish. State the four official outcomes and their units. |
| 1:00–2:00 | Two-task counterfactual | Work through the example aloud. The rival is already one second late on A. It becomes two seconds late on B. The input to the actor is the extra second. A rival already late can still accumulate additional penalty. |
| 2:00–3:00 | Full-coverage policy | Point out the ready-task by free-VM product. Every pair receives a child forecast and four head scores. State chooses the four weights and the deterministic actor picks the largest combined score. Describe event-time VM reservation and transfer delay. |
| 3:00–4:00 | First pilot | Explain the discounted interval reward. Relate the four development settings to the first study. All trainable controls received 20 episodes per workflow. Show the untrained and matched removal controls. |
| 4:00–5:15 | Finish gap | Explain how many other deadlines fall between the current best finish and the proposed finish. A new feature weights that gap. The flat-gap control learns the same coefficient with the exposure fraction zero. A separate fresh pilot selected the coefficient used on the benchmark. |
| 5:15–6:35 | Six groups | Read the signed gain table. Choose one gain and one regression. Compare their physical values in the manuscript. The denominator here is the previous interval actor. Avoid attributing all performance changes to modulation before considering the flat-gap control. |
| 6:35–7:45 | Paired tests | Explain the statistical unit. The 30 synthetic DAGs are independent blocks. The five scientific repeats belong to one topology per group. Distinguish the mean of within-DAG percentages from the percentage difference between group means. |
| 7:45–8:50 | Forecast checks | Explain the two-step rival fork, the 32-step child continuation and right censoring. A rival can gain another VM before a reservation ends. Explain why the forecast can overstate the cost. Show a raw trace and its parallel per-pair queue forecast. |
| 8:50–10:10 | Physical limit | Any real schedule obeys total work conservation and per-machine busy time at most makespan. The linear relaxation allows even fractional work. Its best joint gain against each printed group lies below the award threshold. The instructor's rerun could give different denominators. |
| 10:10–12:00 | Live replay | In the project directory run the command below. Compare the regenerated assignments with the archive. Open the four raw metrics and the group tables. Finish with the strongest supported internal finding and the outstanding verified external comparison. |

```powershell
cd deadline-priority-experiment
python -B queue_demo.py --study pressure
```

For questions about randomness, show a per-run JSON training curve and saved checkpoint. For questions about masking, open action_coverage.csv and a trace. For questions about reproducibility, show the model-size, runtime and simulator-step fields in runtime.csv. For questions about grading, open the numerical bounds and the course-reference inventory.

