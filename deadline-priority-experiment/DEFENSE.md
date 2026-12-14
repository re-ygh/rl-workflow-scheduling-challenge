# 12-minute research defense

> **Archived defense (2026-11-30).** This guide belongs to the earlier study. The current defense for the final 45-run submission is in [`../docs/defense/`](../docs/defense/README.md).

**Title**  
Occupancy-aware child forecasts for event-driven workflow scheduling

Open `research-defense.pptx` and a PowerShell terminal in the project directory. The manuscript and the three PNGs in `pressure-results/submission-2026-11-30/figures/` serve as supporting evidence. Use the benchmark terms **makespan**, **energy**, **cost**, and **tardiness** throughout. Run `python -B demo.py` once before the meeting so you know the terminal output.

## 0:00–1:30 · The scheduling decision

Draw two tasks and an arrow, **A → B**. A sends a file to B. Suppose the cloud machine finishes A at 4 s, and sending the file to the fog machine takes 6 s. If A runs on the fog machine, it finishes at 6 s and B can use the result immediately there. Ask the audience to compare 10 s with 6 s for B. Now assume B's preferred VM is already busy and explain why its release time matters too.

Say that the official benchmark has hundreds of tasks and several heterogeneous VMs. At an event, the action is one joint task and machine placement. Explain the four physical metrics in their original units.

## 1:30–3:30 · The hypothesis and the forecast

Show manuscript page 4. For each possible placement of a ready parent, use its projected finish and the dependency data to estimate when each direct child could complete on each of the VMs. Keep the best child destination in the calculation and include the VMs' current reservation end times. Compare that answer with the otherwise identical calculation that assumes each destination is immediately available.

Point to the three features logged for every candidate: latest child completion delay, average predicted child tardiness, and largest added delay from occupation. The method's research contribution is the **explicit mechanism and its matched comparison**. The hypothesis is that this added information improves the quality of complete schedules.

## 3:30–5:20 · How the policy decides

Show manuscript page 5. Explain that, with 10 ready jobs and five free VMs, the learned policy evaluates all 50 pairs. Four linear heads produce scores, and a learned mixer weights them based on resource availability, progress, deadline pressure, and accumulated outcomes. The categorical actor samples from its scores during training. A saved policy chooses the highest-scoring pair in deterministic inference.

Open the weight trace in `pressure-results/submission-2026-11-30/figures/behavior-and-forecasts.png`. Describe where a weight rises and what that says about the model's state inputs. The plotted values alone cannot establish why one particular action changed.

## 5:20–7:00 · Live demonstration

```powershell
python -B demo.py
```

Explain the feasible/scored counts and use the two printed alternatives to show what the learned score and the forecast capture. The demo selects an illustrative logged decision, so use the aggregate experiments for performance claims. Explain that the replay checked the full schedule and recalculated the outcomes. The supplied evaluator enforces precedence, deterministic timing, and machine availability.

In the default replay, decision 170 scores all nine feasible pairs. For task T380, the actor chooses VM_C1. The child forecast on that option includes a 41.7-second occupancy penalty, yet has a lower projected latest child completion delay than the displayed VM_F3 alternative. Show the logits alongside the forecast. The learned score includes all pair inputs and uses the four current weights.

If asked to regenerate a schedule from the model, use the deterministic-inference command in `START_HERE.md`. If running the demonstration offline, show the saved artifact `pressure-results/submission-2026-11-30/demo-output.txt`.

## 7:00–10:15 · What the experiments found

Show manuscript page 6 or `pressure-results/submission-2026-11-30/figures/paper-comparison.png`. Explain 30 independent synthetic DAGs and three fixed Pegasus topologies with five seeds each. Report 20 episodes per trained run, then deterministic evaluation.

Show the ablation chart. Discuss the comparison with the simpler forecast first. Next show what happens when the actor lacks forecasts, when weights stay fixed, and when the actor is initialized without learning. Select one outcome that favored the full method and one that favored a control from the actual tables. Use the sign legend and check the numeric effect and confidence interval in `pressure-results/submission-2026-11-30/ablation_paired_stats.csv`.

Explain the forecast error chart on page 8. Its measured target is direct-child completion under a bounded earliest-finish continuation. The reported errors are conditional on the children becoming observable within the rollout budget. The full actor itself makes no hypothetical simulator calls while scheduling.

## 10:15–12:00 · What the evidence supports

Start with feasibility and reproducibility: the complete benchmark validated and the full action traces expose the policy's choices. Discuss the result of the scientific hypothesis separately. If the forecast gives mixed benefits, state which measured outcomes improved and where performance worsened. Show why optimizing four conflicting objectives, including tardiness, remains difficult.

State that the DAQ-TORL paper reports group aggregates and the verified same-evaluator schedules would be needed for a paired superiority claim. The matched tests you can defend use the four implemented controls. End by explaining one next experiment, such as modeling future competition beyond immediate children.

## Likely questions

**Why do you call this RL?**  
The actor samples real assignments from a trainable categorical distribution, receives a reward from the resulting schedule, and learns through discounted policy gradients with a state-value baseline.

**How do you prove that learning decides the action?**  
The full audit checks candidate coverage and confirms that every recorded action is the highest learned logit at deterministic inference. The official replay independently verifies feasibility and timings.

**Where do the deadline values come from?**  
The benchmark supplies one calibrated due date per task. Both training and replay read the same CSV supplied with the instance.

**How do you know adaptation helped?**  
The trace demonstrates adaptation. The retrained fixed-weights ablation measures whether enabling it helped specific outcomes under the same episode budget.

**Why could smaller forecast error fail to improve the final schedule?**  
The forecast observes local successors and current occupancy. It omits many future assignments. The policy also trades child timing against energy, cost, and deadline pressure across the rest of the graph.

**Can you claim to beat DAQ-TORL?**  
We can compare the published group means descriptively. A verified paired conclusion requires its run-level schedules or baseline implementation under the released evaluator.
