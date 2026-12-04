# Deadline exposure across the projected finish gap

This exploratory follow-up was designed after inspecting experiment 03 on the official tasks. The earlier displacement actor sometimes protects one rival at the expense of several others. For every pair, measure its finish gap above the earliest finish available at the event. Count the fraction of ready effective deadlines in that gap. Learn a coefficient on log(1 + gap / time scale) multiplied by one plus that fraction. The flat-gap ablation retains the same new parameter and initialization with the fraction set to zero. The original displacement feature and child estimator remain in the full policy.

Four fresh development DAGs of 75, 125, 105 and 155 tasks with seeds 9011 to 9014 compare starting penalties 0, 4, 16 and 48. The zero setting also learns. At 20 episodes, ratios of mean normalized outcomes are 1.0000, 0.8774, 0.9151 and 0.9131. Freeze penalty 4 and discount 0.96 before this model's official evaluation. The official benchmark is a repeated exploratory evaluation. The earlier full model and published DAQ aggregates are secondary comparators. Primary engineering comparison uses ce69451's interval arm. The same significance and grading thresholds apply as in experiment 03.

From deadline-priority-experiment run:

```powershell
python -B pressure_pilot.py
python -B queue_pressure.py run --episodes 20 --workers 6 --tardiness-reward interval --variants full flat_gap fixed_weights untrained --output pressure-results
python -B pressure_evaluate.py
```

For the no-forecast and no-displacement controls, both the feature encoder and the actor of the follow-up return the exact corresponding experiment 03 representation and coefficients. Those matched 20-episode runs are shared. The independent command to retrain them is the same training command with --variants no_forecast no_displacement and a fresh output directory. Each run and control has the same instance and seed on both sides. Schedules and data are in pressure-results.


Prospective secondary replication fixed before running: eight layered DAGs with seeds 15011–15018, task counts 80, 110, 140 and 170 repeated twice, communication multipliers 2, 8, 20, 80 rotated for the second block. Compare frozen exposure and prior interval actors at 20 episodes. Report all four metrics descriptively. Use python -B pressure_replication.py. Outputs are in pressure-replication. These workflows share the development generator.

## Outcomes

The final policy improved 11/24 official group means against ce69451. All 45 schedules passed replay and all 2,379,246 pair logits were recovered from checkpoints over 37,500 decisions. The exposure fraction alone changed 25 greedy choices on the trained trajectory. Its matched flat-gap control produced no Holm-significant synthetic differences. The additional uniform control was bettered on 27/30 synthetic tardiness outcomes, adjusted p = 1.30e-5. No official internal four-metric superiority is supported. The follow-up improved average tardiness by 35.91% on eight new layered workflows, comprising six zero ties, one gain and one loss. See [raw group results](../../deadline-priority-experiment/pressure-results/groups.csv) and [manuscript](../../deadline-priority-experiment/pressure-results/delivery/manuscript.pdf).
