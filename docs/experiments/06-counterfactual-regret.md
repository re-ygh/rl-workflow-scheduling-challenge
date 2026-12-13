# Experiment 06. Externality-aware counterfactual regret scoring

## Question

Does learning the effect of a placement on competing placements and future descendants improve the team's event-driven scheduler? The proposed policy estimates action effects with supervised paired simulator forks, conditions its forecast on the complete feasible set, and learns recurrent objective weights. The previous deadline-exposure submission is the primary team comparator. Minimum-EFT, uniform random and a paper-based DAQ-TORL reconstruction use the same simulator and fixed due dates. The reimplementation is labelled separately from the reported paper means.

## Protocol

The candidate development pool comprises synthetic repeats 1?3 and seed 42 on CyberShake, Inspiral and Montage. The actual first CPU panel used repeat 1 from each synthetic group and seed 42 on each scientific topology. Every learned run received 20 RL episodes. The full model and most ablations also received a single minimum-EFT imitation rollout with extra updates recorded in the budget. The main CPU trial uses smaller replay batches and samples fewer forks than the prompt's starting settings. The cost of the different components means matching episodes alone does not match compute. Each independent audit replays the simulator and checks the logged feasible set, all scores and the chosen argmax.

- The original pilot regressed on all four outcomes on S1 repeat 1.
- The CPU profile reached zero tardiness and a small cost reduction on that input, with worse makespan and energy compared with the submitted actor. Full, no-future, fixed-preference and no-central-module runs produced byte-identical schedules there. The result gives no evidence that the forecast or the weights improved the schedule.
- Direct probe supervision alone reached the prompt's rank-correlation threshold on one target. Contrastive prediction anchored on the strongest forecast-free learned score reached it on seven targets out of nine on S1 repeat 1. Several of the highest-correlation targets have explicit analytic priors. An adaptive PPO pilot still fell short of the weight-variation gate.
- No confirmatory result or paired statistical superiority against the printed DAQ-TORL means follows from this panel. The paired test code requires a same-instance comparator, with 30 independent synthetic DAGs for a confirmatory claim.

## Reproduction and evidence

Run from the experiment folder. The original course materials and prior submission files were preserved.

```powershell
python -B -m analysis.integrity
python -B -m unittest discover -s research_tests -v
python -B -m analysis.audit local-runs/eacr/combined-dev
python -B -m benchmark.batch_validate --schedules local-runs/eacr/combined-dev/schedules --output local-runs/eacr/combined-dev/validated_metrics.csv --allow-partial
python -B -m analysis.stats local-runs/eacr/cpu-dev --also local-runs/eacr/cpu-synthetic-dev --also local-runs/eacr/cpu-s3-dev --output local-runs/eacr/combined-dev/results
```

[Run guide](../../deadline-priority-experiment/README_EACR.md) ? [Development manuscript](../../deadline-priority-experiment/eacr-paper/manuscript.md) ? [Replayed CPU panel](../../deadline-priority-experiment/local-runs/eacr/combined-dev/validated_metrics.csv) ? [Matched CPU panel](../../deadline-priority-experiment/local-runs/eacr/combined-dev/results/group_comparisons.csv) ? [S1 ablations](../../deadline-priority-experiment/local-runs/eacr/cpu-s1/results/per_run_metrics.csv) ? [Contrast forecasts](../../deadline-priority-experiment/local-runs/eacr/contrast-dev/results/forecasts.csv) ? [Independent score auditor](../../deadline-priority-experiment/analysis/audit.py)

## Six-workflow CPU panel

All six schedules passed independent replay and the complete 5,250-decision score audit. All reached zero tardiness and slightly lower cost than the corresponding current-submission schedules. Makespan rose by 0.09 to 2.04 percent and energy rose by 0.06 to 1.42 percent. Every outcome matched the minimum-EFT reference to numerical precision. On S1 repeat 1, removing the imitation warm start produced 2.45 million seconds of tardiness. The other four ablations matched the full schedule. Together these observations point to the imitation as the main explanation for the CPU profile's result on that S1 input.

The frozen bounded-preference configuration subsequently passed the S1 development gates. It still matched the minimum-EFT schedule on that input. The first update-matched no-future run also matched it. The team submission remains the group-level comparison reference throughout the full evaluation. [Frozen configuration](../../deadline-priority-experiment/config/eacr-frozen.json) ? [Run record](../../deadline-priority-experiment/eacr-paper/LOG.md) ? [Optimistic joint bounds](../../deadline-priority-experiment/local-runs/eacr/combined-dev/results/joint_bounds.csv)

## Frozen benchmark

The 45 schedules passed the official batch validator. The audit reconstructed 37,500 decisions and checked all feasible score lists and selected argmax actions. All 45 runs gave the minimum-EFT physical outcomes and zero tardiness. Compared with the current submission, 10 of 24 group means improved. Only tardiness improved significantly on the paired synthetic DAGs. The four-component variation threshold passed on 13 runs. The forecast ranking threshold passed on 43 runs. Training exceeded ten minutes on 15 runs.

[Batch validation](../../deadline-priority-experiment/local-runs/eacr/official/full/validated_metrics.csv) ? [24 comparisons](../../deadline-priority-experiment/local-runs/eacr/official/results/group_comparisons.csv) ? [Paired statistics](../../deadline-priority-experiment/local-runs/eacr/official/results/stats_synthetic.csv) ? [Joint bounds](../../deadline-priority-experiment/local-runs/eacr/official/results/joint_bounds.csv)

The 72 matched ablation and control runs are complete. All 60 trained variants matched the gradient-update count of their corresponding full run. Fixed preferences matched all four physical outcomes on all 12 development workflows. Removing imitation introduced tardiness on all 12. Removing future estimation introduced tardiness on two. The result identifies the imitation warm start as the strongest source of the zero-tardiness behavior. [Matched ablation table](../../deadline-priority-experiment/local-runs/eacr/official/results/ablation_comparison.csv)
