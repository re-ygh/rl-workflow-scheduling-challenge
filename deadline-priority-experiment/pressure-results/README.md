# Deadline exposure submission

Open the [English manuscript](delivery/manuscript.pdf) and [defense slides](delivery/defense.pdf). The presentation includes a checkpoint-to-schedule live replay. [Timed notes](../../docs/DEFENSE_QUEUE.md) · [Reproduction commands](../../docs/REPRODUCE_QUEUE.md).

## Official group comparisons

The proposed policy lowers 11/24 group means against the previous interval parameters. It exceeds the strict five-percent threshold in 3/24 descriptive comparisons with rounded paper means. The target is simultaneous improvement for each group and metric against a verified DAQ-TORL run.

| Group | Makespan gain | Energy gain | Cost gain | Tardiness gain |
|---|---:|---:|---:|---:|
| S1 | +0.07% | +0.07% | +0.12% | +42.68% |
| S2 | -1.54% | -1.09% | -0.05% | -258.40% |
| S3 | -0.45% | -0.31% | -0.06% | +94.86% |
| CyberShake | +0.55% | +0.44% | -0.26% | +99.28% |
| Inspiral | -0.60% | -0.43% | -0.01% | -513.90% |
| Montage | +0.61% | +0.54% | -0.96% | +9.94% |


Positive values mean a lower group mean than the previous interval actor. Full raw values, sample SDs and printed comparisons appear in [groups.csv](groups.csv).

## Course checklist

| Requirement | Evidence and status |
|---|---|
| Official inputs and evaluator | 72 input, deadline, simulator and test files match the supplied student ZIP byte for byte. [Hashes](release_verification.csv) |
| Full learned decision authority | Independently audited 37,500 decisions and 2,379,246 pair scores. [Coverage](action_coverage.csv) and [checkpoint feature audits](displacement_audit.csv) |
| Per-action future reasoning | Every pair has three child predictions plus a rival prediction and pressure-weighted finish gap. 410 offline rival probes and bounded child probes measure uncertainty empirically. [Forecasts](queue_forecasts) · [Rival errors](rival_probes.csv) · [Child errors](child_probes.csv) |
| Adaptive multi-objective weights | Four context-dependent weights per event with run-level ranges. [Raw traces](traces) · [Ranges](action_coverage.csv) |
| Per-instance training and exact output | 45 deterministic schedules with 20 episodes per trained run, zero for the initialized control. [Schedules](schedules) · [Replay](validated_metrics.csv) · [Models](models) · [Learning curves](runs) |
| Original mechanism and ablations | Displacement, deadline exposure, flat-gap control, disabled forecasts, equal preferences, no queue features and initialized control. Independent uniform behavioral schedules are also included. [Paired controls](paired.csv) · [Uniform control](chance) |
| Six groups and inferential statistics | Physical means and sample SDs. Thirty matched synthetic blocks, bootstrap intervals, Wilcoxon tests, Holm correction and rank-biserial effects. [Group table](groups.csv) · [Four-metric chart](outcomes.png) · [Comparison to first study](paired_vs_first_study.csv) |
| Budget, research report and defense | Runtime, gradient counts, models, latency and explicit offline diagnostic steps. [Runtime](runtime.csv) · [Hardware](hardware.json) · [Manuscript and defense](delivery) |
| Verified DAQ and excellence tier | Pending external reference. All six optimistic joint-gain ceilings are below 5% against rounded paper means. [Bounds](bounds.csv) · [Original archive inventory and reference procedure](../../docs/COURSE_REFERENCE.md) |


The student ZIP does not include the as-executed DAQ-TORL scheduler or its matched schedules. The paper comparison is descriptive. The submission supports a research assessment with both gains and regressions. Award qualification and a grade require the instructor's evaluation.
