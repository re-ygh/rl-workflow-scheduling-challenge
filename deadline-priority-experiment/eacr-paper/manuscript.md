# Externality-aware counterfactual regret scoring

Research Challenge 02 development manuscript. Benchmark outcomes come from the supplied evaluator. All reported development results apply to the individual inputs used in the experiments.

## Abstract

An event-driven scheduler choosing a ready task and free VM changes which resources and descendants are subsequently available. We test a learned correction to a multi-objective Q-score based on short, matched counterfactual continuations. Induced attention supplies context across the full feasible action set. An explicit probabilistic head predicts nine consequences, including child release, critical-path effects, contention and subsequent objective increments. A separate recurrent controller supplies four objective weights. The evaluator preserves makespan, energy, cost and tardiness in their original units. The first 20-episode pilot produced a valid and auditable schedule but raised all four outcomes relative to the team's previous S1 schedule on that input. Four makespan targets against the rounded paper means also fall below physical lower bounds.

## Problem and mechanism

A task is ready once every parent has completed. A machine is free if its next available time is at most the current event time. The released simulator forms the full ready-task by free-VM product. For each pair it estimates start from the event time, VM availability and the latest parent-data arrival. Reserving a VM excludes other assignments until the selected task completes. Every evaluation action is the deterministic argmax of learned scores across the full product.

A pair can have a low projected finish and still delay other ready tasks by reserving a scarce VM. Pair tokens combine the reported projection, static graph and VM attributes, relative finish and slack, current load and candidate-conditioned child timing. A two-layer bidirectional message-passing encoder uses incoming and outgoing mean and maximum aggregates. Induced attention exchanges information through a fixed bank of learned inducing points. An analytic child estimate is available when the other parents are already assigned. The scheduler separately estimates the precedence release time and the minimum time at which parent data can reach the same destination.

The forecast head receives the contextualized pair token. For each sampled training action, the benchmark state is forked and the action executed, followed by a fixed number of decisions from the current deterministic learned policy. Candidates share a current-state anchor. The top policy action uses the second-ranked action as its reference. Other candidates use the top action. All continuations use identical deterministic selection rules. The labels include differences in child-data readiness, projected fastest-machine critical-path completion, horizon-end makespan, lost currently ready action opportunities, assigned descendant tardiness and four post-action objective increments. Horizon-end makespan is the maximum finish among assigned tasks at the probe endpoint. It approximates the tail of the workflow only to the extent that the bounded rollout captures it. The model learns a mean and a diagonal log variance per label. Training logs identify targets excluded from the forecast loss.

With preference vector w and horizon mixture lambda, the score is the weighted sum of Q-short times (1 - lambda) and Q-long plus the learned forecast correction times lambda. The correction takes the forecast means and standard deviations as input. The controller reads the current summary, previous preferences and recurrent state. It samples Gaussian preference logits during training and uses the mean logits at evaluation. It learns from a fixed external terminal utility and a penalty for small within-trajectory weight variation. With zero minimum-EFT tardiness, relative error in tardiness uses a positive time scale. Objective changes are compressed with a signed inverse hyperbolic sine before Chebyshev and mean aggregation. This utility trains preferences. Physical metrics determine every reported comparison.

Imitation uses one full minimum-EFT-labelled trajectory before RL. The CPU development variant includes a learned residual readout of projected finish and pair rank, fitted to that same trajectory. It remains a term in the network score during RL. The simulator always uses the highest-scoring pair of the composite model.

## Related work

| Method | Technical overlap | Distinct element tested here |
|---|---|---|
| HEFT | Static task ranks and projected finish time | Static ranks enter the observation. Learned scores control every pair. [Topcuoglu et al., IEEE TPDS 2002](https://doi.org/10.1109/71.993206) |
| Decima | Graph learning for cluster scheduling | Here a current-state forecast supervises the estimated externality of each joint task?VM action. [Mao et al., ACM SIGCOMM 2019](https://dspace.mit.edu/entities/publication/b5ecbc09-0de5-401e-b4e6-55d58e3ac242) |
| Double DQN | Online action selection and separate target evaluation | Vector objectives have a separately supervised probabilistic future correction. [van Hasselt et al., AAAI 2016](https://doi.org/10.1609/aaai.v30i1.10295) |
| Set Transformer | Induced set attention | The attention context conditions paired-rollout regret forecasts over competing physically feasible placements. [Lee et al., ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) |
| Dynamic-weights deep RL | Preferences influence objective-conditioned Q decisions | A recurrent controller produces weights from scheduling history and receives external episode-level utility. [Abels et al., ICML 2019](https://proceedings.mlr.press/v97/abels19a.html) |
| DAQ-TORL | Joint event-driven decisions and four benchmark objectives | The student method scores every feasible action and adds an explicit counterfactual forecast. [Momenzadeh and Khaledian, FGCS](https://orbilu.uni.lu/handle/10993/69661) |

## Training and evaluation pseudocode

```text
for each workflow and seed:
    compute static graph descriptors and minimum-EFT scales
    train on the full action sets of one labelled minimum-EFT trajectory
    for each of twenty episodes:
        read current simulator state and enumerate every feasible pair
        compute short, long, forecast-adjusted scores and adaptive preferences
        sample epsilon exploration from the full feasible set
        at scheduled training probes:
            clone the current simulator for each sampled action
            step each tested pair and advance its deterministic bounded continuation
            compute pairwise differences against the policy anchor
            count every cloned branch and step
        advance the real simulator by the chosen action
        update short, long and mixed heads from vector replay
        update the preference controller with the external terminal outcome
    reset the same instance and choose the neural argmax at every event
    save every score and validate the exported schedule using independent replay
```

For k candidates, attention width d and m inducing points, each attention layer uses O(kmd) attention products and O((k+m)d?) projections and feed-forward operations. Pair feature construction adds O(k) fixed-width operations plus the explicitly inspected child edges and candidate destinations. Graph message passing requires O((V+E)d?) as an upper bound and caches a graph encoding for interaction during an episode. Replay gradient updates recompute graph features. With b sampled actions and h guide decisions, a probe uses at most b(1+h) simulator steps. The simulator's own enumeration and advancing costs apply inside those calls. The list of actual feasible pairs participates in every policy forward pass.

## Experimental protocol

The assignment specifies 30 independent synthetic DAGs and three fixed scientific topologies with five seeds each. Development uses synthetic repeats 1?3 and seed 42 on the scientific inputs. Same-instance training addresses optimization on the input. Additional offline probes are counted separately from real simulator transitions. Minimum-EFT provides reference scales and an imitation trajectory. Its zero benchmark tardiness follows directly from how the due dates were set. The DAQ-TORL reconstruction uses the published cap, urgency rules, Q-network and reward equations. Feature ordering and normalization assumptions are listed beside its implementation. Replay can establish feasibility and metrics but cannot establish equivalence to the publisher's executed implementation.

The planned matched-budget ablations remove the future head, fix the preference and mixing values, replace contextual regret prediction with pairwise absolute prediction, remove induced attention, and remove imitation. Random initialization and uniform behavioral scheduling provide additional controls. A comparison involving the 30 synthetic DAGs uses paired bootstrap, signed-rank testing with Holm across the four metrics, and effect sizes. Fixed scientific topologies receive descriptive seed-wise summaries. Published group means support a descriptive group comparison.

## Development evidence

The initial configuration used 20 training episodes on S1 repeat 1 and one preliminary minimum-EFT behavior-cloning rollout. Its validated makespan was 148,424.12 s, energy 114,629,041.85 J, cost 1,720,746.72 cents and total tardiness 3,181,138.11 s. The team's existing policy scored 141,543.77 s, 110,756,934.66 J, 1,719,624.64 cents and 499,339.46 s on this input. The four regressions motivate development. The archived audit recovered all 500 selected pairs and checked their actions against the complete benchmark candidate sets. The process used 1,816 fork calls and 9,035 hypothetical steps. The pilot demonstrated variation in all four objective weights, with standard deviations between 0.005 and 0.013, below the master prompt's 0.03 gate. It also fell short of that prompt's forecast rank correlation gate. Later development runs and ablation outputs are indexed in the experiment log.

### Six-workflow reproducibility panel

The CPU configuration was evaluated on one input from each reporting group. All six policies received the same 20 real episodes before deterministic evaluation, under the same seed index. The official batch validator accepted the six complete schedules in development mode. An independent evidence auditor reconstructed 5,250 decision states from the candidate simulator, compared feasible pair IDs with the logged set, and verified the executed IDs and timing against the schedule. Two fresh checkpoint reloads on S1 repeat 1 generated the same schedule bytes as the original run.

| Development input | Makespan change | Energy change | Cost change | Tardiness |
|---|---:|---:|---:|---:|
| S1 repeat 1 | +1.72% | +1.15% | -0.015% | 499,339.46 s to 0 s |
| S2 repeat 1 | +0.46% | +0.34% | -0.133% | reduced to 0 s |
| S3 repeat 1 | +0.80% | +0.54% | -0.090% | reduced to 0 s |
| CyberShake seed 42 | +0.09% | +0.06% | -0.024% | reduced to 0 s |
| Inspiral seed 42 | +2.04% | +1.42% | -0.193% | reduced to 0 s |
| Montage seed 42 | +0.72% | +0.49% | -0.070% | reduced to 0 s |

Percent changes in this table use the archived team submission on each matching instance and seed. Positive means a larger physical outcome. Tardiness was already zero for the minimum-EFT reference. On every input, the learned policy returned the minimum-EFT physical outcomes to numerical precision. On S1 repeat 1 the three required retrained ablations and the no-attention control produced identical schedule files. The no-imitation condition increased tardiness to 2,451,564.67 seconds, and the untrained model to 2,589,141.78 seconds. Uniform random feasible choice had lower makespan, energy, and cost than the full CPU model on this S1 input, with 1,094,219.60 seconds of tardiness. These comparisons show how imitation and the due-date calibration can account for the zero-tardiness finding. They also show that improvements in one physical metric should be reported alongside regressions.

### Forecast mechanism diagnostics

The first pilot used a learned absolute head tasked with predicting pairwise rollout differences directly, but the model observed only the chosen pair representation and the attention context. Its rank correlations on held-out training probes were below 0.3. Direct supervision on the complete probe state improved the critical-path correlation to 0.37. The contrastive variant instead computes a latent potential for every pair, chooses the strongest learned pre-correction score, and subtracts that candidate's potential. The best pre-correction candidate uses the next strongest score as its comparison. The guide still uses the full policy. The final score is computed after the contrast, which avoids a circular definition in which the anchor would depend on its own regret correction.

Latent potentials for child data availability, the critical-path projection, and the horizon endpoint start with analytic terms computed from the current state. The prediction adds learned residuals to these terms. The remaining targets start with learned residuals only. For the two compared candidates, the output reports the sum of their predicted variances under an independence approximation. That approximation estimates uncertainty about a difference while ignoring covariance induced by common state and continuation. Calibration against the sampled rollout outcomes is therefore an empirical check. Very high correlation on child availability and critical-path projections can mainly reflect those explicit quantities in the label definition. They should be distinguished from predicting contention and descendant tardiness several assignments ahead.

In the contrastive S1 development trial, 339 held-out probe samples gave Spearman correlations of 0.993 for child timing, 0.995 for critical-path projection, and 0.365 for the horizon-end makespan. Contention scored 0.165 and descendant tardiness 0.100. Four remaining-objective differences scored between 0.311 and 0.442. These are diagnostics for the guide policy and probe distribution, not predictions on an unseen DAG. Holdout targets are sampled at the state level so alternative actions sharing a probe state are held out together. The labels are collected during training and scored before their observation. The logs include per-phase errors and interval coverage.

### Adaptive preferences and freeze decision

In the first trial the four weight standard deviations were approximately 0.005–0.013 across decisions. A recurrent-only clipped policy-gradient controller could become nearly constant after the first few actions. Adding a learned readout of progress, current ready pressure and median slack created a second state-dependent path to the logits. Without a logit bound, one objective still received little variation under a dominant competing objective. The frozen variant uses a smooth transformation to limit centered logit magnitudes while retaining trainable softmax weights. A balance penalty controls collapse of the mean preferences, and the within-trajectory penalty encourages variation. Both are regularizers. External terminal utility continues to drive the policy-gradient return. The policy uses continuous state input throughout the workflow, including the previous objective weights, and does not switch among a library of hand-specified vectors.

The frozen S1 development run had preference standard deviations from 0.183 to 0.209, achieved the forecast rank-correlation threshold on five of nine targets, and completed its 20 training episodes in about 101 seconds. Its schedule matched the CPU imitation result. The fixed budget for this run was 10,000 real training decisions, one 500-decision imitation rollout, 1,860 matched forks, 9,250 hypothetical steps, and 1,065 updates. The no-future variant received the same gradient update count, with extra replay updates replacing direct forecast updates, and reached the same physical outcomes. A measured change to preferences or forecast scores is insufficient evidence of an improvement in the executed scheduling decisions.

## Frozen 45-run evaluation

The batch validator accepted all 45 schedules. Independent auditing reconstructed all 37,500 decisions and confirmed complete feasible action sets and greedy selection. Every run had zero tardiness. The four physical outcomes matched minimum-EFT within 1.4e-12 in absolute recorded units. Forty schedule files were byte-identical to minimum-EFT. The other five files had the same four outcomes. Two checkpoint reloads on the frozen S1 example generated the original schedule bytes.

The table reports group reductions relative to the team's current submission. Positive percentages indicate a lower outcome.

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | -1.576% | -1.218% | -0.088% | +100.000% |
| S2 | -0.274% | -0.233% | -0.005% | +100.000% |
| S3 | -0.328% | -0.239% | +0.019% | +100.000% |
| CyberShake | -0.046% | -0.033% | +0.011% | +100.000% |
| Inspiral | -1.643% | -1.131% | +0.123% | +100.000% |
| Montage | -0.257% | -0.166% | +0.053% | +100.000% |

The full policy lowered 10 of 24 group outcomes relative to the current submission. Makespan and energy rose in all six groups. Cost fell by 0.011 to 0.123 percent in four groups and rose slightly in the other two. Tardiness was the only metric with a significant improvement across the 30 synthetic blocks after correcting four endpoints with Holm. The same pattern held for the comparison with the local DAQ-TORL reconstruction. Its synthetic makespan and energy differences favored the reconstruction at the adjusted level. The paper means support only a descriptive group comparison. Eight cells exceeded five percent against the printed reference, namely six tardiness cells plus Montage makespan and energy.

The relaxed joint makespan, energy and cost bound caps a common reduction at 0.25 to 3.02 percent across the six groups when the reference is the replayed DAQ-TORL reconstruction. The exercise supplies an optimistic ceiling even with fractional workload allocation and relaxed precedence timing. It rules out a simultaneous five-percent reduction in those three objectives against that reconstruction, independently of this scheduler's outcome. It leaves smaller common reductions open.

The forecast gate passed on 43 of 45 runs. The preference variation gate passed for 13 of 45. Training took a median of 506 seconds, with a range of 101 to 1,426 seconds. Fifteen runs exceeded the proposed ten-minute laptop target. The measured outcome equality with minimum-EFT limits the value of the added compute. A valid schedule and a calibrated forecast can coexist with a policy that makes the same decisions as its imitation reference.

[Batch-validated metrics](../local-runs/eacr/official/full/validated_metrics.csv) | [Group comparisons](../local-runs/eacr/official/results/group_comparisons.csv) | [Paired statistics](../local-runs/eacr/official/results/stats_synthetic.csv) | [Joint bounds](../local-runs/eacr/official/results/joint_bounds.csv)

### Matched update-budget ablations

The full model and each trained removal condition used twenty RL episodes on nine synthetic development DAGs and seed 42 on each of the three scientific topologies. Replay optimization was supplemented or capped to give each trained variant the full model's update count on the matching input. The untrained control kept zero updates. Independent replay checked all seventy-two control schedules. Throughout this comparison the full policy had zero tardiness.

| Variant | Outcomes matched the full model | Positive tardiness | Lower makespan than the full model |
|---|---:|---:|---:|
| Fixed preferences | 12 / 12 | 0 / 12 | 0 / 12 |
| No future estimator | 9 / 12 | 2 / 12 | 1 / 12 |
| No central module | 11 / 12 | 1 / 12 | 1 / 12 |
| No induced set attention | 7 / 12 | 5 / 12 | 2 / 12 |
| No imitation | 0 / 12 | 12 / 12 | 3 / 12 |
| Untrained | 0 / 12 | 12 / 12 | 4 / 12 |

This experiment shows that fixed preferences reproduced all four physical outcomes on the development comparison, including the zero tardiness. Removing future reasoning or attention sometimes led to different schedules, but those differences provide no evidence that the full model outperforms its imitation reference. The largest contrast came from removing imitation. A few removal runs reduced makespan while increasing tardiness, illustrating that the learned selection can change the trade-off under the same benchmark. The nine matched synthetic ablation DAGs support diagnosis on this development set. Confirmatory inference across 30 DAGs instead applies to the main comparisons against the archived team submission and DAQ-TORL reconstruction.

[Matched physical outcomes](../local-runs/eacr/official/results/ablation_comparison.csv) | [Gradient and simulator budgets](../local-runs/eacr/official/results/budget.csv)

### Frozen-checkpoint score attribution on Montage

In a diagnostic on Montage at seed 42, checkpoints trained with imitation scales of 0.025 and 0.005 each reproduced all 1,000 logged choices. The direct imitation score accounted for a median 99.18% and 95.54% of the sum of absolute component gaps between the winner and runner-up, respectively, across 997 multi-candidate states. Swapping the two scales with each checkpoint's other parameters fixed changed no greedy decisions. The imitation score alone reproduced both complete schedules byte for byte. Setting its coefficient to zero and recomputing the forecast contrast changed 792 and 665 choices on the original states. Full rollouts with that intervention increased tardiness to 40,182.24 and 29,513.01 seconds. The intervention diagnoses dependence of these frozen policies on the direct imitation score. Generalization and the result of training without that direct score remain open. A follow-up will test retaining a warm start and removing the direct score during subsequent training and evaluation, motivated by the staged training protocol in GOODRL. [Experiment and replay evidence](../../docs/experiments/10-eacr-score-attribution.md) · [GOODRL](https://proceedings.iclr.cc/paper_files/paper/2025/hash/370fa2e691f57eb319bc263a07dad4a5-Abstract-Conference.html)

## Physical limits

The largest of the workload/capacity lower bound and the transfer-free critical path on the fastest VM is a lower bound on makespan. An energy lower bound follows from total idle power times the makespan bound plus minimum extra joules per MI times workload. Minimum VM price per MI gives a cost lower bound. On the released workloads, the group-average makespan lower bounds for S1, S2, S3 and Inspiral exceed 95 percent of the corresponding published makespan means. The independent single-metric bounds do not certify simultaneous improvements. The project's existing joint capacity, energy and cost bounds report an upper bound below five percent in every group against the printed reference. The strict comparison against a validated DAQ-TORL execution must be assessed against that execution's values.

## Limitations

Bounded rollout labels depend on the future actions taken by the guide. Short horizons may miss consequences far downstream. Diagnostic rank correlation can be dominated by ties and small values. A learned model can also predict a downstream quantity accurately while its correction worsens action ranking. Any benefit must therefore appear in physical replay and in a retrained ablation. The original implementation and per-instance DAQ-TORL outcomes were absent from the provided release. The warm start spends additional simulator steps and updates. The CPU development trial uses less frequent probe sampling and replay optimization than the master prompt's starting settings, with all counts reported. Any all-group claim requires the complete validated cohort and evidence from the statistical tests.
