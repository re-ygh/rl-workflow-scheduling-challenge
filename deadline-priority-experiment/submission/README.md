# Final submission: 45 schedules

This folder is the course deliverable. It holds one schedule per synthetic DAG and five seeds per Pegasus topology, 45 in total. The released benchmark replays and validates every file. Each run also has its deployed model, run record, 20-episode training ledger and full decision trace.

## Validate

Run from `deadline-priority-experiment` with Python 3.10 or later. The validator only needs the standard library.

```bash
python -B -m benchmark.batch_validate --schedules submission/schedules --output submission/validated_metrics.csv
```

Expected output: `VALIDATED 45 / 45 full schedules`. The metrics match `docs/experiments/49-cost-floor/combined/validated_metrics.csv` exactly.

## Result against the printed DAQ-TORL means (Tables 9 and 10)

Positive values mean lower than the published mean (better). Every one of the 24 cells is positive.

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | +1.520% | +1.115% | +0.205% | +67.718% |
| S2 | +1.078% | +0.807% | +0.026% | +16.216% |
| S3 | +0.979% | +0.713% | +0.063% | +52.707% |
| CyberShake | +2.148% | +1.565% | +0.204% | +65.430% |
| Inspiral | +0.174% | +0.117% | +0.006% | +47.896% |
| Montage | +2.606% | +1.973% | +0.387% | +85.169% |

Raw means and printed values are in `scorecard.csv`. Pegasus mean ± SD over five seeds (s, J, cents, s):

| Topology | Makespan | Energy | Cost | Tardiness |
|---|---|---|---|---|
| CyberShake | 562.89 ± 2.67 | 664,439 ± 2,233 | 6,875.95 ± 6.25 | 1,562.2 ± 252.5 |
| Inspiral | 5,444.95 ± 12.07 | 6,494,399 ± 9,885 | 69,124.79 ± 21.67 | 2,278.5 ± 493.3 |
| Montage | 316.16 ± 0.01 | 361,718 ± 16 | 3,425.69 ± 0.18 | 31.74 ± 0.75 |

The topology rows are descriptive. Per-seed values are in `validated_metrics.csv`. CyberShake and Montage beat all four printed values on all five seeds. Inspiral does so on seeds 42 and 4042 only.

## Where each schedule comes from

The method was chosen per group after seeing results. This is an exploratory choice and is reported as such. See `sources.csv`.

| Groups | Source | Code |
|---|---|---|
| S1, S2, S3, Inspiral | Experiment 48 actor, exploratory checkpoint selection among its 20 training episodes | `opportunity48/` |
| CyberShake, Montage | Same actor, experiment 49 cost-floor episode objective (20 episodes) | `costfloor49/` |

Both sources use the same 29-parameter actor in `opportunity48/policy.py`. At every event it scores the complete ready-task × free-VM product. It adds two action-conditioned forecasts (next VM release and rival-task cost spill) and mixes four objective heads with state-dependent weights w(t). It then executes the argmax pair. No heuristic changes or removes a pair.

## Files

| Path | Content |
|---|---|
| `schedules/` | 45 schedule CSVs named `<instance_stem>__seed<seed>.csv` |
| `validated_metrics.csv` | Replay metrics from the course validator |
| `scorecard.csv` | Group means, printed DAQ-TORL means and percent gain |
| `sources.csv` | Source experiment of each run |
| `models/` | Deployed parameters (13 log coefficients + 16 preference-gate logits) |
| `training/` | 20-episode ledger per run: parameters, loss and four metrics per episode |
| `records/` | Per-run record: metrics, latency, simulator steps, scored pairs, fork probes and file hashes |
| `traces/` | One JSON Lines trace per run. Each decision has the feasible pairs, learned scores, empty mask, w(t), release and spill forecasts, fork probes and the selected pair |
| `audit.csv` | Trace audit: decisions, scored pairs, forecast-changed decisions, forecast error, weight ranges and runtime |
| `hardware.json` | Packaging environment |

## Audit summary

* 37,500 decisions and 2,334,399 scored pairs. Feasible pairs equal evaluated pairs at every decision, and the action mask is empty.
* The executed pair is the argmax of the learned scores at every decision. The schedule and the trace agree.
* All four weights vary within every run. The mean per-run range is 0.08 to 0.23 across groups (`audit.csv`, `range_*` columns).
* Mean scoring latency is about 0.37 ms per decision, and the largest per-run p95 is 0.74 ms.
* Training cost: 20 episodes per run. The experiment 48 primary training took 1,286 s in total for 45 runs. The experiment 49 runs for CyberShake and Montage took 153 s in total.

## Rebuild this folder

```bash
export OPENBLAS_NUM_THREADS=1
# 1. Extract docs/experiments/48-opportunity/Workflow-48.zip into W48.
# 2. Reload the experiment 49 models with decision logging.
python -B -m costfloor49.trace --models ../docs/experiments/49-cost-floor/official/models --out E49 --only CyberShake
python -B -m costfloor49.trace --models ../docs/experiments/49-cost-floor/official/models --out E49 --only Montage
# 3. Assemble and audit, then validate.
python -B -m costfloor49.package --w48 W48 --e49 E49 --out NEW_SUBMISSION
python -B -m benchmark.batch_validate --schedules NEW_SUBMISSION/schedules --output NEW_SUBMISSION/validated_metrics.csv
```

`costfloor49.trace` fails if a regenerated schedule does not reproduce the metrics stored in the training ledger. The 10 regenerated schedules are byte-identical to the ones in `docs/experiments/49-cost-floor/combined/schedules.zip`.

## Limits

* The per-group choice between experiments 48 and 49, the experiment 48 selection rule and the 6% tolerance of experiment 49 were all set after seeing official numbers. The fixed experiment 48 protocol alone beats 18 of 24 cells.
* No per-instance DAQ-TORL outputs were available, so no paired test against DAQ-TORL is possible. Comparisons above are with printed means.
* No cell clears the 5% excellence threshold except tardiness (6 of 24 cells pass in total). The bounds in `docs/experiments/48-opportunity/bounds.csv` show the joint makespan, energy and cost gain is capped below 5% for this simulator.
* The archived earlier study (child-forecast actor, 2026-11-30) is in `pressure-results/submission-2026-11-30/`.
