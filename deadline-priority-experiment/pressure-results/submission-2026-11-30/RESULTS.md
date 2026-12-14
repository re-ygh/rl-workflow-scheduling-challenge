# Experiment results

Independent batch replay accepted **45 primary schedules**. The audit covered **37,500 decisions** and **3,380,315 feasible pairs**. The largest decision had 1,603 candidates. The audit confirmed the highest learned score was used at every evaluation decision.

## Published DAQ-TORL comparison

Each cell is the percentage improvement of the full actor against the published group mean. Positive values favor the full actor. The aggregate values are transcribed from DAQ-TORL Tables 9 and 10. Verified matched per-run results are required to make a paired DAQ-TORL claim.

| Group | Makespan | Energy | Cost | Tardiness |
|---|---:|---:|---:|---:|
| S1 | +0.33% | +0.25% | +0.08% | -1625.48% |
| S2 | +1.43% | +0.98% | -0.33% | -6035.67% |
| S3 | -0.10% | -0.08% | -0.07% | -9714.34% |
| CyberShake | +3.35% | +2.33% | -0.39% | +47.88% |
| Inspiral | +0.69% | +0.48% | -0.03% | -6465.03% |
| Montage | +3.45% | +2.59% | -0.36% | -357.63% |

**12 of 24** descriptive cells favored the full actor. **1 of 24** exceeded 5%. The top-tier target requires all 24 cells to exceed 5% against the verified reference, plus paired evidence.

## Retrained controls

Synthetic win counts count workflows where the full policy achieved a lower replay metric. The four numbers are in makespan, energy, cost, and tardiness order.

| Control | Full-policy wins out of 30 | Holm-adjusted p values |
|---|---|---|
| no forecast | 19 / 18 / 15 / 14 | 1 / 1 / 1 / 1 |
| fixed weights | 16 / 16 / 14 / 12 | 1 / 1 / 1 / 0.242 |
| simple forecast | 16 / 15 / 15 / 17 | 1 / 1 / 1 / 1 |
| untrained | 11 / 11 / 10 / 17 | 0.0618 / 0.0618 / 0.121 / 0.289 |

Use `ablation_paired_stats.csv` for effect direction, effect size, eligible percentage count, and 95% paired bootstrap intervals. The untrained variant is the deterministic initialized-policy control. The Pegasus runs are descriptive repeats of three fixed topologies.

## Forecast and compute evidence

- 42,493 scored candidates had a positive occupancy penalty. Zeroing the forecast features at logged states changed 6,425 choices with saved weights and all other inputs held fixed.
- The offline diagnostic ran 72 branches over 1,755 hypothetical simulator steps. 29 branches had observable targets within the cap. On those branches occupancy-aware MAE was 1,051.44 s, compared with 1,058.25 s for the simpler forecast. The pooled seconds scale gives larger cases more weight in the error magnitude. See the disaggregated CSV.
- The full actor trained for 750,000 simulator decisions. Median inference took 2.355 s per schedule. Online scheduling used zero fork steps.
