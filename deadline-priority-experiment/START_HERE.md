# Occupancy-aware child forecasts for workflow scheduling

> **Archived study (2026-11-30).** This guide describes the earlier occupancy-aware child-forecast study. Its 45 schedules now live in `pressure-results/submission-2026-11-30/`. The final course submission is in [`submission/`](submission/README.md).

This package implements and evaluates an event-driven reinforcement-learning scheduler for Distributed Systems Research Challenge 02. The released simulator, workflow inputs, deadline vectors, and replay validator are used without changes. Read the manuscript for the experiment and the defense guide for a 12-minute presentation and live replay.

## What was built

When several tasks and VMs are available, the simulator returns their complete Cartesian product. The scheduler encodes each pair, predicts what taking it could mean for direct children, and assigns it a learned score. During evaluation the actor executes the highest-scoring pair. The benchmark computes the execution and validates the resulting schedule.

For every potential placement, the forecast estimates the earliest possible completion of each direct child over all destination VMs. It combines the selected parent's projected finish and transfer, other parents' known placements or optimistic timing, and the reservation horizon of each destination VM. The actor sees the latest predicted child completion, average predicted child tardiness, and largest increment attributable to occupied VMs. The experiment tests this occupancy-aware prediction against an otherwise matched forecast that assumes immediate destination availability.

A four-way learned mixer changes the contribution of the makespan, energy, cost, and tardiness heads as the workflow progresses. Its inputs include deadline pressure, available machines, and accumulated outcomes. Training uses a common reward from increments in all four physical objectives. The weights are state-dependent at inference, with the trained parameters held fixed.

## What to open

| Path | Contents |
|---|---|
| `manuscript.pdf` | Research report with equations, protocol, comparisons, and limitations |
| `research-defense.pptx` | Ten presentation slides with speaker notes |
| `DEFENSE.md`, `demo.py` | Presentation script and an executable demonstration |
| `scheduler.py`, `run.py` | Forecast, actor, training, deterministic inference, export, replay |
| `diagnose.py`, `analyze.py` | Counterfactual diagnostics, action audit, matched tests, and figures |
| `pressure-results/submission-2026-11-30/schedules/`, `pressure-results/submission-2026-11-30/validated_metrics.csv` | 45 primary schedules and independent batch replay results |
| `pressure-results/submission-2026-11-30/ablations/`, `pressure-results/submission-2026-11-30/runs/`, `pressure-results/submission-2026-11-30/models/` | Control schedules, per-run reports with learning curves, and model checkpoints |
| `pressure-results/submission-2026-11-30/traces/` | One compressed JSON Lines trace per primary run, with every candidate's score and forecasts |
| `pressure-results/submission-2026-11-30/group_metrics.csv`, `pressure-results/submission-2026-11-30/ablation_paired_stats.csv` | Raw-unit group means and SDs, published comparisons, and matched comparisons with the implemented controls |
| `pressure-results/submission-2026-11-30/action_coverage.csv`, `pressure-results/submission-2026-11-30/counterfactual_diagnostics.csv` | Coverage, weight variation, and forked child-forecast evidence |
| `pressure-results/submission-2026-11-30/hardware.json`, `pressure-results/submission-2026-11-30/runtime_summary.csv`, `pressure-results/submission-2026-11-30/figures/` | Runtime evidence and results charts |

## Reproduction

Use Python 3.10 or later. The exact local package versions are recorded in `requirements.txt` and `pressure-results/submission-2026-11-30/hardware.json`. From this directory, run:

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B smoke_test.py
python -B run.py run --workers 4 --episodes 20
python -B -m benchmark.batch_validate --schedules pressure-results/submission-2026-11-30/schedules --output pressure-results/submission-2026-11-30/validated_metrics.csv
python -B diagnose.py
python -B analyze.py
python -B build_manuscript.py
python -B demo.py
```

The full evaluation is CPU-intensive. It can resume from completed per-run records. To rerun everything from scratch, pass a new results directory to each command that accepts `--output` and point batch validation at the corresponding schedules. The two reproducible development DAGs are generated with `python -B run.py run --pilot --episodes 3 --output pilot`. They are independent of the 33 official workflows. Pilot and benchmark outputs should go into different directories.

### Deterministic inference from a saved checkpoint

```powershell
python -B run.py infer --model pressure-results/submission-2026-11-30/models/full/s1_big_tasks500_vms5_ccr1p0_rep1__seed42.npz --instance data/s1_big_tasks500_vms5_ccr1p0_rep1.json --deadlines deadlines/s1_big_tasks500_vms5_ccr1p0_rep1.csv --schedule reproduced.csv
```

Each trace line contains event time in seconds, the ready-task and free-VM IDs, the feasible and scored counts, the mask count, four weights in M/E/C/L order, the selected pair/index, and an ordered `pairs` array. Each array item is `[task_id, vm_id, logit, latest_child_completion_delay_s, mean_child_tardiness_s, maximum_occupancy_penalty_s]`. Leaf actions have three zero forecasts because they have no direct children. The selected index is zero-based.

### Adding a verified DAQ-TORL comparison

The assignment ZIP includes published group means and SDs. A matched comparison requires the instructor's verified as-executed DAQ-TORL implementation or its run-level schedules. If the instructor supplies 45 verified schedule CSVs in the official naming format, replay them and add the comparison:

```powershell
python -B -m benchmark.batch_validate --schedules reference-schedules --output verified-daq.csv
python -B analyze.py --reference-metrics verified-daq.csv
```

The paper's rounded aggregate numbers are included as a descriptive reference. The matched ablation tests use this project's independently replayed schedules. The verified DAQ-TORL comparison requires the external baseline above.
