# Reproduce experiment 46

Use Python 3.10 or later. Run from the checkout root and keep the released evaluator and inputs byte-for-byte.

```powershell
cd deadline-priority-experiment
python -m pip install -r ../docs/experiments/46-honest-rl/requirements.txt
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s honest_tests -v
python -B smoke_test.py
python -B -m analysis.integrity
```

The preregistration is in the experiment directory. The 45-run plan is provided by the official evaluator. To reproduce the complete frozen run from scratch, supply an empty output directory. With a populated output directory, the runner only reuses runs with recorded matching configuration and schedule bytes.

```powershell
python -B -m honest_rl official --workers 6 --out ../docs/experiments/46-honest-rl/official
python -B -m benchmark.batch_validate --schedules ../docs/experiments/46-honest-rl/official/full/schedules --output ../docs/experiments/46-honest-rl/validated_metrics.csv
python -B -m honest_rl.report --workers 6
```

Reload one trained checkpoint deterministically. This writes an independent replay, full-set trace and diagnostic probes to a new directory.

```powershell
python -B -m honest_rl infer --instance data/CyberShake_1000.json --deadlines deadlines/CyberShake_1000.csv --checkpoint ../docs/experiments/46-honest-rl/official/full/models/CyberShake_1000__seed42.pt --seed 42 --out local-runs/honest-reload
```

Score and weight records are in official/full/traces. Each score array contains the task ID, VM ID, learned score, child-release forecast, bounded-tail forecast and child-tardiness forecast, in that order. Seconds in the bounded-tail forecast are measured from the current decision. This forecast predicts a branch endpoint, with already assigned tasks included. Branch labels and absolute errors are in official/full/probes. A censored child outcome has no error entry. The training-time holdout records are labelled by whether each target was fit. Official diagnostic probes occur on forked current states after action selection and do not enter the policy score.

The inherited Experiment 42 search scripts use same-instance minimum-EFT scaling on this branch. Their previously committed artifacts still document the methods then run. Experiment 43 checkpoints use a version tag to distinguish the revised normalization. Experiment 46 starts every official seed and trained ablation from fresh network parameters.
