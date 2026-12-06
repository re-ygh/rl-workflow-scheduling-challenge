# Reproduce the workflow scheduling studies

The primary submission is the deadline-exposure model in deadline-priority-experiment/pressure-results. The earlier displacement-only study is preserved under queue-results. The original interval-reward branch at ce69451 supplies the engineering comparator, and the course PDF defines the grading comparator. The accompanying manuscript and defense are English PDFs.

## Verify a submitted schedule

Start in deadline-priority-experiment on Python 3.10–3.12. Training used Python 3.10.2 with NumPy 2.0.2. The release hardware record includes the worker count for each study. The first three commands install dependencies and verify existing outputs.

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B queue_demo.py --study pressure
python -B -m benchmark.batch_validate --schedules pressure-results/schedules --output pressure-results/validated_metrics.csv
```

For another workflow and seed, pass its schedule stem with --stem. The demo reconstructs every decision using saved coefficients and verifies the rows against the published schedule.

## Reproduce training and analysis

The following commands run from deadline-priority-experiment. The run command resumes matching completed records. For a clean reproduction, start in a separate checkout and move the shipped result and pilot directories to a backup location first. Use a fresh directory for each changed configuration. Default training reward in the underlying runner is assignment, so specify interval.

```powershell
python -B queue_pilot.py
python -B queue_policy.py run --episodes 20 --workers 10 --tardiness-reward interval --output queue-results
python -B queue_bounds.py
python -B queue_evaluate.py
python -B queue_trace.py
python -B queue_charts.py queue-results
python -B pressure_pilot.py
python -B queue_pressure.py run --episodes 20 --workers 6 --tardiness-reward interval --variants full flat_gap fixed_weights untrained --output pressure-results
python -B chance_control.py
python -B pressure_evaluate.py
python -B pressure_audit.py
python -B pressure_replication.py
python -B queue_charts.py pressure-results
python -m pip install -r requirements-report.txt
python -B queue_manuscript.py
python -B queue_manuscript.py --pressure
python -B queue_checklist.py
python -B package_research.py ../research-submission.zip
```

The two shared ablations have identical encoders, initial parameters, loss and updates in both studies. The evaluation script copies the first study's matched 20-episode run records and replays all of their schedules in the primary submission. Use --variants no_forecast no_displacement with a fresh training output to regenerate them separately.

## Inspect the evidence

| Artifact inside pressure-results | Interpretation |
|---|---|
| schedules and validated_metrics.csv | Exactly 45 primary schedules and independent four-metric replay |
| models, runs and runtime.csv | Checkpoints, learning curves, compute budget, latency, seed and physical outcomes |
| traces | One gzip JSON Lines file per run. Each row lists ready tasks, free VMs, scores, three child forecasts, four preference weights and the actual selected action |
| queue_forecasts | Same event and candidate order as traces. Extra rival overrun is in seconds. The exposure-weighted log finish gap is dimensionless |
| action_coverage.csv and displacement_audit.csv | Trace-to-simulator coverage, max-score selection, preference ranges and score changes on removing queue features |
| child_probes.csv and rival_probes.csv | Counterfactual forecasts, observed outcomes, censoring and offline simulation budget |
| ablations and per-arm replay CSVs | Retrained or untrained control schedules and physical outcomes |
| groups.csv and outcomes.png | Group means, sample SDs, descriptive published and engineering comparisons |
| paired.csv and paired_vs_first_study.csv | Paired synthetic estimates, confidence intervals, rank-biserial effects, wins, ties, losses and Holm-adjusted tests |
| bounds.csv | Computation-capacity and joint resource relaxation against both printed and engineering reference means |
| delivery | English research manuscript and scientific defense slides |

The new-DAG follow-up is in pressure-replication. The experiment documents record development sets and the order of decisions. The live demonstration and timed speaker notes are in DEFENSE_QUEUE.md. External DAQ reference provenance is documented in COURSE_REFERENCE.md.

