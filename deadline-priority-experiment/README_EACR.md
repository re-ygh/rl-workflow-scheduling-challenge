# Reproduce the counterfactual scheduler

Run these commands from the experiment directory. Outputs below use the repository's ignored local-run directory. The supplied benchmark, due dates, workflows and starter tests are verified by the release hash manifest.

```powershell
python -m pip install -r requirements-eacr.txt
python -B -m analysis.integrity
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s research_tests -v
python -B smoke_test.py
python -B -m analysis.feasibility
```

## Development cohort

Synthetic development inputs are repeats 1?3 of each scenario. Scientific inputs use seed 42. The prompt's larger starting setup is in config/eacr-start.json. The reduced CPU development settings are in config/eacr-cpu.json, with one replay update every 32 decisions, 16 replay transitions per update, and three probe actions every 24 decisions with up to four guide steps. The CPU profile preserves the exact 20-episode RL training budget and logs the warm-start readout's extra updates.

```powershell
./scripts/run_eacr.ps1 -Subset dev -Config config/eacr-cpu.json -Output local-runs/eacr/cpu-dev
python -B -m analysis.plots local-runs/eacr/cpu-dev
```

Additional development configurations supervise the forecast on probe states directly and evaluate an analytic contrast against the strongest pre-correction candidate. Compare the weight standard deviations and forecast rank correlation in the generated diagnostics before freezing a confirmatory configuration. Do not copy development files produced by different configurations into the same result directory. Use a fresh directory for a changed configuration.

## Replay a frozen checkpoint

Replace <stem> and <seed> with a completed run's instance and seed. The config must match the one in its checkpoint.

```powershell
python -B -m rlsched.infer --instance data/<stem>.json --deadlines deadlines/<stem>.csv --seed <seed> --config config/eacr-cpu.json --checkpoint local-runs/eacr/cpu-dev/full/models/<stem>__seed<seed>.pt --out local-runs/eacr/demo/full/schedules/<stem>__seed<seed>.csv
python -B -m analysis.audit local-runs/eacr/demo/full
Get-FileHash local-runs/eacr/cpu-dev/full/schedules/<stem>__seed<seed>.csv,local-runs/eacr/demo/full/schedules/<stem>__seed<seed>.csv
```

After a development configuration passes, record its SHA-256, Git revision, and date before running the full cohort. The all-cohort wrapper runs the four implementations, requires 45 full schedules, validates externally, checks the logged candidates and scores, and produces paired and descriptive tables.

```powershell
./scripts/run_eacr.ps1 -Subset all -Config config/eacr-frozen.json -Output local-runs/eacr/official
./scripts/run_eacr_ablations.ps1 -Config config/eacr-frozen.json -Output local-runs/eacr/official
python -B -m analysis.plots local-runs/eacr/official
```

The ablation wrapper reads each completed full model's update count. Variants train on twenty real episodes and supplement or cap replay updates to match that count. The untrained control retains zero policy updates. Runtime and simulator steps remain separate comparisons.
