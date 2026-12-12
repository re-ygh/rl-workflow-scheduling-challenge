# Experiment 48 | Reproduction guide

Open demo.html locally and choose Decision trace. The page has no external dependencies. The English manuscript separates the fixed training protocol from an exploratory deployment rule. The 45 schedules in submission/schedules are from the exploratory rule. The primary models can be replayed independently under primary/full/models. The separate evidence archive retains all five initial arms for audit.

## Minimal replay

From the extracted package root, open PowerShell and run the following. The validator needs only Python. Use Python 3.10.2 for the same floating-point implementation.

~~~powershell
Set-Location deadline-priority-experiment
python -B -m benchmark.batch_validate --schedules ../submission/schedules --output ../verified.csv
~~~

## Deterministic inference

Install numpy==2.0.2 and scipy==1.15.3 in an isolated environment. The runner captures interpreter, processor and file hashes in protocol.json. Use new output directories when changing a configuration. Avoid reusing a training destination for a checkpoint reload.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
python -B -m unittest opportunity48.test_policy -v
python -B -m opportunity48.run --arm full --out ../primary-reload --reload ../primary --workers 2
python -B -m opportunity48.select48 ../primary ../selected-input
python -B -m opportunity48.run --arm full --out ../selected-reload --reload ../selected-input --workers 2
python -B -m benchmark.batch_validate --schedules ../selected-reload/full/schedules --output ../selected-reload/full/validated_metrics.csv
python -B -m opportunity48.audit ../selected-reload --arm full --selection-source ../primary --workers 2
python -B -m opportunity48.analyze48 ../selected-reload --full-only
~~~

Append --only CyberShake_1000__seed42 to a run in a separate directory for a short demonstration. The full validator expects exactly 45 files. The deployed checkpoint and the initial checkpoint have the same model format. The exploratory reload records have zero training episodes because they reuse the 20 episodes itemized in primary/full/training. They do not represent a zero-shot result. The total budget includes the original training and its minimum-EFT reference. Each complete model has 13 log coefficients followed by 16 row-major preference logits. A deterministic first argmax always selects the pair.

## Training and controls

~~~powershell
python -B -m opportunity48.run --dev --out ../smoke --workers 5
python -B -m opportunity48.run --out ../rerun --workers 6
foreach ($arm in 'full','no_central','no_future','fixed_weights','untrained') {
    python -B -m benchmark.batch_validate --schedules "../rerun/$arm/schedules" --output "../rerun/$arm/validated_metrics.csv"
}
python -B -m opportunity48.audit ../rerun --workers 2
python -B -m opportunity48.analyze48 ../rerun
python -B -m opportunity48.bounds
python -B -m opportunity48.fresh ../fresh-check
~~~

The same training command resumes completed records after checking file hashes. For the exploratory selection on a fresh run, substitute ../rerun for ../primary above. This study starts from the included experiment 47 prior, learned on eight generator cases. The original develop.py and ledger are included for provenance. To refit it in a separate copy use python -B ../docs/experiments/47-single-run-scorecard/develop.py --workers 4 from this directory. It overwrites the local prior. The inherited development script also imports the experiment 42 feature code. A second prior fit is unnecessary for replay.

## Evidence map

* submission contains only the 45 exploratory schedules, per-run checkpoint metadata, compressed decision traces, metrics and audit. selection.csv links each run to the primary episode ledger.
* primary/full includes the initial checkpoint, records, 20-episode training history and fixed-protocol replay metrics. Reconstruct the original schedules using primary-reload or open the companion evidence archive.
* docs/experiments/48-opportunity/analysis holds fixed-protocol groups, raw matched differences, paired statistics, seed tables and compute. The parallel exploratory directory reports the changed checkpoint rule. Its arm name stays full because the actor architecture is unchanged. archive46 and archive47 are internal team controls.
* Each gzip trace is JSON Lines. The pair at flat index k has task ready[k // len(free)] and machine free[k % len(free)]. scores, spill and release follow this same order. No feasible pair is removed. weights are ordered M,E,C,L. without_forecast gives an alternate index for diagnosis only. Probes contain the candidate index, predicted lower bound and measured one-step delay. The score timer covers feature calculation through argmax after observation, excluding independent replay, probes and logging.
* The published paper contains aggregates. For matched external analysis, first validate provenance and replay the instructor-provided schedules, then pass --verified-replay with the validated CSV to analyze48. Never expand a group mean into fake paired observations.
* The manuscript and offline demo use the supplied analysis snapshots. To rebuild the demo point python -B -m opportunity48.demo at a folder containing official/full/traces. To render the manuscript use python opportunity48/paper.py with ReportLab 4.4.9 and the Windows Georgia, Calibri and Consolas fonts. Text and coordinates are in layout.json. Recompute the numerical tables separately when changing the experiment.

The four-panel comparison is in docs/experiments/48-opportunity/comparison.png. Rebuild with python -B -m opportunity48.charts. Dependencies for rendering and analysis are pinned in opportunity48/requirements.txt. The code evolved from re-ygh/rl-workflow-scheduling-challenge commit 3d7096e. Experiment 48 adapts the concepts of experiment 46 in a compact return-based model, so it does not depend on PyTorch. The team should review the code, authorship and course disclosure requirements before submission. AI assistance was used for implementation, evaluation and drafting.
