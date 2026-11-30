# Deadline priority experiment

This experiment compares the archived trained actor with an actor given one additional deadline feature. It uses the same workflow instances, seeds, evaluator, and 20 training episodes. The new actor also runs without training to help distinguish learning from the effect of its initialization. Results on the official workloads are exploratory because their original traces motivated the change.

For each task, work backward through the DAG and choose the earlier of its own due date and each child's effective due date minus that child's fastest execution time. Rank these effective due dates within the workflow. The actor receives that rank as a bonus, discounted on a VM that adds predicted overrun relative to the fastest currently feasible VM for that task. The added coefficient starts at 2 in the tardiness head and is learned with the existing coefficients. The estimated due dates are policy inputs only. The replay evaluator reads the instructor's original due dates.

The feature assumes no future transfer or contention when propagating deadlines. The original actor's forecasts and adaptive weights still contribute to each score. The experiment changes the input and its initial coefficient together, so the comparison does not isolate the effect of the initialization.

From this directory, with Python 3.10+ and NumPy installed, run:

```powershell
New-Item -ItemType Directory -Path local-runs -Force
python -B diagnose_waiting.py --output local-runs/baseline-waiting.csv
python -B run.py run --pilot --episodes 20 --workers 4 --variants full untrained --output local-runs/pilot-baseline
python -B deadline_priority.py run --pilot --episodes 20 --workers 4 --output local-runs/pilot-deadline
python -B deadline_priority.py run --episodes 20 --workers 8 --output local-runs/deadline-results
python -B compare_deadline.py --results local-runs/deadline-results
```

The runner saves a JSON record, model checkpoint, and schedule per run. It independently replays each schedule before saving the record, and saves compressed action traces for the trained policy. The comparison script matches results by instance and seed and writes `comparison.csv` inside the selected results directory. The comparison and diagnostic scripts create new files and report an error if their output already exists.
