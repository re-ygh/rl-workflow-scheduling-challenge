# Source of the benchmark and the DAQ comparison

The original student archive RL_Research_Challenge_02_STUDENT_EN.zip has SHA-256 4f517bd75791137ecf26876ad552bcb68f86c47711cf0f5e5adf294bc98c19b1. Its 78 files comprise 33 workflow JSONs, 33 calibrated deadlines, four simulator and replay modules, one environment test, the DAQ-TORL paper and six root release files. It supplies group-level paper numbers and a policy-free evaluator. There is no DAQ-TORL training implementation, checkpoint or reference schedule set in the archive. The older submission archives in the workspace contain the team's own schedules and ablations.

Paper Tables 9 and 10 are the descriptive reference used here. A statistical comparison against those group means would lack the 30 paired synthetic observations. A verified reference implementation or its 45 schedules from the instructor or authors is needed for the grading comparison. To reproduce that comparison when the schedules become available, run from deadline-priority-experiment:

```powershell
python -B queue_reference.py --schedules <verified-schedule-directory> --results pressure-results --provenance "<source, version and evaluation conditions>"
```

The tool replays every reference schedule, computes group means and the paired synthetic tests, and records the supplied provenance. Replay establishes validity in the course simulator. Reference authorship needs independent verification.


The university repository lists the author postprint. [Publication record](https://orbilu.uni.lu/handle/10993/69661)
