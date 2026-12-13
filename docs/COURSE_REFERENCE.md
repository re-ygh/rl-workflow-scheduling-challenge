# Source of the benchmark and the DAQ comparison

The original student archive RL_Research_Challenge_02_STUDENT_EN.zip has SHA-256 4f517bd75791137ecf26876ad552bcb68f86c47711cf0f5e5adf294bc98c19b1. Its 78 files comprise 33 workflow JSONs, 33 calibrated deadlines, four simulator and replay modules, one environment test, the DAQ-TORL paper and six root release files. It supplies group-level paper numbers and a policy-free evaluator. There is no DAQ-TORL training implementation, checkpoint or reference schedule set in the archive. The older submission archives in the workspace contain the team's own schedules and ablations.

An independent Montage audit recreated all 1,000 supplied deadlines to within 5.12e-13 seconds using Eq. (10) and the simulator's candidate order to resolve minimum-EFT ties. That calibration schedule is byte-identical to the seed-42 EACR output. The paper's published 214-second mean is suitable for a descriptive comparison on this deadline regime. Comparisons of learning mechanisms should account for the use of minimum-EFT imitation in EACR and the baseline's zero tardiness by construction. See the [Montage deadline audit](MONTAGE_DEADLINE_COMPARISON.md).

## First-stage grading clarification

On 4 December 2026, the instructor's clarification relayed by the student permits taking the printed five-run mean as the target for one run. A strong single run is the first grading milestone. Stability over five distinct seeds is the subsequent full-credit milestone. The scorecard reports both any reduction and a reduction greater than 5 percent, without inferring a revised subject-by-subject weight or significance threshold.

The retrospective scorecard chooses the same seed, 42, for all three scientific workflows and all three archived methods. It retains the ten official independent DAGs in each synthetic group, whose printed means summarize different inputs. Recreate the scorecard with `python -B stage_one_scorecard.py` from `deadline-priority-experiment`. Its input schedules were already replayed. This grading comparison is descriptive and does not supply paired DAQ-TORL evidence.

At seed 42 the exposure actor reduced Montage makespan by 9.35 percent, energy by 6.99 percent and tardiness by 75.66 percent. Its cost increased by 1.45 percent. The reservation actor also cleared the five-percent threshold on those three metrics and reached zero tardiness on CyberShake. The interval actor reduced Inspiral tardiness by 79.45 percent. These values belong to distinct model configurations.

The existing capacity/cost bound also applies to a single seed on a fixed scientific workflow with the same VM profiles. For Montage, the upper bound on simultaneous makespan, energy and cost improvement against the printed target is approximately 4.00 percent. The grading clarification removes the need to obtain individual DAQ-TORL schedules for the first-stage comparison. It does not change the physical bound.

[Scorecard](../deadline-priority-experiment/multi-rival-results/course_stage_one.csv) · [Joint bounds](../deadline-priority-experiment/pressure-results/bounds.csv)

## Matched replay for research

The current combined experiment 48/49 package is independently replayable and is lower than the printed reference on all 24 group–metric cells. Its group-level selection was made after observing the results. The [current status](PROJECT_STATUS.md) reports the five-seed breakdown, the strict >5% threshold and the remaining evidence requirements.

Paper Tables 9 and 10 are the descriptive reference used here. A statistical comparison against those group means would lack the 30 paired synthetic observations. A verified reference implementation or its 45 schedules would be needed for a matched replay comparison against DAQ-TORL. To reproduce that comparison when the schedules become available, run from deadline-priority-experiment:

```powershell
python -B queue_reference.py --schedules <verified-schedule-directory> --results pressure-results --provenance "<source, version and evaluation conditions>"
```

The tool replays every reference schedule, computes group means and the paired synthetic tests, and records the supplied provenance. Replay establishes validity in the course simulator. Reference authorship needs independent verification.


The university repository lists the author postprint. [Publication record](https://orbilu.uni.lu/handle/10993/69661)
