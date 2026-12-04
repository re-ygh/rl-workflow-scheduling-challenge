"""Score archived, replay-validated runs against the printed DAQ-TORL targets."""
from pathlib import Path
from statistics import mean

from analyze import GROUPS, METRICS, PAPER, rows, write

ROOT = Path(__file__).resolve().parent
SEED = 42


def main():
    baselines = {
        "interval": [r for r in rows(ROOT / "reward-timing-results/official/runs.csv")
                     if r["arm"] == "interval"],
        "exposure": rows(ROOT / "pressure-results/validated_metrics.csv"),
        "reservation": rows(ROOT / "multi-rival-results/validated_metrics.csv"),
    }
    scores = []
    for group in GROUPS:
        synthetic = group in GROUPS[:3]
        for method, records in baselines.items():
            sample = [r for r in records if r["group"] == group and
                      (synthetic or int(r["seed"]) == SEED)]
            expected = 10 if synthetic else 1
            if len(sample) != expected or len({r["instance"] for r in sample}) != expected:
                raise ValueError(f"Expected {expected} distinct {group} workflows for {method}")
            for metric, reference in zip(METRICS, PAPER[group]):
                actual = mean(float(r[metric]) for r in sample)
                scores.append(dict(group=group, method=method, seed="official_per_dag" if synthetic else SEED,
                                   runs=expected, metric=metric, printed_daq=reference, result=actual,
                                   gain_pct=100 * (1 - actual / reference), improved=actual < reference,
                                   above_5pct=actual < 0.95 * reference))
    write(ROOT / "multi-rival-results/course_stage_one.csv", scores)


if __name__ == "__main__":
    main()
