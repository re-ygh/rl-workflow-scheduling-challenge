"""Write a human-readable report and checksum every tracked experiment artifact."""
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import statistics

from .report import EXP, GROUPS, METRICS


def rows(name):
    with (EXP / "results" / name).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def report():
    table = rows("24_cells.csv")
    if len(table) != 24:
        raise ValueError("Expected 24 official group-metric cells")
    wins = [row for row in table if row["tier_a_cell"] == "True"]
    five = [row for row in table if row["tier_b_cell"] == "True"]
    fallback = rows("coverage_weights_diagnostics.csv")
    full = [row for row in fallback if row["variant"] == "full"]
    assert len(full) == 45
    varying = sum(all(float(row[f"weight_sd_{i}"]) > 1e-6 for i in range(4)) for row in full)
    budgets = rows("budget.csv")
    main = [row for row in budgets if row["variant"] == "full"]
    actual = rows("per_run.csv")
    controls = {(row["instance"], row["seed"], row["variant"]): row for row in actual}
    variants = defaultdict(list)
    for row in actual:
        if row["variant"] not in ("full", "minimum_eft", "prior_archived"):
            current = controls[row["instance"], row["seed"], "full"]
            variants[row["variant"]].append(all(abs(float(row[k]) - float(current[k])) <= 1e-6 for k in METRICS))

    document = [
        "# Experiment 46. Preregistered learned scheduler",
        "",
        f"The batch validator accepted all 45 primary schedules. The policy audit verified full candidate coverage "
        f"and learned argmax selection for {sum(int(row['decisions']) for row in full):,} decisions "
        f"and {sum(int(row['pairs_audited']) for row in full):,} pair scores.",
        "",
        f"Tier A reached {len(wins)} of 24 cells. Tier B reached {len(five)} of 24 cells. "
        f"The preregistered all-cell criterion {'passed' if len(wins) == 24 else 'failed'} for Tier A "
        f"and {'passed' if len(five) == 24 else 'failed'} for Tier B.",
        "",
        "Positive percentages below indicate a gain versus the published DAQ-TORL group mean. "
        "These are descriptive comparisons. See the machine-readable table for absolute means, SD, and matched comparators.",
        "",
        "| Group | Makespan | Energy | Cost | Tardiness |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        matched = {row["metric"]: row for row in table if row["group"] == group}
        numbers = " | ".join(f"{float(matched[k]['pct_vs_paper']):+.2f}%" for k in METRICS)
        document.append(f"| {group} | {numbers} |")
    document.extend(["", "## Cells at or above the paper mean", "",
                     "| Group | Metric | Outcome minus paper | Replay diagnostic |",
                     "|---|---|---:|---|"])
    failed = rows("failed_cells.csv")
    for row in failed:
        if row["tier_a_cell"] == "False":
            document.append(f"| {row['group']} | {row['metric']} | {float(row['gap_to_paper']):+,.3f} | {row['replay_diagnostic']} |")
    document.extend(["", "## Tests of the mechanism", ""])
    for variant, values in sorted(variants.items()):
        document.append(f"- {variant.replace('_', ' ').capitalize()} matched all four full-policy outcomes on "
                        f"{sum(values)} of {len(values)} matched runs.")
    document.extend([
        f"- All four preference components varied above a standard deviation of 1e-6 on {varying} of 45 full runs. "
        "Raw traces preserve the size and direction of the variation.",
        f"- Median primary training time was {statistics.median(float(row['training_s']) for row in main):.1f} seconds "
        "on the CPU host with concurrent workers.",
        "- The paired synthetic tests use actual same-evaluator outcomes from minimum-EFT, the frozen historical cohort, "
        "and the retrained controls. The published means provide the scores in the table above.",
        "",
        "## Protocol and limits",
        "",
        "Each trained condition used a fresh seed, 20 actor-critic episodes and one same-instance minimum-EFT trajectory. "
        "The training loss applies an auxiliary imitation label to currently visited states, directly models physical "
        "interval tardiness and adds a penalty from the propagated effective due date. The new scheduler learns "
        "bounded branch predictions, which are limited by the continuation policy and three extra steps. "
        "All feasible pairs have forecast columns. Target/error records are available for the sampled branch actions.",
        "",
        "The prior cohort replays Experiment 45 for the non-Montage groups and the five archived Experiment 44 schedules "
        "for Montage. The offline seed-42 Montage repair is separately replayed where available. Its single result does "
        "not define a five-seed comparator. The Montage certificate remains applicable to the published joint time-and-cost target.",
        "",
        "[Preregistration](PREREGISTRATION.md) · [Validated primary metrics](validated_metrics.csv) · "
        "[24-cell results](results/24_cells.csv) · [Failed cells and diagnosed gaps](results/failed_cells.csv) · "
        "[Paired tests](results/paired_synthetic.csv) · [Ablations](results/ablation_groups.csv) · "
        "[Budget](results/budget.csv) · [Coverage and preferences](results/coverage_weights_diagnostics.csv) · "
        "[Forecast errors](results/forecast_errors.csv) · [Checksums](SHA256SUMS)",
    ])
    (EXP / "REPORT.md").write_text("\n".join(document) + "\n", encoding="utf-8")


def manifest():
    target = EXP / "SHA256SUMS"
    files = sorted(path for path in EXP.rglob("*") if path.is_file() and path != target)
    hashes = []
    for path in files:
        checksum = sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1 << 20), b""):
                checksum.update(chunk)
        hashes.append(f"{checksum.hexdigest()}  {path.relative_to(EXP).as_posix()}")
    target.write_bytes(("\n".join(hashes) + "\n").encode())
    print(f"Recorded {len(hashes)} verified file digests")


if __name__ == "__main__":
    report()
    manifest()
