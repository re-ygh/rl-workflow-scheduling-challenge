"""Build the numerical research summary from a fully replayed benchmark folder."""
import argparse
from pathlib import Path

from analysis.feasibility import METRICS
from analysis.stats import csv_rows, key


LABELS = ("Makespan", "Energy", "Cost", "Tardiness")


def display(value):
    return f"{float(value):+.2f}%" if value else "n/a"


def main(run):
    validated = csv_rows(run / "full/validated_metrics.csv")
    if len({key(row) for row in validated}) != 45:
        raise ValueError("Publication summary requires 45 independent schedule replays")
    output = run / "results"
    comparison = csv_rows(output / "group_comparisons.csv")
    if len(comparison) != 24 or any(r["comparison_scope"] != "all expected runs" for r in comparison):
        raise ValueError("Missing complete group comparisons")
    preference = csv_rows(output / "adaptation.csv")
    matched = csv_rows(output / "stats_synthetic.csv")
    budgets = csv_rows(output / "budget.csv")
    weights_pass = sum(r["all_weights_sd_ge_0p03"] == "True" for r in preference)
    body = [
        "# Counterfactual scheduler benchmark",
        "",
        f"Independent replay validated {len(validated)} schedules. The event logs record "
        f"{sum(int(r['assignments']) for r in validated):,} decisions.",
        "",
        "Positive percentages below indicate a lower physical outcome.",
        "",
        "| Group | Comparator | Makespan | Energy | Cost | Tardiness |",
        "|---|---|---:|---:|---:|---:|",
    ]
    groups = sorted({row["group"] for row in comparison})
    for name in groups:
        rows = {r["metric"]: r for r in comparison if r["group"] == name}
        for column, label in (("current_gain_pct", "Current submission"),
                              ("daqtorl_gain_pct", "Local DAQ-TORL reconstruction"),
                              ("paper_gain_pct", "Published group mean")):
            values = " | ".join(display(rows[metric].get(column, "")) for metric in METRICS)
            body.append(f"| {name} | {label} | {values} |")
    body.extend(["", "## Outcome counts", ""])
    for column, label in (("current_gain_pct", "Current submission"),
                          ("daqtorl_gain_pct", "Local DAQ-TORL reconstruction"),
                          ("paper_gain_pct", "Published group mean")):
        values = [float(r[column]) for r in comparison if r.get(column)]
        changes = sum(v > 1e-8 for v in values)
        five = sum(v > 5.0 for v in values)
        body.append(f"- {label} had {changes} improved group outcomes out of {len(values)} comparable "
                    f"cells. {five} exceeded a five-percent reduction.")
    significant = [r["metric"] for r in matched if r["comparator"] == "daqtorl"
                   and r["significant_improvement"] == "True"]
    message = f"Improvement met the Holm and interval criteria for {', '.join(significant)}."
    body.extend(["", "## Diagnostics", "",
                 f"- {weights_pass} of {len(preference)} runs met the preference variation gate.",
                 f"- {message}" if significant else "- The reconstructed DAQ-TORL comparison produced no significant "
                 "synthetic metric gains under the Holm and interval criteria."])
    ablations = sorted({r["variant"] for r in budgets if r["variant"].startswith("no_")
                        or r["variant"] in ("fixed_preferences", "untrained")})
    if ablations:
        for name in ablations:
            controls = [r for r in budgets if r["variant"] == name]
            matched_updates = {(r["instance"], r["seed"]): r["gradient_updates"] for r in budgets
                               if r["variant"] == "full"}
            same = sum(r["gradient_updates"] == matched_updates[(r["instance"], r["seed"])] for r in controls)
            body.append(f"- {name.replace('_', ' ').capitalize()} produced {len(controls)} schedules "
                        f"with {same} gradient budgets equal to the full policy.")
    body.extend(["", "Published aggregates support descriptive group comparisons. The local DAQ-TORL "
                 "implementation uses documented reconstruction assumptions. A blank comparison means the reference "
                 "was zero or the matched cohort was unavailable.", "",
                 "[Validated schedules](../full/validated_metrics.csv) | [Per-run budget](budget.csv) | "
                 "[All group comparisons](group_comparisons.csv) | [Paired synthetic tests](stats_synthetic.csv) | "
                 "[Forecast diagnostics](forecasts.csv) | [Physical bounds](joint_bounds.csv)"])
    (output / "SUMMARY.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    print(output / "SUMMARY.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
