"""Publish a compact acceptance record from the completed primary release."""
from pathlib import Path
from analyze import rows, GROUPS, METRICS

def main():
    root=Path("pressure-results")
    data=rows(root/"groups.csv")
    paper_wins=sum(float(r["gain_vs_published"])>5 for r in data)
    previous_wins=sum(float(r["gain_vs_prior_interval"])>0 for r in data)
    audit=rows(root/"action_coverage.csv")
    probes=rows(root/"rival_probes.csv")
    certified=rows(root/"release_verification.csv")
    assert len(certified)==72 and all(r["equal_to_student_zip"]=="True" for r in certified)
    assert len(rows(root/"validated_metrics.csv"))==45
    parts=[
        "# Deadline exposure submission",
        "Open the [English manuscript](delivery/manuscript.pdf) and [defense slides](delivery/defense.pdf). "
        "The presentation includes a checkpoint-to-schedule live replay. [Timed notes](../../docs/DEFENSE_QUEUE.md) · "
        "[Reproduction commands](../../docs/REPRODUCE_QUEUE.md).",
        "## Official group comparisons",
        f"The proposed policy lowers {previous_wins}/24 group means against the previous interval parameters. "
        f"It exceeds the strict five-percent threshold in {paper_wins}/24 descriptive comparisons with rounded paper means. "
        "The target is simultaneous improvement for each group and metric against a verified DAQ-TORL run.",
        "| Group | Makespan gain | Energy gain | Cost gain | Tardiness gain |",
        "|---|---:|---:|---:|---:|"]
    for g in GROUPS:
        values=[next(r for r in data if r["group"]==g and r["metric"]==m) for m in METRICS]
        parts.append("| "+g+" | "+" | ".join(f"{float(r['gain_vs_prior_interval']):+.2f}%" for r in values)+" |")
    parts+=["","Positive values mean a lower group mean than the previous interval actor. Full raw values, "
        "sample SDs and printed comparisons appear in [groups.csv](groups.csv).",
        "## Course checklist",
        "| Requirement | Evidence and status |","|---|---|",
        "| Official inputs and evaluator | 72 input, deadline, simulator and test files match the supplied student ZIP byte for byte. [Hashes](release_verification.csv) |",
        "| Full learned decision authority | Independently audited "+f"{sum(int(r['decisions']) for r in audit):,} decisions and {sum(int(r['total_pairs']) for r in audit):,} pair scores. "
        "[Coverage](action_coverage.csv) and [checkpoint feature audits](displacement_audit.csv) |",
        "| Per-action future reasoning | Every pair has three child predictions plus a rival prediction and pressure-weighted finish gap. "
        f"{len(probes)} offline rival probes and bounded child probes measure uncertainty empirically. [Forecasts](queue_forecasts) · [Rival errors](rival_probes.csv) · [Child errors](child_probes.csv) |",
        "| Adaptive multi-objective weights | Four context-dependent weights per event with run-level ranges. [Raw traces](traces) · [Ranges](action_coverage.csv) |",
        "| Per-instance training and exact output | 45 deterministic schedules with 20 episodes per trained run, zero for the initialized control. "
        "[Schedules](schedules) · [Replay](validated_metrics.csv) · [Models](models) · [Learning curves](runs) |",
        "| Original mechanism and ablations | Displacement, deadline exposure, flat-gap control, disabled forecasts, equal preferences, no queue features and initialized control. "
        "Independent uniform behavioral schedules are also included. [Paired controls](paired.csv) · [Uniform control](chance) |",
        "| Six groups and inferential statistics | Physical means and sample SDs. Thirty matched synthetic blocks, bootstrap intervals, Wilcoxon tests, Holm correction and rank-biserial effects. "
        "[Group table](groups.csv) · [Four-metric chart](outcomes.png) · [Comparison to first study](paired_vs_first_study.csv) |",
        "| Budget, research report and defense | Runtime, gradient counts, models, latency and explicit offline diagnostic steps. "
        "[Runtime](runtime.csv) · [Hardware](hardware.json) · [Manuscript and defense](delivery) |",
        "| Verified DAQ and excellence tier | Pending external reference. All six optimistic joint-gain ceilings are below 5% against rounded paper means. "
        "[Bounds](bounds.csv) · [Original archive inventory and reference procedure](../../docs/COURSE_REFERENCE.md) |",
        "", "The student ZIP does not include the as-executed DAQ-TORL scheduler or its matched schedules. "
        "The paper comparison is descriptive. The submission supports a research assessment with both gains and regressions. "
        "Award qualification and a grade require the instructor's evaluation."]
    # Keep table rows adjacent and separate sections as Markdown blocks.
    result=[]
    for part in parts:
        if result and part and not (part.startswith("|") and result[-1].startswith("|")):
            result.append("")
        result.append(part)
    (root/"README.md").write_text("\n".join(result)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()

