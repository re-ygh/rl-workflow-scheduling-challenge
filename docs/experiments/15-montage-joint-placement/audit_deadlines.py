"""Verify the course Montage deadlines against the calibration in DAQ-TORL."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from benchmark.core import EventDrivenEnv, Workflow, replay_schedule
from rlsched.baselines import mineft


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "08-eacr-montage-seed42"
INSTANCE = Path("data/Montage_1000.json")
DEADLINES = Path("deadlines/Montage_1000.csv")
ARCHIVE_ROOT = "RL_Research_Challenge_02/"
TOLERANCE = 6e-10


def main(archive, output):
    output.mkdir()
    memo = json.loads((BASELINE / "paper-reference.json").read_text(encoding="utf-8"))
    with ZipFile(archive) as source:
        pdf_name = ARCHIVE_ROOT + "paper/DAQ-TORL_paper.pdf"
        paper_sha = hashlib.sha256(source.read(pdf_name)).hexdigest()
        assert paper_sha == memo["pdf_sha256"]
        for path in (INSTANCE, DEADLINES):
            assert source.read(ARCHIVE_ROOT + path.as_posix()) == path.read_bytes()
        archived_generator_present = any("generator" in name.lower() for name in source.namelist())
    workflow = Workflow(INSTANCE, DEADLINES)
    stable = EventDrivenEnv(workflow)
    state = stable.observe()
    while not stable.done:
        # min() keeps the first enumerated candidate among equal EFT values.
        pair = min(state["candidates"], key=lambda candidate: candidate["eft_s"])
        state = stable.step(pair["task_id"], pair["vm_id"])
    lexical = mineft.run(workflow)
    stable_path = output / "minimum_eft_calibration_montage.csv"
    stable.write_schedule(stable_path)
    assert replay_schedule(INSTANCE, DEADLINES, stable_path) == stable.result()
    eacr = BASELINE / "full/schedules/Montage_1000__seed42.csv"
    with DEADLINES.open(encoding="utf-8-sig", newline="") as file:
        deadline_rows = list(csv.DictReader(file))
    assert len(deadline_rows) == len(workflow.deadlines) == 1000

    def due(finish):
        return finish + max((1.10 - 1) * finish, 1e-9)

    rows = []
    for task in workflow.task_ids:
        reference_due = due(stable.finish[task])
        lexical_due = due(lexical.finish[task])
        rows.append({
            "task": task, "supplied_due_s": workflow.deadlines[task],
            "first_minimum_eft_due_s": reference_due, "lexical_minimum_eft_due_s": lexical_due,
            "first_minimum_eft_abs_error_s": abs(workflow.deadlines[task] - reference_due),
            "lexical_minimum_eft_abs_error_s": abs(workflow.deadlines[task] - lexical_due),
        })
    with (output / "per_task_deadline_comparison.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    error_fields = ("first_minimum_eft_abs_error_s", "lexical_minimum_eft_abs_error_s")
    summary = {
        "paper_pdf_sha256": paper_sha, "paper_sections": ["3.3, Eq. 10", "5.2", "5.3", "6.9", "Table 10"],
        "workflow_and_deadlines_equal_archive_bytes": True, "packaged_generator_named": archived_generator_present,
        "tasks": len(rows), "comparison_tolerance_s": TOLERANCE,
        "errors": {
            name: {"max": max(row[name] for row in rows),
                   "count_above_tolerance": sum(row[name] > TOLERANCE for row in rows)}
            for name in error_fields
        },
        "calibration_schedule_byte_identical_to_eacr_seed42": stable_path.read_bytes() == eacr.read_bytes(),
        "first_minimum_eft_metrics": stable.result(), "lexical_minimum_eft_metrics": lexical.result(),
        "paper_tardiness_mean_s": memo["replay_unit_means"]["sla_tardiness_s"],
        "paper_tardiness_sample_sd_s": memo["replay_unit_sample_sd"]["sla_tardiness_s"],
    }
    (output / "deadline_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", default=ROOT / "deadline-audit", type=Path)
    args = parser.parse_args()
    main(args.archive, args.out)
