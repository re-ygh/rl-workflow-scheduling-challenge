"""Compare a frozen 24-decision screen with full continuation on nine official DAGs."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from time import perf_counter


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "docs/experiments"
REVISION = "156c8fececa3c48fec51c7bf128b943a0faed04f"
POLICY = EXPERIMENTS / "35-lookahead-screening/screening.py"
FRACTION = 0.10
HORIZON = 24
ALGORITHM_SOURCES = (
    POLICY, EXPERIMENTS / "32-lookahead-cost-guard/lookahead.py",
    EXPERIMENTS / "29-transferable-cost-guard/pilot.py",
    ROOT / "deadline-priority-experiment/benchmark/core.py",
    ROOT / "deadline-priority-experiment/rlsched/baselines/mineft.py",
    ROOT / "deadline-priority-experiment/rlsched/fastfork.py",
)


def verify_pin(paths):
    hashes = {}
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        frozen = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REVISION}:{name}"])
        checked = path.read_bytes()
        if name.startswith("deadline-priority-experiment/rlsched/"):
            checked = checked.replace(b"\r\n", b"\n")
        if frozen != checked:
            raise ValueError(f"Source or data differs from the frozen baseline: {name}")
        hashes[name] = hashlib.sha256(frozen).hexdigest()
    return hashes


def main(output):
    hashes = verify_pin(ALGORITHM_SOURCES)
    screen = runpy.run_path(str(POLICY))
    full, prior = screen["FULL"], screen["PRIOR"]
    cases = ["CyberShake_1000", "Inspiral_1000", "Montage_1000",
             *(f"{stem}_rep{repeat}" for stem in prior["SYNTHETIC"] for repeat in (5, 10))]
    panel = prior["official"]("official_screen", cases)
    hashes.update(verify_pin(path for item in panel for path in (item["instance"], item["deadlines"])))
    (output / "schedules").mkdir(parents=True, exist_ok=False)
    rows, differences, attempts, shadow_rows = [], [], [], []
    diagnostic_steps = 0
    started = perf_counter()
    for item in panel:
        baseline = full["without_forks"](prior["run"](item, "minimum_eft", output))
        exact, checks = full["run"](item, "lookahead_0.10", baseline, output, FRACTION)
        screened, screened_checks = screen["screened_run"](item, baseline, output, HORIZON)
        archived = EXPERIMENTS / "36-lookahead-official-replay/official-results" / exact["schedule"]
        if archived.read_bytes() != (output / exact["schedule"]).read_bytes():
            raise RuntimeError(f"Frozen exact control differs from Experiment 36 on {exact['instance']}")
        shadow, steps = screen["shadow"](item, exact, checks, output)
        diagnostic_steps += steps
        shadow_rows.extend(row for row in shadow if row["horizon"] == HORIZON)
        attempts.extend((*checks, *screened_checks))
        x = prior["compare"](exact, baseline)
        y = prior["compare"](screened, baseline)
        deltas = {key: y[key] - x[key] for key in prior["METRICS"]}
        comparison = {
            "instance": x["instance"],
            "cost_gain_exact_pct": x["cost_gain_pct"], "cost_gain_screened_pct": y["cost_gain_pct"],
            **{f"screen_minus_exact_{key}": value for key, value in deltas.items()},
            "steps_exact": x["hypothetical_steps"], "steps_screened": y["hypothetical_steps"],
            "same_schedule_bytes": (output / x["schedule"]).read_bytes() == (output / y["schedule"]).read_bytes(),
            "pass_quality_and_no_cost_or_late_regression": (
                y["quality_pass"] and deltas["cost_cents"] <= 1e-9 and deltas["sla_tardiness_s"] <= 1e-9
            ),
        }
        differences.append(comparison)
        rows.extend((prior["compare"](baseline, baseline), x, y))
        print(json.dumps(comparison), flush=True)
    screen["write_rows"](output / "paired_metrics.csv", rows, rows[0].keys())
    screen["write_rows"](output / "screen_vs_exact.csv", differences, differences[0].keys())
    screen["write_rows"](output / "same_state_h24.csv", shadow_rows, (
        "instance", "decision", "horizon", "task_id", "candidate_vm", "exact_admitted", "exact_chosen", "screen_retained",
    ))
    with (output / "fork_outcomes.jsonl").open("x", encoding="utf-8") as file:
        for row in attempts:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    exact_steps = sum(row["steps_exact"] for row in differences)
    short_steps = sum(row["steps_screened"] for row in differences)
    saving = 1 - short_steps / exact_steps if exact_steps else 0
    quality = sum(row["pass_quality_and_no_cost_or_late_regression"] for row in differences)
    result = {
        "pinned_revision": REVISION, "verified_input_sha256": hashes,
        "workflows": len(panel), "replayed_schedules": len(rows), "training_episodes": 0,
        "same_schedules_as_exact": sum(row["same_schedule_bytes"] for row in differences),
        "exact_control_schedules_identical_to_experiment_36": len(panel),
        "exact_steps": exact_steps, "screened_steps": short_steps, "step_saving_fraction": saving,
        "paired_quality_passes": quality,
        "h24_shadow": screen["classifier"](shadow_rows, HORIZON),
        "shadow_steps_all_three_horizons_excluded_from_comparison": diagnostic_steps,
        "accepts_screen": saving >= .20 and quality == len(panel),
        "hypothetical_wall_s": {arm: sum(row["hypothetical_wall_s"] for row in rows if row["arm"] == arm)
                                for arm in ("lookahead_0.10", "screen_24")},
        "inference_wall_s": {arm: sum(row["inference_wall_s"] for row in rows if row["arm"] == arm)
                             for arm in ("minimum_eft", "lookahead_0.10", "screen_24")},
        "process_wall_s_excluding_input_hashes": perf_counter() - started,
    }
    prior["write_json"](output / "summary.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "verified_input_sha256"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
