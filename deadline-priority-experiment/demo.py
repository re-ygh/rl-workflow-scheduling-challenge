"""Show a consequential logged scheduling decision and replay its full schedule."""
import argparse
import gzip
import json
from pathlib import Path

from benchmark import replay_schedule

ROOT = Path(__file__).resolve().parent
SAMPLE = "s2_big_tasks750_vms7_ccr1p0_rep1__seed42"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", default=SAMPLE, help="Schedule stem without .csv")
    parser.add_argument("--output", type=Path, default=ROOT / "pressure-results" / "submission-2026-11-30")
    options = parser.parse_args()
    name = options.schedule
    instance = name.rsplit("__seed", 1)[0]
    traces = options.output / "traces" / (name + ".jsonl.gz")
    with gzip.open(traces, "rt", encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    best = None
    for event in events:
        selected = event["pairs"][event["selected_index"]]
        alternatives = [p for p in event["pairs"] if p[0] == selected[0] and p[1] != selected[1]]
        for alternative in alternatives:
            gap = (abs(selected[5] - alternative[5]), abs(selected[3] - alternative[3]))
            if best is None or gap > best[0]:
                best = gap, event, selected, alternative
    if best is None:
        event = max(events, key=lambda e: e["feasible"])
        selected = event["pairs"][event["selected_index"]]
        alternative = next((p for p in event["pairs"] if p != selected), None)
    else:
        _, event, selected, alternative = best
    print(f"Decision {event['decision']} at simulated time {event['event_s']:.3f} s")
    print(f"{event['feasible']} feasible pairs, {event['scored']} scored, {event['masked']} masked")
    print("Weights M/E/C/L:", " ".join(f"{w:.3f}" for w in event["weights_M_E_C_L"]))
    description = "task/VM | score | latest child delay (s) | mean child tardiness (s) | occupancy penalty (s)"
    print(description)
    for label, row in (("Selected", selected), ("Alternative", alternative)):
        if row:
            print(f"{label:12} {row[0]}/{row[1]} | " + " | ".join(f"{x:.4f}" for x in row[2:]))
    metrics = replay_schedule(ROOT / "data" / (instance + ".json"),
                              ROOT / "deadlines" / (instance + ".csv"),
                              options.output / "schedules" / (name + ".csv"))
    print("\nSchedule replay passed. Physical outcomes:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
