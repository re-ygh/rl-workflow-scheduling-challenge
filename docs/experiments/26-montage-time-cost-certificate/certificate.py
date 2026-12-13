"""Certify a Montage time/cost lower bound with exact rational arithmetic."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
INSTANCE = ROOT / "deadline-priority-experiment/data/Montage_1000.json"
PRINTED_SECONDS = Fraction("324.622")
PRINTED_CENTS = Fraction(3439)
RETAINED_RATIO = Fraction(95, 100)


def certificate(instance):
    raw = instance.read_bytes()
    data = json.loads(raw, parse_float=Fraction)
    total_work = sum(task["mi"] for task in data["tasks"])
    machines = sorted(
        (vm["price_cent_per_s"] / vm["mips"], vm["vm_id"], vm["mips"])
        for vm in data["vms"]
    )

    time_cap = PRINTED_SECONDS * RETAINED_RATIO
    cost_cap = PRINTED_CENTS * RETAINED_RATIO
    pending = total_work
    fractional_cost = Fraction(0)
    allocations = []
    for price_per_mi, vm_id, speed in machines:
        capacity = speed * time_cap
        assigned = min(pending, capacity)
        pending -= assigned
        fractional_cost += price_per_mi * assigned
        allocations.append({
            "vm_id": vm_id,
            "cap_mi": float(capacity),
            "assigned_mi": float(assigned),
            "cost_cent_per_mi": float(price_per_mi),
        })
        if pending == 0:
            marginal_price = price_per_mi
            break
    else:
        raise ValueError("The time cap is already infeasible on total capacity alone.")

    slope = sum(max(0, marginal_price - rate) * speed for rate, _, speed in machines)
    intercept = marginal_price * total_work
    cost_floor = intercept - time_cap * slope
    if fractional_cost != cost_floor:
        raise RuntimeError("The fractional solution and exact dual certificate disagree.")
    time_floor_at_cost_cap = (intercept - cost_cap) / slope
    return {
        "instance": instance.relative_to(ROOT).as_posix(),
        "instance_sha256": hashlib.sha256(raw).hexdigest(),
        "assignments": len(data["tasks"]),
        "machines": len(data["vms"]),
        "total_work_mi": int(total_work),
        "time_cap_s": float(time_cap),
        "cost_cap_cents": float(cost_cap),
        "lower_bound_cents": float(cost_floor),
        "lower_bound_cents_exact": str(cost_floor),
        "gap_cents": float(cost_floor - cost_cap),
        "optimistic_cost_improvement_pct": float(100 * (1 - cost_floor / PRINTED_CENTS)),
        "time_floor_at_cost_cap_s": float(time_floor_at_cost_cap),
        "time_floor_at_cost_cap_s_exact": str(time_floor_at_cost_cap),
        "marginal_price_cent_per_mi_exact": str(marginal_price),
        "dual_intercept_cents_exact": str(intercept),
        "dual_slope_cents_per_second_exact": str(slope),
        "simultaneous_five_percent_time_cost_possible_in_relaxation": cost_floor <= cost_cap,
        "operational_paper_cost_target_excluded_by_bound": cost_floor >= PRINTED_CENTS,
        "allocation_in_price_order": allocations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = certificate(INSTANCE)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
