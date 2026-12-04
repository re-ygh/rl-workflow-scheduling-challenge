"""Report whether recorded development evidence meets the master prompt gates."""
import argparse
from collections import defaultdict
from pathlib import Path

from analysis.stats import csv_rows


def check(results):
    adaptation = csv_rows(results / "adaptation.csv")
    forecasts = defaultdict(list)
    for row in csv_rows(results / "forecasts.csv"):
        if row["phase"] == "all" and row["spearman"]:
            forecasts[row["run"]].append(float(row["spearman"]))
    budgets = {f'{r["instance"]}__seed{r["seed"]}': r for r in csv_rows(results / "budget.csv")
               if r["variant"] == "full"}
    for record in adaptation:
        key = record["run"]
        budget = budgets[key]
        targets = sum(value > 0.3 for value in forecasts[key])
        weight_gate = record["all_weights_sd_ge_0p03"] == "True"
        time_gate = float(budget["training_wall_s"]) <= 600
        print(f"{key} | preferences {'PASS' if weight_gate else 'FAIL'} | "
              f"forecasts {targets} / 3 | runtime {float(budget['training_wall_s']):.1f} s")
        yield weight_gate and targets >= 3 and time_gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    checks = list(check(parser.parse_args().run / "results"))
    raise SystemExit(0 if checks and all(checks) else 1)
