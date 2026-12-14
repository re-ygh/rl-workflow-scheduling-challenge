"""Score every archived 45-run method against the printed DAQ-TORL group means.

Instructor rule: a printed five-run mean is the target for one run. Synthetic
groups average the ten official DAGs (one run each). Scientific workflows use
seed 42 and, separately, the best single seed of the five archived seeds.
"""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "deadline-priority-experiment"
METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")
PAPER = {
    "S1": [131300, 136300000, 1447000, 228000],
    "S2": [174000, 209100000, 2193000, 131000],
    "S3": [248400, 244900000, 2649000, 178000],
    "CyberShake": [575.243, 675000, 6890, 4519],
    "Inspiral": [5454.427, 6502000, 69129, 4373],
    "Montage": [324.622, 369000, 3439, 214],
}


def group_of(instance):
    return instance.split("_")[0].upper() if instance.startswith("s") else instance.split("_")[0]


def read(path, arm=None, instance=None):
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if arm is None or r.get("arm") == arm]
    for r in rows:
        r.setdefault("instance", instance)
    for r in rows:
        r.setdefault("group", group_of(r["instance"]))
    return rows


def sources():
    yield "teammate_baseline", read(EXP / "pressure-results/submission-2026-11-30/validated_metrics.csv")
    yield "deadline_priority", read(EXP / "deadline-results/validated_metrics.csv")
    rt = EXP / "reward-timing-results/official/runs.csv"
    yield "reward_assignment", read(rt, "assignment")
    yield "reward_interval", read(rt, "interval")
    yield "ready_queue", read(EXP / "queue-results/validated_metrics.csv")
    yield "exposure", read(EXP / "pressure-results/validated_metrics.csv")
    yield "reservation", read(EXP / "multi-rival-results/validated_metrics.csv")
    yield "cost_aware_search_exp47", read(Path(__file__).resolve().parent / "official/validated_metrics.csv")
    montage = read(ROOT / "docs/experiments/44-montage-frozen-policy-search/analysis/per_seed.csv", None, "Montage_1000")
    yield "montage_policy_search_exp44", montage
    for path in sorted(EXP.glob("pressure-results/*_replay.csv")):
        yield "exposure_" + path.stem.replace("_replay", ""), read(path)


def score(method, rows):
    out = []
    for g, ref in PAPER.items():
        sample = [r for r in rows if r["group"] == g]
        if g in GROUPS[:3]:
            if len({r["instance"] for r in sample}) != 10 or len(sample) != 10:
                continue
            picks = {"mean_10_dags": sample}
        else:
            if not sample:
                continue
            seed42 = [r for r in sample if int(r["seed"]) == 42]
            picks = {"seed42": seed42} if seed42 else {}
            # Best single seed: most cells beaten, then largest summed gain.
            def key(r):
                gains = [1 - float(r[m]) / v for m, v in zip(METRICS, ref)]
                return (sum(x > 0 for x in gains), sum(x > 0.05 for x in gains), sum(gains))
            picks["best_seed"] = [max(sample, key=key)]
        for pick, chosen in picks.items():
            row = dict(method=method, group=g, pick=pick,
                       seed=";".join(sorted({r["seed"] for r in chosen})))
            for m, v in zip(METRICS, ref):
                val = mean(float(r[m]) for r in chosen)
                row[m] = val
                row[m + "_gain_pct"] = round(100 * (1 - val / v), 3)
            gains = [row[m + "_gain_pct"] for m in METRICS]
            row["beaten"] = sum(x > 0 for x in gains)
            row["beaten_5pct"] = sum(x > 5 for x in gains)
            out.append(row)
    return out


def main():
    rows = [r for method, data in sources() for r in score(method, data)]
    dest = Path(__file__).resolve().parent / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "scorecard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = {}
    for r in rows:
        k = (r["group"], r["pick"])
        if k not in best or (r["beaten"], r["beaten_5pct"]) > (best[k]["beaten"], best[k]["beaten_5pct"]):
            best[k] = r
    (dest / "best_per_group.json").write_text(json.dumps(list(best.values()), indent=1))
    for r in rows:
        print(f"{r['method']:28s} {r['group']:10s} {r['pick']:12s} " +
              " ".join(f"{r[m + '_gain_pct']:+9.2f}" for m in METRICS) + f"  {r['beaten']}/4 {r['beaten_5pct']}/4")


if __name__ == "__main__":
    main()
