"""Archive compact benchmark evidence and a separate package of all foresight logs."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from analyze import paired, rows, write

FILES = ("validated_metrics.csv", "no_reservation_metrics.csv", "groups.csv", "paired.csv",
         "reservation_audit.csv", "reservation_probes.csv", "settings.json", "hardware.json")


def archive(path, source, paths):
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for part in paths:
            item = source / part
            for file in sorted(item.rglob("*") if item.is_dir() else [item]):
                if file.is_file():
                    bundle.write(file, file.relative_to(source))
    with ZipFile(path) as bundle:
        if bad := bundle.testzip():
            raise ValueError(f"Corrupt member in {path}: {bad}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(args.run / name, args.evidence / name)
    write(args.evidence / "paired_ablation.csv", paired(rows(args.run / "validated_metrics.csv"),
          rows(args.run / "no_reservation_metrics.csv"), "no_reservation"))
    archive(args.evidence / "schedules_and_checkpoints.zip", args.run, ("schedules", "models", "ablations", "runs"))
    archive(args.traces, args.run, ("traces", "reservation_forecasts", *FILES))
    

if __name__ == "__main__":
    main()

