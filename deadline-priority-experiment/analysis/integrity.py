"""Release integrity check independent of the student implementation."""
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {"benchmark", "data", "deadlines", "tests"}


def verify():
    manifest = ROOT.parent / "docs" / "course" / "RELEASE_SHA256.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        entries = [row for row in csv.DictReader(file)
                   if row["relative_path"].split("/")[0] in PROTECTED]
    if not entries:
        raise ValueError(f"No protected files in {manifest}")
    for entry in entries:
        path = ROOT / entry["relative_path"]
        data = path.read_bytes()
        if len(data) != int(entry["size_bytes"]) or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Release file differs: {path}")
    return len(entries)


if __name__ == "__main__":
    print(f"Verified {verify()} protected release files")
