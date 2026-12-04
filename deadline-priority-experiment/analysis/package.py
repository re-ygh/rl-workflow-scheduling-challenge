"""Package a complete validated EACR experiment with its local evidence."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark.batch_validate import evaluation_plan


def package(run, output):
    root = Path(__file__).resolve().parents[1]
    expected = {entry[3] for entry in evaluation_plan(root / "data")}
    primary = run / "full"
    names = {path.name for path in (primary / "schedules").glob("*.csv")}
    if names != expected or not (primary / "validated_metrics.csv").is_file():
        raise ValueError("A complete batch-validated 45-run evaluation is required")

    def files(folder):
        return sorted(path for path in folder.rglob("*")
                      if path.is_file() and all(not elem.startswith(".") and elem != "__pycache__"
                                               for elem in path.relative_to(folder).parts))

    prefix = root.name
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pending")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for folder in ("analysis", "benchmark", "config", "data", "deadlines", "eacr-paper",
                       "research_tests", "rlsched", "scripts", "tests"):
            for path in files(root / folder):
                archive.write(path, f"{prefix}/{path.relative_to(root).as_posix()}")
        for name in ("README_EACR.md", "requirements-eacr.txt", "smoke_test.py"):
            archive.write(root / name, f"{prefix}/{name}")
        for name in ("RELEASE_SHA256.csv", "BENCHMARK_PROTOCOL.md", "STUDENT_README.md", "RL_Research_Challenge.pdf"):
            archive.write(root.parent / "docs" / "course" / name, f"docs/course/{name}")
        archive.write(root.parent / "docs/experiments/06-counterfactual-regret.md",
                      "docs/experiments/06-counterfactual-regret.md")
        archive.write(root / "pressure-results/validated_metrics.csv", f"{prefix}/pressure-results/validated_metrics.csv")
        for name in ("queue_bounds.py", "analyze.py", "scheduler.py", "run.py"):
            archive.write(root / name, f"{prefix}/{name}")
        for path in files(run):
            archive.write(path, f"{prefix}/local-runs/eacr/official/{path.relative_to(run).as_posix()}")
    with ZipFile(temporary) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"Archive integrity check failed for {corrupt}")
    temporary.replace(output)
    checksum = hashlib.sha256()
    with output.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            checksum.update(chunk)
    digest = checksum.hexdigest()
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output} | SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.run, args.output)
