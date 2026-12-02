"""Build the combined XOR activation-pair table from its archived run records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ARCHIVE_PATH = HERE / "data" / "zoo_source.zip"
TABLE_PATH = HERE / "data" / "zoo_pairs.csv"
RUNS = {
    "wiggle_zoo_2026-11-23_06-32-58_506121": ("float32", "unit"),
    "wiggle_zoo_2026-11-23_06-37-52_003334": ("float32", "positive-wide"),
    "wiggle_zoo_2026-11-23_06-40-17_733906": ("float32", "signed"),
    "wiggle_zoo_2026-11-23_06-43-07_473188": ("float64", "unit"),
    "wiggle_zoo_2026-11-23_06-46-25_186240": ("float64", "positive-wide"),
}
RUN_FILES = ("results.csv", "settings.json", "summary.json")
PAIR_FIELDS = (
    "pair_id", "part1", "part2", "part1_formula", "part2_formula",
    "seeds_requested", "seeds_finished", "valid", "solved", "domain_failures",
    "nonfinite_failures", "best_accuracy", "best_loss",
)
SOURCE_SCRIPT = "wiggle_activation_zoo.py"


def file_record(path: Path, relative_to: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "source_path": path.relative_to(relative_to).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": digest,
    }


def create_archive(source_root: Path) -> None:
    """Copy the untouched source files and locate the omitted raw trial streams."""
    run_root = source_root / "wiggle_zoo_runs"
    relative_to = source_root.parent
    members = {SOURCE_SCRIPT: source_root / SOURCE_SCRIPT}
    for run_id in RUNS:
        for name in RUN_FILES:
            members[f"{run_id}/{name}"] = run_root / run_id / name

    manifest = {
        "source_paths_relative_to": "XOR testing",
        "members": {name: file_record(path, relative_to) for name, path in members.items()},
        "original_full_archive": file_record(run_root / "wiggle_zoo_runs.zip", relative_to),
        "original_trial_streams": [
            file_record(run_root / run_id / "trials.jsonl", relative_to) for run_id in RUNS
        ],
    }
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE_PATH, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in members.items():
            archive.write(path, name)
        archive.writestr("source_manifest.json", json.dumps(manifest, indent=2) + "\n")


def read_pairs(archive: ZipFile) -> list[dict]:
    manifest = json.loads(archive.read("source_manifest.json"))
    for name, record in manifest["members"].items():
        blob = archive.read(name)
        if len(blob) != record["bytes"] or hashlib.sha256(blob).hexdigest() != record["sha256"]:
            raise ValueError(f"Archive member differs from its source record: {name}")

    combined = []
    common_catalogues = None
    for run_id, profile in RUNS.items():
        settings = json.loads(archive.read(f"{run_id}/settings.json"))
        summary = json.loads(archive.read(f"{run_id}/summary.json"))
        csv_text = archive.read(f"{run_id}/results.csv").decode("utf-8-sig")
        pairs = list(csv.DictReader(io.StringIO(csv_text, newline="")))
        dtype, initialization = profile
        archive_catalogues = (settings["part1"], settings["part2"])
        if common_catalogues is None:
            common_catalogues = archive_catalogues
        actual_pairs = {(row["part1"], row["part2"]) for row in pairs}
        expected_pairs = {(part1, part2) for part1 in common_catalogues[0] for part2 in common_catalogues[1]}
        if (
            (settings["dtype"], settings["initialization"]) != profile
            or archive_catalogues != common_catalogues
            or len(pairs) != 2809
            or len(actual_pairs) != len(pairs)
            or actual_pairs != expected_pairs
            or summary["completed_pairs"] != len(pairs)
            or summary["cancelled"]
            or settings["seeds"] != 100
            or settings["steps"] != 3000
            or settings["learning_rate"] != 0.025
            or settings["inputs"] != [[0, 0], [0, 1], [1, 0], [1, 1]]
            or settings["targets"] != [0, 1, 1, 0]
        ):
            raise ValueError(f"Unexpected run configuration or pair coverage: {run_id}")

        for row in pairs:
            finished = int(row["seeds_finished"])
            accounted_for = sum(int(row[key]) for key in ("valid", "domain_failures", "nonfinite_failures"))
            if not (finished == accounted_for == settings["seeds"] == int(row["seeds_requested"])):
                raise ValueError(f"Unexpected seed accounting: {run_id}, pair {row['pair_id']}")
            if not 0 <= int(row["solved"]) <= int(row["valid"]):
                raise ValueError(f"Unexpected success count: {run_id}, pair {row['pair_id']}")
            combined.append({
                "run_id": run_id,
                "dtype": dtype,
                "initialization": initialization,
                **{key: row[key] for key in PAIR_FIELDS},
            })

        any_solved = sum(int(row["solved"]) > 0 for row in pairs)
        if any_solved != summary["solved_pairs"]:
            raise ValueError(f"Pair count disagrees with run summary: {run_id}")
        print(
            f"{dtype:7} {initialization:13} {len(pairs)} pairs, {any_solved} with a perfect seed, "
            f"{sum(int(row['solved']) == 100 for row in pairs)} perfect on every seed"
        )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-from", type=Path, metavar="XOR_ZOO_FOLDER",
        help="recreate the packaged archive from the original XOR_zoo folder before building the table",
    )
    args = parser.parse_args()
    if args.archive_from is not None:
        create_archive(args.archive_from.resolve())

    with ZipFile(ARCHIVE_PATH) as archive:
        pairs = read_pairs(archive)
    with TABLE_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("run_id", "dtype", "initialization", *PAIR_FIELDS))
        writer.writeheader()
        writer.writerows(pairs)
    print(f"Wrote {len(pairs):,} rows to {TABLE_PATH}")


if __name__ == "__main__":
    main()
