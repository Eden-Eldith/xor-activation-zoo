"""Run the three classification sweeps and collect them with the archived ranking run."""

import argparse
import csv
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
from io import TextIOWrapper
from itertools import product
import json
from pathlib import Path
import sys
from threading import Event
from types import ModuleType
from zipfile import ZIP_DEFLATED, ZipFile


DATA = Path(__file__).resolve().parent / "data"
SOURCE = DATA / "ranking_source.zip"
OUTPUT = DATA / "four-task-runs"
TABLE = DATA / "four_task_results.csv"
RUNNER = "wiggle_activation_zoo_with_ranking.py"
TASKS = ("four-point", "dense-xor", "checkerboard")
RECORDS = ("settings.json", "summary.json", "results.csv", "trials.jsonl", "run.log")
GIB = 1024 ** 3


def load_source():
    """Read the historical GPU runner and the settings for the completed rank run."""
    with ZipFile(SOURCE) as archive:
        script = archive.read(RUNNER)
        settings = json.loads(archive.read("settings.json"))
        summary = json.loads(archive.read("summary.json"))
    expected = {
        "task": "rrf-ltr", "seeds": 30, "steps": 3000, "learning_rate": .02, "batch_size": 256,
        "dtype": "float32", "initialization": "unit", "train_points": 3072, "test_points": 10000,
        "cuda_batch_size": 64, "cuda_graphs": True,
    }
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved ranking settings disagree with the paper sweep budget.")
    if summary.get("completed_entries") != 3398 or summary.get("cancelled") or summary.get("error"):
        raise ValueError("The ranking archive does not contain the completed 3,398-entry run.")
    source_name = str(SOURCE / RUNNER)
    runner = ModuleType(Path(RUNNER).stem)
    runner.__file__ = source_name
    sys.modules[runner.__name__] = runner
    exec(compile(script, source_name, "exec"), runner.__dict__)
    ordered_rosters = [(key, runner.ACTIVATIONS) for key in ("part1", "part2")]
    ordered_rosters.append(("standalone", runner.STANDALONE_MODELS))
    for key, catalogue in ordered_rosters:
        settings[key] = tuple(settings[key])
        if len(settings[key]) != len(catalogue) or set(settings[key]) != set(catalogue):
            raise ValueError(f"Archived {key} roster differs from its source catalogue.")
    settings["dataset_path"] = ""
    metadata = {
        "runner": RUNNER,
        "runner_sha256": hashlib.sha256(script).hexdigest(),
        "ranking_settings": "settings.json",
        "ranking_start": summary["started_at"],
    }
    return runner, settings, metadata


def config_for(runner, settings, task, out, cuda_batch_size):
    recorded = {field.name: settings[field.name] for field in fields(runner.SweepConfig)}
    recorded.update(task=task, output_dir=str(out), cuda_batch_size=cuda_batch_size)
    config = runner.SweepConfig(**recorded)
    runner.validate_config(config)
    return config


def reserve_memory(torch, config, max_gib, reserve_gib):
    device = torch.device(config.device)
    free, total = torch.cuda.mem_get_info(device)
    budget = min(int(max_gib * GIB), free - int(reserve_gib * GIB))
    if budget < 2 * GIB:
        raise RuntimeError(f"Only {free / GIB:.2f} GiB free on {device}. The desktop reserve is {reserve_gib:g} GiB.")
    torch.cuda.set_per_process_memory_fraction(budget / total, device)
    print(f"{device}: {free / GIB:.2f} GiB free of {total / GIB:.2f} GiB. "
          f"Torch allocator limited to {budget / GIB:.2f} GiB.", flush=True)
    return {"device": str(device), "free_bytes": free, "total_bytes": total, "torch_budget_bytes": budget}


def check_complete(archive_path, config, source_metadata):
    with ZipFile(archive_path) as archive:
        run = json.loads(archive.read("summary.json"))
        settings = json.loads(archive.read("settings.json"))
        launch = json.loads(archive.read("paper_launch.json"))
        if any(filename not in archive.namelist() for filename in RECORDS):
            raise ValueError(f"Missing native files in {archive_path}.")
    count = len(config.part1) * len(config.part2) + len(config.standalone)
    if run.get("task") != config.task or run.get("completed_entries") != count or run.get("error") or run.get("cancelled"):
        raise ValueError(f"Incomplete sweep in {archive_path}.")
    for field in fields(config):
        if field.name in {"output_dir", "cuda_batch_size"}:
            continue
        expected = getattr(config, field.name)
        actual = settings[field.name]
        if isinstance(expected, tuple):
            actual = tuple(actual)
        if actual != expected:
            raise ValueError(f"Settings differ for {field.name} in {archive_path}.")
    if launch["runner_sha256"] != source_metadata["runner_sha256"]:
        raise ValueError(f"Runner source differs in {archive_path}.")


def archive_native(run_dir, destination, metadata):
    temporary = destination.with_suffix(".partial")
    task_files = [filename for filename in RECORDS if (run_dir / filename).is_file()]
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for filename in task_files:
            archive.write(run_dir / filename, filename)
        archive.writestr("paper_launch.json", json.dumps(metadata, indent=2) + "\n")
    with ZipFile(temporary) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise IOError(f"Verification failed for {temporary}: {bad_member}")
    temporary.rename(destination)
    # Only remove the native duplicate files after the archive has passed CRC verification.
    for filename in task_files:
        (run_dir / filename).unlink()
    run_dir.rmdir()


def collect(runner, settings, metadata):
    """Publish a task-by-entry table for completed cohorts, with identical row identities."""
    sources = [("rrf-ltr", SOURCE)]
    for task in TASKS:
        path = OUTPUT / f"{task}.zip"
        if path.is_file():
            config = config_for(runner, settings, task, OUTPUT, settings["cuda_batch_size"])
            check_complete(path, config, metadata)
            sources.append((task, path))
    expected = {
        ("pair", f"{part1} × {part2}", part1, part2)
        for part1, part2 in product(settings["part1"], settings["part2"])
    }
    expected.update(("standalone", name, "", "") for name in settings["standalone"])
    table_rows = []
    for task, path in sources:
        with ZipFile(path) as archive, archive.open("results.csv") as raw:
            reader = csv.DictReader(TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            if tuple(reader.fieldnames) != runner.CSV_COLUMNS:
                raise ValueError(f"Unexpected output columns for {task}.")
            rows = list(reader)
        keys = [(row["entry_type"], row["name"], row["part1"], row["part2"]) for row in rows]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"{task} does not contain each roster entry exactly once.")
        if any(
            row["task"] != task
            or int(row["seeds_requested"]) != settings["seeds"]
            or int(row["seeds_finished"]) != settings["seeds"]
            or int(row["solved"]) > int(row["valid"])
            or sum(int(row[key]) for key in ("valid", "domain_failures", "nonfinite_failures")) != settings["seeds"]
            for row in rows
        ):
            raise ValueError(f"Inconsistent seed coverage or status counts for {task}.")
        table_rows.extend(sorted(rows, key=lambda row: int(row["entry_id"])))
        print(f"{task}: {len(rows):,} entries, {len(rows) * settings['seeds']:,} finished fits.", flush=True)

    pending = [task for task in TASKS if task not in dict(sources)]
    if pending:
        print(f"Pending classification sweeps: {', '.join(pending)}.", flush=True)
    temporary = TABLE.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, runner.CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
    temporary.replace(TABLE)
    print(f"Wrote {len(table_rows):,} rows to {TABLE}.", flush=True)


def run_task(runner, config, source_metadata, max_gib, reserve_gib):
    out = Path(config.output_dir)
    destination = out / f"{config.task}.zip"
    if destination.exists():
        check_complete(destination, config, source_metadata)
        print(f"{config.task}: {destination.name} already complete.", flush=True)
        return

    torch = runner.load_torch()
    torch.cuda.empty_cache()
    metadata = {**source_metadata, **reserve_memory(torch, config, max_gib, reserve_gib)}
    run_dir = None
    summary = None

    def progress(message):
        nonlocal run_dir
        if message["kind"] == "started":
            run_dir = Path(message["run_dir"])
        elif message["kind"] == "activity":
            print(f"{config.task} | {message['message']}", flush=True)

    try:
        summary = runner.run_sweep(config, progress, Event())
    finally:
        if run_dir is not None and run_dir.is_dir():
            finished = summary is not None and not summary.get("cancelled") and summary["completed_entries"] == summary["total"]
            if finished:
                archive_native(run_dir, destination, metadata)
                check_complete(destination, config, source_metadata)
            else:
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                failed = out / f"{config.task}-partial-{timestamp}.zip"
                archive_native(run_dir, failed, metadata)
                print(f"Incomplete task records preserved in {failed}.", flush=True)
    if summary is None or summary.get("cancelled") or summary["completed_entries"] != summary["total"]:
        raise SystemExit(130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=TASKS, help="Limit the sweep to selected tasks.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true", help="Check the archive and task configurations without using CUDA.")
    mode.add_argument("--collect", action="store_true", help="Rebuild the matrix from completed archives without using CUDA.")
    parser.add_argument("--cuda-batch-size", type=int, default=64, help="Maximum ordered pairs per GPU training batch.")
    parser.add_argument("--max-torch-gib", type=float, default=6, help="Cap PyTorch's GPU allocator in GiB.")
    parser.add_argument("--reserve-gib", type=float, default=4, help="Keep this amount of currently free VRAM outside the PyTorch allocator.")
    args = parser.parse_args()
    if not 2 <= args.max_torch_gib <= 8 or not 4 <= args.reserve_gib <= 32:
        parser.error("Use maximum PyTorch VRAM between 2 and 8 GiB and a desktop reserve between 4 and 32 GiB.")
    runner, settings, metadata = load_source()
    tasks = tuple(dict.fromkeys(args.task or TASKS))
    if args.collect:
        collect(runner, settings, metadata)
        return
    configs = [config_for(runner, settings, task, OUTPUT, args.cuda_batch_size) for task in tasks]
    if args.check_config:
        for config in configs:
            print(f"{config.task}: {len(config.part1)} x {len(config.part2)} pairs, "
                  f"{len(config.standalone)} standalone, {config.seeds} seeds, {config.steps} steps, "
                  f"LR {config.learning_rate}, batch {config.batch_size}, {config.dtype}, {config.initialization}")
        print(f"Source SHA256: {metadata['runner_sha256']}")
        return
    OUTPUT.mkdir(exist_ok=True)
    lock = OUTPUT / ".running"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(datetime.now(timezone.utc).isoformat() + "\n")
    try:
        for config in configs:
            run_task(runner, config, metadata, args.max_torch_gib, args.reserve_gib)
        collect(runner, settings, metadata)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
