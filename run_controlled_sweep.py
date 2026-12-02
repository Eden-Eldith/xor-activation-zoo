"""Time or run the depth-controlled four-round activation experiment on CUDA."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import activation_zoo_single_neuron as engine


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RANKING = DATA / "ranking_inputs.npz"
OUTPUT = DATA / "controlled-sweep"
ROUNDS = ("four-point", "dense-xor", "checkerboard", "rrf-ltr")
PROFILES = ("unit", "positive-wide", "signed")
PRECISIONS = ("float32", "float64")
SEEDS = 3000
LTR_FP64_SEEDS = 300
STEPS = 3500
LR = 0.02
BATCH_SIZE = 256
DEFAULT_PAIRS_PER_BATCH = 58
TUNING_WIDTHS = (29, 58, 116)
PACKING_METHOD = "fused-rows-v1"
MIB = 1024**2
DESKTOP_RESERVE = int(2.5 * 1024)
PENDING = 255
METRICS = ("accuracy", "loss")
RANK_METRICS = ("mrr", "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10")


def seeds_for_cell(task, precision, override=None):
    if override is not None:
        return int(override)
    if precision == "float64" and task == "rrf-ltr":
        return LTR_FP64_SEEDS
    return SEEDS


def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def experiment():
    return {
        "rounds": list(ROUNDS),
        "profiles": list(PROFILES),
        "precisions": list(PRECISIONS),
        "seeds": SEEDS,
        "steps": STEPS,
        "learning_rate": LR,
        "minibatch": BATCH_SIZE,
        "sources": {
            name: source_digest(HERE / name)
            for name in (
                "activation_zoo_single_neuron.py",
                "fused_pair_cuda.py",
                "bio_single_units.py",
                "run_controlled_sweep.py",
            )
        },
        "ranking_input_sha256": source_digest(RANKING),
    }


def replace_text(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@contextmanager
def exclusive_run(directory):
    """Use an OS lock that is released if the launcher exits or is interrupted."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".gpu.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def gpu_budget(torch, index):
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise RuntimeError("nvidia-smi is required to size the sweep against actual free VRAM.")
    command = [executable, f"--id={index}", "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(
        [*command, "--query-gpu=memory.total,memory.free,name"], text=True
    ).strip()
    total, free, name = (field.strip() for field in gpu.split(",", maxsplit=2))
    jobs = subprocess.check_output(
        [*command, "--query-compute-apps=pid"], text=True
    ).splitlines()
    other = [line.strip() for line in jobs if line.strip().isdigit() and int(line.strip()) != os.getpid()]
    if other:
        raise RuntimeError(f"GPU {index} already has a compute process: {', '.join(other)}.")
    total_mib, free_mib = int(total), int(free)
    usable = min(free_mib - 512, total_mib - DESKTOP_RESERVE)
    if usable <= 1024:
        raise RuntimeError(f"Only {free_mib:,} MiB free on {name}.")
    props = torch.cuda.get_device_properties(index)
    torch.cuda.set_per_process_memory_fraction(usable * MIB / props.total_memory, index)
    print(f"{name}: {free_mib:,}/{total_mib:,} MiB free, {usable:,} MiB measured allocator budget.", flush=True)
    return name, usable * MIB


_JACOBI_NAMES = frozenset((
    "Jacobi sn (m=0.90)",
    "Jacobi sn (m=0.99)",
    "Jacobi sn norm (m=0.90)",
    "Jacobi sn norm (m=0.99)",
))


def groups_for(task):
    """Group packable entries: non-Jacobi pairs, Jacobi pairs, and standalone families."""
    groups = defaultdict(list)
    entries = list(engine.catalogue(task))
    for index, entry in enumerate(entries):
        if isinstance(entry, engine.PairEntry):
            has_jac = entry.part1 in _JACOBI_NAMES or entry.part2 in _JACOBI_NAMES
            groups[("pair", "jacobi" if has_jac else "fast")].append((index, entry))
        else:
            groups[engine.entry_group(entry)].append((index, entry))
    return entries, groups


def prepare(task):
    return engine.prepare_dataset(task, ranking_inputs_path=RANKING)


def new_cell(dataset, profile, precision, device):
    return engine.PreparedCell(
        dataset, steps=STEPS, batch_size=BATCH_SIZE, learning_rate=LR,
        device=device, dtype=precision, initialization=profile, cuda_graphs=True,
    )


def is_oom(torch, exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError)
        and any(fragment in str(exc).lower() for fragment in ("out of memory", "cublas_status_alloc_failed"))
    )


def try_batch(torch, cell, entries, seeds, *, profile_steps=None, score=True):
    """Return None on CUDA OOM so the caller can retry a smaller rectangle."""
    try:
        return engine.run_batch(cell, entries, seeds, profile_steps=profile_steps, score=score)
    except RuntimeError as exc:
        if not is_oom(torch, exc):
            raise
    # The traceback no longer owns the failed allocation here.
    torch.cuda.empty_cache()
    return None


def packing_key(task, precision):
    return f"{task}/{precision}"


def probe(torch, device, gpu_name, probe_steps, design, tasks, precisions):
    """Measure different tilings of the same pairs with the full seed cohort."""
    path = OUTPUT / "packing.json"
    previous = read_packing(design, gpu_name)
    widths = dict(previous.get("pair_widths", {}))
    updated = {packing_key(task, precision) for task in tasks for precision in precisions}
    for key in updated:
        widths.pop(key, None)
    rows = [
        row for row in previous.get("trials", ())
        if packing_key(row["task"], row["dtype"]) not in updated
    ]
    seed_ids = range(SEEDS)
    for task in tasks:
        dataset = prepare(task)
        _, groups = groups_for(task)
        pairs = next(group for key, group in groups.items() if key[0] == "pair")
        cohort_size = min(max(TUNING_WIDTHS), len(pairs))
        row_width = len(engine.ACTIVATIONS)
        centre = (min(len(pairs) // 2, len(pairs) - cohort_size) // row_width) * row_width
        cohorts = tuple(dict.fromkeys((0, centre)))
        for precision in precisions:
            cell = new_cell(dataset, "unit", precision, device)
            results = []
            scored = []
            for width in dict.fromkeys(min(candidate, cohort_size) for candidate in TUNING_WIDTHS):
                tiles = []
                partitions = (
                    (cohort_start, start, min(start + width, cohort_start + cohort_size))
                    for cohort_start in cohorts
                    for start in range(cohort_start, cohort_start + cohort_size, width)
                )
                for cohort_start, start, stop in partitions:
                    entries = [entry for _, entry in pairs[start:stop]]
                    began = time.perf_counter()
                    result = try_batch(torch, cell, entries, seed_ids, profile_steps=probe_steps, score=False)
                    wall = time.perf_counter() - began
                    rate = None
                    if result and result["replay_seconds"] > 0 and result["replay_steps"] > 0:
                        rate = len(entries) * SEEDS * result["replay_steps"] / result["replay_seconds"]
                    row = {
                        "task": task,
                        "dtype": precision,
                        "initialization": "unit",
                        "requested_pairs_per_batch": width,
                        "pairs_per_batch": len(entries),
                        "cohort_first_entry": cohort_start,
                        "cohort_last_entry": cohort_start + cohort_size - 1,
                        "first_entry": start,
                        "last_entry": start + len(entries) - 1,
                        "seeds": SEEDS,
                        "probe_steps": probe_steps,
                        "status": "ok" if result is not None else "oom",
                        "execution": result["execution"] if result else "",
                        "setup_seconds": result["setup_seconds"] if result else None,
                        "replay_seconds": result["replay_seconds"] if result else None,
                        "replay_steps": result["replay_steps"] if result else None,
                        "fit_updates_per_second": rate,
                        "wall_seconds": wall,
                        "peak_mib": result["peak_memory_bytes"] / MIB if result else None,
                    }
                    tiles.append(row)
                    label = (f"{task} {precision} | width {width}, tile {len(entries)} pairs × "
                             f"{SEEDS:,} seeds | entries {start}–{stop - 1}")
                    speed = f"{rate:,.0f} fit-updates/s" if rate is not None else row["status"]
                    print(f"{label} | {speed} | {wall:.2f}s", flush=True)
                results.extend(tiles)
                if all(row["fit_updates_per_second"] is not None for row in tiles):
                    updates = sum(row["replay_steps"] * row["pairs_per_batch"] * SEEDS for row in tiles)
                    seconds = sum(row["replay_seconds"] for row in tiles)
                    graphs = all(row["execution"] == "cuda_graph" for row in tiles)
                    scored.append((graphs, updates / seconds, width))
            rows.extend(results)
            if scored:
                _, _, width = max(scored)
                widths[packing_key(task, precision)] = width
                print(f"{task} {precision} | selected {width} pairs per batch", flush=True)
            write_csv(OUTPUT / "packing.csv", rows)
            replace_text(path, json.dumps({
                "design": design, "gpu": gpu_name, "packing_method": PACKING_METHOD,
                "pair_widths": widths, "trials": rows,
            }, indent=2))


def metric_names(task):
    return METRICS + (RANK_METRICS if task == "rrf-ltr" else ())


def work_store(path, size, metrics, seed_count=SEEDS):
    layout = np.dtype([("status", "u1"), ("steps", "<u2"), *[(key, "<f8") for key in metrics]])
    shape = (size, seed_count)
    if path.exists():
        slots = np.lib.format.open_memmap(path, mode="r+")
        if slots.shape != shape or slots.dtype != layout:
            raise ValueError(f"Unexpected work array shape or fields: {path}")
        return slots
    path_tmp = path.with_suffix(".tmp")
    slots = np.lib.format.open_memmap(path_tmp, mode="w+", dtype=layout, shape=shape)
    slots["status"] = PENDING
    slots.flush()
    if getattr(slots, "_mmap", None) is not None:
        slots._mmap.close()
    del slots
    path_tmp.replace(path)
    return np.lib.format.open_memmap(path, mode="r+")


def run_rectangle(torch, cell, slots, entries, seed_start, seed_stop, metrics, seed_total=SEEDS):
    ids, models = zip(*entries)
    selection = np.ix_(ids, range(seed_start, seed_stop))
    pending = slots["status"][selection] == PENDING
    if not pending.any():
        return None
    result = try_batch(torch, cell, models, range(seed_start, seed_stop))
    if result is None:
        if len(models) > 1:
            at = len(models) // 2
            left = run_rectangle(torch, cell, slots, entries[:at], seed_start, seed_stop, metrics, seed_total)
            right = run_rectangle(torch, cell, slots, entries[at:], seed_start, seed_stop, metrics, seed_total)
            return min(value for value in (left, right, at) if value is not None)
        elif seed_stop - seed_start > 1:
            at = (seed_stop + seed_start) // 2
            if seed_start == 0 and seed_stop == seed_total:
                print(f"CUDA split the seed cohort for {models[0].name} after a single-pair OOM.", flush=True)
            run_rectangle(torch, cell, slots, entries, seed_start, at, metrics, seed_total)
            run_rectangle(torch, cell, slots, entries, at, seed_stop, metrics, seed_total)
            return 1
        else:
            raise RuntimeError(f"CUDA OOM for one fit, {models[0].name} seed {seed_start}.")
    status = np.asarray(result["status"], dtype="u1")
    if status.shape != (len(ids), seed_stop - seed_start) or np.any(status == PENDING):
        raise ValueError("The native runner returned an invalid seed tile.")
    slots["steps"][selection] = np.where(pending, result["steps"], slots["steps"][selection])
    for field in metrics:
        values = np.where(status == 0, result[field], np.nan)
        slots[field][selection] = np.where(pending, values, slots[field][selection])
    slots.flush()
    slots["status"][selection] = np.where(pending, status, slots["status"][selection])
    slots.flush()
    return None


def count_parameters(entry, dataset):
    return engine.entry_parameter_count(entry, dataset.input_dim, dataset.task)


def summarize(task, dataset, entries, slots, metrics, seed_count=SEEDS):
    rows = []
    for position, entry in enumerate(entries):
        record = slots[position]
        valid = record["status"] == 0
        valid_count = int(valid.sum())
        if task == "rrf-ltr":
            threshold = dataset.metadata["baselines"]["Uniform RRF (equal)"]["mrr"]
            meets = record["mrr"] > threshold
        elif task == "four-point":
            meets = record["accuracy"] == 1.0
        else:
            meets = record["accuracy"] >= 0.95
        row = {
            "entry_id": position,
            "entry_type": engine.entry_group(entry)[0],
            "name": entry.name,
            "parameter_count": count_parameters(entry, dataset),
            "attempted": seed_count,
            "valid": valid_count,
            "passed": int(np.count_nonzero(valid & meets)),
        }
        for key in metrics:
            values = record[key][valid]
            row[f"mean_{key}"] = float(np.mean(values)) if valid_count else ""
            row[f"std_{key}"] = float(np.std(values)) if valid_count else ""
        rows.append(row)
    return rows


def persist_cell(stem, task, dataset, entries, slots, metrics, seed_count=SEEDS):
    rows = summarize(task, dataset, entries, slots, metrics, seed_count)
    arrays = {
        "entry_name": np.array([entry.name for entry in entries]),
        "parameter_count": np.array([row["parameter_count"] for row in rows], dtype=np.uint16),
        "seed_id": np.arange(seed_count, dtype=np.uint16),
    }
    arrays.update({name: slots[name] for name in ("status", "steps", *metrics)})
    target = stem.with_suffix(".npz")
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(target)
    write_csv(stem.with_suffix(".csv"), rows)


def calibration_design(design):
    # Launcher and mathematically-verified CUDA kernel layout updates do not
    # invalidate completed cells; scientific model definitions stay hashed.
    ignored = {Path(__file__).name, "fused_pair_cuda.py"}
    sources = {
        name: digest
        for name, digest in design["sources"].items()
        if name not in ignored
    }
    return {**design, "sources": sources}


def read_packing(design, gpu_name=None):
    path = OUTPUT / "packing.json"
    if not path.is_file():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        widths = report["pair_widths"]
        if (report.get("packing_method") == PACKING_METHOD
                and calibration_design(report["design"]) == calibration_design(design)
                and (gpu_name is None or gpu_name == report.get("gpu"))
                and all(type(width) is int and width > 0 for width in widths.values())):
            return report
    except (OSError, AttributeError, TypeError, KeyError, ValueError):
        return {}
    return {}


def run_sweep(
    torch,
    device,
    design,
    *,
    pairs_per_batch=None,
    gpu_name=None,
    selected_rounds=None,
    selected_profiles=None,
    selected_precisions=None,
    seed_override=None,
    only="all",
):
    tuned = read_packing(design, gpu_name).get("pair_widths", {})
    design_path = OUTPUT / "design.json"
    if design_path.exists():
        saved = json.loads(design_path.read_text(encoding="utf-8"))
        if calibration_design(saved) != calibration_design(design):
            raise ValueError("Existing run data belongs to another model source or configuration.")
    else:
        replace_text(design_path, json.dumps(design, indent=2))
    datasets = {}
    standalone_cache = {}
    log_path = OUTPUT / "run.log"
    round_filter = set(selected_rounds) if selected_rounds else set(ROUNDS)
    profile_filter = set(selected_profiles) if selected_profiles else set(PROFILES)
    precision_filter = set(selected_precisions) if selected_precisions else set(PRECISIONS)
    cells = [
        (round_id, task, profile, precision)
        for precision in PRECISIONS
        for round_id, task in enumerate(ROUNDS, 1)
        for profile in PROFILES
        if task in round_filter and profile in profile_filter and precision in precision_filter
    ]
    for round_id, task, profile, precision in cells:
        stem = OUTPUT / f"round{round_id:02}_{task}_{profile}_{precision}"
        work = stem.with_suffix(".work.npy")
        if stem.with_suffix(".npz").is_file() and stem.with_suffix(".csv").is_file() and not work.exists():
            print(f"{stem.name} | already complete, skipping", flush=True)
            continue
        seed_count = seeds_for_cell(task, precision, seed_override)
        if task not in datasets:
            datasets = {task: prepare(task)}
        dataset = datasets[task]
        entries, groups = groups_for(task)
        metrics = metric_names(task)
        slots = work_store(work, len(entries), metrics, seed_count)
        cell = new_cell(dataset, profile, precision, device)
        initial_width = pairs_per_batch or tuned.get(packing_key(task, precision), DEFAULT_PAIRS_PER_BATCH)
        note = f"{stem.name} | mode={only} | start at {initial_width} pairs × {seed_count:,} seeds"
        print(note, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(note + "\n")
        start = time.perf_counter()
        total_entries = len(entries)
        done_entries = 0
        st_cache_key = (task, precision, seed_count)
        for key, group in groups.items():
            is_pair = key[0] == "pair"
            if (only == "pairs" and not is_pair) or (only == "standalones" and is_pair):
                continue
            if not is_pair and st_cache_key in standalone_cache and key in standalone_cache[st_cache_key]:
                cached = standalone_cache[st_cache_key][key]
                ids = [idx for idx, _ in group]
                slots["steps"][ids] = cached["steps"]
                for field in metrics:
                    slots[field][ids] = cached[field]
                slots["status"][ids] = cached["status"]
                slots.flush()
                done_entries += len(group)
                continue
            width = initial_width if is_pair else len(group)
            at = 0
            while at < len(group):
                chunk = group[at : at + width]
                reduced = run_rectangle(torch, cell, slots, chunk, 0, seed_count, metrics, seed_count)
                if reduced is not None and reduced < width:
                    width = reduced
                    print(f"{stem.name} | CUDA batch width reduced to {width} entries", flush=True)
                done_entries += len(chunk)
                elapsed = time.perf_counter() - start
                eta = elapsed * (total_entries - done_entries) / max(1, done_entries)
                label = (
                    f"{stem.name} | {key} entries {chunk[0][0]}–{chunk[-1][0]} "
                    f"({done_entries}/{total_entries}) | {elapsed:.1f}s elapsed | ETA {eta/60:.1f}m"
                )
                print(label, flush=True)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(label + "\n")
                at += len(chunk)
            if not is_pair:
                ids = [idx for idx, _ in group]
                standalone_cache.setdefault(st_cache_key, {})[key] = {
                    "status": slots["status"][ids].copy(),
                    "steps": slots["steps"][ids].copy(),
                    **{field: slots[field][ids].copy() for field in metrics},
                }
        if not np.any(slots["status"] == PENDING):
            persist_cell(stem, task, dataset, entries, slots, metrics, seed_count)
            if getattr(slots, "_mmap", None) is not None:
                slots._mmap.close()
            del slots
            work.unlink()
            finished_msg = f"{stem.name} | DONE ({seed_count:,} seeds) in {(time.perf_counter() - start)/60:.2f}m"
            print(finished_msg, flush=True)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(finished_msg + "\n")
        elif only == "all":
            raise RuntimeError(f"Incomplete seed records: {stem.name}")
        else:
            if getattr(slots, "_mmap", None) is not None:
                slots._mmap.close()
            del slots
            finished_msg = f"{stem.name} | finished {only} batch ({seed_count:,} seeds) in {(time.perf_counter() - start)/60:.2f}m"
            print(finished_msg, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "probe", "run"))
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--pairs-per-batch", type=int, help="Override the measured pair width for a run")
    parser.add_argument("--probe-steps", type=int, default=16, help="timed updates per GPU probe tile")
    parser.add_argument("--probe-task", action="append", choices=ROUNDS, help="Task to tune (repeatable)")
    parser.add_argument("--probe-dtype", action="append", choices=PRECISIONS, help="Precision to tune (repeatable)")
    parser.add_argument("--round", dest="rounds", action="append", choices=ROUNDS, help="Filter run to specific round(s)")
    parser.add_argument("--profile", dest="profiles", action="append", choices=PROFILES, help="Filter run to specific profile(s)")
    parser.add_argument("--precision", dest="precisions", action="append", choices=PRECISIONS, help="Filter run to specific precision(s)")
    parser.add_argument("--seeds", type=int, help="Override per-cell seed count")
    parser.add_argument("--only", choices=("all", "pairs", "standalones"), default="all", help="Run pairs only, standalones only, or both")
    args = parser.parse_args()
    if args.pairs_per_batch is not None and args.pairs_per_batch < 1:
        parser.error("--pairs-per-batch must be positive.")
    config = experiment()
    if args.action == "plan":
        measured = read_packing(config).get("pair_widths", {})
        config["entries_by_round"] = {task: len(engine.catalogue(task)) for task in ROUNDS}
        config["seeds_by_cell"] = {
            f"{task}/{precision}": seeds_for_cell(task, precision, args.seeds)
            for task in ROUNDS for precision in PRECISIONS
        }
        config["default_pairs_per_batch"] = DEFAULT_PAIRS_PER_BATCH
        config["measured_pair_widths"] = measured
        print(json.dumps(config, indent=2))
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA.")
    if args.probe_steps < 4 or args.probe_steps > STEPS:
        parser.error("--probe-steps must be from 4 through 3500.")
    with exclusive_run(OUTPUT):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu_name, _ = gpu_budget(torch, args.device)
        device = f"cuda:{args.device}"
        if args.action == "probe":
            probe(
                torch, device, gpu_name, args.probe_steps, config,
                tuple(dict.fromkeys(args.probe_task or ROUNDS)),
                tuple(dict.fromkeys(args.probe_dtype or PRECISIONS)),
            )
        else:
            run_sweep(
                torch, device, config,
                pairs_per_batch=args.pairs_per_batch, gpu_name=gpu_name,
                selected_rounds=args.rounds,
                selected_profiles=args.profiles,
                selected_precisions=args.precisions,
                seed_override=args.seeds,
                only=args.only,
            )


if __name__ == "__main__":
    main()
