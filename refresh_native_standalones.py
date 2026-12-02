"""Refresh standalone rows in completed cells using restored native family initialisers.

Preserves the earlier profile-forced standalone CSVs in
data/controlled-sweep/archive_profile_forced_standalones/ before patching the
completed .csv and .npz files in place, and updates design.json with the new
verified source hashes.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import activation_zoo_single_neuron as engine
import run_controlled_sweep as sweep

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "controlled-sweep"
ARCHIVE = OUT / "archive_profile_forced_standalones"


def patch_cell(stem: Path, task: str, dataset, entries, standalone_results: dict[int, dict], metrics: tuple[str, ...], seed_count: int):
    npz_path = stem.with_suffix(".npz")
    csv_path = stem.with_suffix(".csv")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    backup_csv = ARCHIVE / csv_path.name
    if not backup_csv.exists():
        shutil.copy2(csv_path, backup_csv)

    with np.load(npz_path, allow_pickle=False) as old:
        arrays = {k: old[k].copy() for k in old.files}

    for idx, res in standalone_results.items():
        arrays["status"][idx] = res["status"][0]
        arrays["steps"][idx] = res["steps"][0]
        for m in metrics:
            arrays[m][idx] = res[m][0]

    # Recompute CSV summary rows directly from patched arrays
    rows = []
    for position, entry in enumerate(entries):
        st = arrays["status"][position]
        valid = st == 0
        valid_count = int(valid.sum())
        if task == "rrf-ltr":
            threshold = dataset.metadata["baselines"]["Uniform RRF (equal)"]["mrr"]
            meets = arrays["mrr"][position] > threshold
        elif task == "four-point":
            meets = arrays["accuracy"][position] == 1.0
        else:
            meets = arrays["accuracy"][position] >= 0.95
        row = {
            "entry_id": position,
            "entry_type": engine.entry_group(entry)[0],
            "name": entry.name,
            "parameter_count": engine.entry_parameter_count(entry, dataset.input_dim, dataset.task),
            "attempted": seed_count,
            "valid": valid_count,
            "passed": int(np.count_nonzero(valid & meets)),
        }
        for key in metrics:
            vals = arrays[key][position][valid]
            row[f"mean_{key}"] = float(np.mean(vals)) if valid_count else ""
            row[f"std_{key}"] = float(np.std(vals)) if valid_count else ""
        rows.append(row)

    tmp_npz = npz_path.with_suffix(".tmp")
    with tmp_npz.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp_npz.replace(npz_path)
    sweep.write_csv(csv_path, rows)


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sweep.gpu_budget(torch, 0)
    device = "cuda:0"

    # Discover all completed cells grouped by (round_id, task, precision, seed_count)
    by_bucket: dict[tuple[int, str, str, int], list[Path]] = {}
    for round_id, task in enumerate(sweep.ROUNDS, 1):
        for precision in sweep.PRECISIONS:
            for profile in sweep.PROFILES:
                stem = OUT / f"round{round_id:02}_{task}_{profile}_{precision}"
                if stem.with_suffix(".npz").is_file() and stem.with_suffix(".csv").is_file() and not stem.with_suffix(".work.npy").exists():
                    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
                        n_seeds = int(z["seed_id"].shape[0])
                    by_bucket.setdefault((round_id, task, precision, n_seeds), []).append(stem)

    for (round_id, task, precision, n_seeds), stems in sorted(by_bucket.items()):
        t0 = time.perf_counter()
        dataset = sweep.prepare(task)
        entries, groups = sweep.groups_for(task)
        metrics = sweep.metric_names(task)
        cell = sweep.new_cell(dataset, "unit", precision, device)
        standalone_results: dict[int, dict] = {}
        for key, group in groups.items():
            if key[0] == "pair":
                continue
            ids, models = zip(*group)
            res = engine.run_batch(cell, models, range(n_seeds), score=True)
            for local_i, entry_id in enumerate(ids):
                standalone_results[entry_id] = {
                    k: v[local_i : local_i + 1]
                    for k, v in res.items()
                    if isinstance(v, np.ndarray) and v.ndim == 2
                }
        for stem in stems:
            patch_cell(stem, task, dataset, entries, standalone_results, metrics, n_seeds)
        print(
            f"Refreshed {len(standalone_results)} native standalones for round{round_id:02}_{task}_{precision} "
            f"({n_seeds} seeds) -> patched {len(stems)} profiles in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Update design.json to reflect restored native-init source hashes
    design_path = OUT / "design.json"
    design = sweep.experiment()
    design["native_standalone_init_restored"] = True
    sweep.replace_text(design_path, json.dumps(design, indent=2))
    print("Updated design.json with restored native standalone initialiser provenance.", flush=True)


if __name__ == "__main__":
    main()
