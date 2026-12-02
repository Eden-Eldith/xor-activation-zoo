#!/usr/bin/env python3
"""Rebuild the paper's trial tables and protocol record from the source archive."""

import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
DZ = PurePosixPath("dzhanibekov_xor_experiment")
PHASE = PurePosixPath("three_phase_xor_test")
RUNNER = PurePosixPath("activation_experiment_runner")
LEGACY_STEM = "dzhanibekov-xor-original-archived@19-11-2026-19-13-PM"
LEGACY_RAR = DZ / (LEGACY_STEM + ".rar")
LEGACY_FOLDER = PurePosixPath(LEGACY_STEM) / "original"
LEGACY_FILES = (
    "results_1000_fp64.json",
    "all_seeds_1000_fp64.csv",
    "dzhanibekov_xor.py",
    "dzhanibekov_exact_xor.py",
    "dzhanibekov_xor_README.md",
)
LEGACY_ALIASES = {
    "results_1000_fp64.json": "dzhanibekov_xor_results/results.json",
    "all_seeds_1000_fp64.csv": "dzhanibekov_xor_results/all_seeds.csv",
    "dzhanibekov_xor.py": "dzhanibekov_xor_original_20261119.py",
}
DECOUPLED = {
    "decoupled_1000_seed": DZ / "dzhanibekov_decoupled_results",
    "decoupled_5_seed_pilot": DZ / "results",
}
TASKS = ("dense-xor", "checkerboard")
METHODS = (
    "single_wiggle",
    "shared_mix_natural",
    "independent_sines",
    "independent_mix_normalised",
    "independent_mix_natural",
    "independent_elliptic_m090",
    "independent_elliptic_m099",
)
ASSESSMENTS = (
    ("independent_mix_natural", "shared_mix_natural"),
    ("independent_mix_normalised", "independent_mix_natural"),
)
DECOUPLED_FIELDS = ("protocol", "task", "method", "seed", "test_accuracy", "test_bce")
PHASE_FIELDS = (
    "protocol", "task", "method", "seed", "parameters", "training_accuracy",
    "validation_accuracy", "validation_bce", "mean_absolute_logit",
)
INPUT_FIELDS = ("dataset", "split", "index", "x1", "x2", "xor_label", "checkerboard_label")
SOURCE_FILES = (
    DZ / "README.md",
    DZ / "dzhanibekov_xor_decoupled.py",
    DZ / "dzhanibekov_xor.py",
    DZ / "dzhanibekov_decoupled_release_run.log",
    *(
        directory / name
        for directory in DECOUPLED.values()
        for name in ("summary.json", "exact_checkerboard_construction.json")
    ),
    *(
        directory / task / name
        for directory in DECOUPLED.values()
        for task in TASKS
        for name in ("all_seeds.csv", "results.json")
    ),
    PHASE / "three_phase_xor_experiment.py",
    PHASE / "three_phase_xor_results.json",
    PHASE / "three_phase_ablation.py",
    PHASE / "three_phase_ablation_results.json",
    RUNNER / "activation_experiment_runner.py",
    RUNNER / "logs" / "activation_experiments_2026-11-23_06-27-03-646740+0000.log",
    RUNNER / "logs" / "activation_experiments_2026-11-24_21-36-05-017949+0000.log",
    PurePosixPath("bio_inspired_neurons.py"),
    PurePosixPath("bio_inspired_neurons2.py"),
    PurePosixPath("test_xor_simple.py"),
    PurePosixPath("WiggleGpt_Trainlog_Architecture_test.md"),
    PurePosixPath("WiggleGpt_Trainlog_Architecture_test_short.md"),
)


def read_json(archive, path):
    return json.loads(archive.read(path.as_posix()))


def read_csv(archive, path):
    with archive.open(path.as_posix()) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def correct_count(accuracy, test_points):
    value = accuracy * test_points
    count = round(value)
    require(0 <= count <= test_points and math.isclose(value, count, rel_tol=0, abs_tol=1e-8),
            f"Accuracy {accuracy} cannot describe an integer count out of {test_points}")
    return count


def summarise_method(accuracies, bces, test_points):
    counts = [correct_count(accuracy, test_points) for accuracy in accuracies]
    return {
        "seeds": len(counts),
        "accuracy_mean": statistics.mean(accuracies),
        "accuracy_population_sd": statistics.pstdev(accuracies),
        "accuracy_median": statistics.median(accuracies),
        "accuracy_min": min(accuracies),
        "accuracy_max": max(accuracies),
        "seeds_at_least_95_percent": sum(100 * count >= 95 * test_points for count in counts),
        "bce_mean": statistics.mean(bces),
    }


def compare_methods(accuracies, test_points):
    paired = []
    for left, right in ASSESSMENTS:
        deltas = [
            correct_count(a, test_points) - correct_count(b, test_points)
            for a, b in zip(accuracies[left], accuracies[right], strict=True)
        ]
        paired.append({
            "method": left,
            "reference": right,
            "mean_difference_pp": 100 * statistics.mean(deltas) / test_points,
            "median_difference_pp": 100 * statistics.median(deltas) / test_points,
            "wins": sum(delta > 0 for delta in deltas),
            "ties": deltas.count(0),
            "losses": sum(delta < 0 for delta in deltas),
        })
    return paired


def prepare_decoupled(archive):
    all_rows = []
    protocols = {}
    exact_construction = None
    for protocol, directory in DECOUPLED.items():
        summary = read_json(archive, directory / "summary.json")
        exact = read_json(archive, directory / "exact_checkerboard_construction.json")
        require(exact == summary["exact_construction"], f"Exact construction disagreement in {directory}")
        if exact_construction is None:
            exact_construction = exact
        else:
            require(exact == exact_construction, "Exact construction changed between protocols")

        require(tuple(task["task"] for task in summary["tasks"]) == TASKS,
                f"Unexpected task list in {directory}")
        protocols[protocol] = {}
        for task_report in summary["tasks"]:
            task = task_report["task"]
            task_dir = directory / task
            require(task_report == read_json(archive, task_dir / "results.json"),
                    f"Task report disagreement in {task_dir}")
            rows = read_csv(archive, task_dir / "all_seeds.csv")
            expected_seeds = set(range(task_report["setup"]["seeds"]))
            test_points = task_report["setup"]["test_points"]
            records = {(row["method"], int(row["seed"])): row for row in rows}
            expected_keys = {(method, seed) for method in METHODS for seed in expected_seeds}
            require(len(records) == len(rows) and records.keys() == expected_keys,
                    f"Missing or duplicate CSV trial in {task_dir}")
            require(tuple(method["method"] for method in task_report["results"]) == METHODS,
                    f"Unexpected method list in {task_dir}")

            accuracies = {}
            methods = {}
            for report in task_report["results"]:
                method = report["method"]
                filtered = [records[method, seed] for seed in sorted(expected_seeds)]
                require(all(row["task"] == task for row in filtered), f"Wrong task label in {task_dir}")
                accuracy = [float(row["test_accuracy"]) for row in filtered]
                bce = [float(row["test_bce"]) for row in filtered]
                require(accuracy == report["accuracy_by_seed"] and bce == report["bce_by_seed"],
                        f"Per-seed CSV and JSON disagreement in {task_dir}, {method}")
                method_summary = summarise_method(accuracy, bce, test_points)
                checks = (("accuracy_mean", "accuracy_mean"),
                          ("accuracy_std", "accuracy_population_sd"), ("bce_mean", "bce_mean"))
                require(all(math.isclose(report[source], method_summary[metric], abs_tol=1e-12)
                            for source, metric in checks), f"Summary disagreement in {task_dir}, {method}")
                accuracies[method] = accuracy
                methods[method] = {
                    **{key: report[key] for key in ("mode", "m", "period_normalised", "effective_parameters")},
                    **method_summary,
                }
                all_rows.extend({"protocol": protocol, **row} for row in filtered)

            protocols[protocol][task] = {
                "definition": task_report["definition"],
                "setup": task_report["setup"],
                "runtime_seconds_reported": task_report["runtime_seconds"],
                "methods": methods,
                "paired_accuracy": compare_methods(accuracies, test_points),
            }
    return all_rows, protocols, exact_construction


def prepare_three_phase(archive):
    main = read_json(archive, PHASE / "three_phase_xor_results.json")
    ablation = read_json(archive, PHASE / "three_phase_ablation_results.json")
    seeds = main["settings"]["seeds"]
    rows = []
    for task, methods in main["tasks"].items():
        for method, report in methods.items():
            trials = report["runs"]
            require({trial["seed"] for trial in trials} == set(range(seeds)) and len(trials) == seeds,
                    f"Missing or duplicate three-phase seed for {task}, {method}")
            require(math.isclose(statistics.mean(row["val_acc"] for row in trials), report["mean_val_accuracy"]),
                    f"Three-phase mean disagreement for {task}, {method}")
            for trial in trials:
                rows.append({
                    "protocol": "three_phase_5_seed", "task": task, "method": method, "seed": trial["seed"],
                    "parameters": main["parameter_counts"][method], "training_accuracy": trial["train_acc"],
                    "validation_accuracy": trial["val_acc"], "validation_bce": trial["val_bce"],
                    "mean_absolute_logit": trial["mean_abs_logit"],
                })
    for method, report in ablation.items():
        for task in main["tasks"]:
            accuracies = report[task]["per_seed"]
            require(len(accuracies) == 5 and math.isclose(statistics.mean(accuracies), report[task]["mean_accuracy"]),
                    f"Three-phase ablation mean disagreement for {task}, {method}")
            for seed, accuracy in enumerate(accuracies):
                rows.append({
                    "protocol": "three_phase_5_seed_ablation", "task": task, "method": method,
                    "seed": seed, "parameters": report["parameters"], "validation_accuracy": accuracy,
                })
    return rows, main["settings"], main["raw_wave_cancellation"]


def prepare_legacy_four_point(archive):
    directory = DZ / LEGACY_FOLDER
    summary = read_json(archive, directory / "results_1000_fp64.json")
    rows = read_csv(archive, directory / "all_seeds_1000_fp64.csv")
    setup = summary["setup"]
    seeds = set(range(setup["seeds"]))
    methods = {report["method"]: report for report in summary["results"]}
    keys = {(row["method"], int(row["seed"])) for row in rows}
    require(len(keys) == len(rows) and keys == {(method, seed) for method in methods for seed in seeds},
            "Missing or duplicate historical four-point trial")
    for method, report in methods.items():
        outcomes = [row for row in rows if row["method"] == method]
        losses = []
        solves = 0
        for row in outcomes:
            predictions = [float(row[f"p_{index}"]) > 0.5 for index in range(4)]
            accuracy = sum(predicted == target for predicted, target in zip(predictions, setup["targets"])) / 4
            require(accuracy == float(row["accuracy"]) and str(accuracy == 1) == row["solved"],
                    f"Historical four-point prediction disagreement for {method}, seed {row['seed']}")
            solves += accuracy == 1
            losses.append(float(row["loss"]))
        require(solves == report["solves"] and statistics.median(losses) == report["median_loss"],
                f"Historical four-point summary disagreement for {method}")
    return {
        "archive_origin": LEGACY_RAR.as_posix(),
        "original_members": [str(LEGACY_FOLDER / name) for name in LEGACY_FILES],
        "verified_byte_identical_aliases": LEGACY_ALIASES,
        "source_path_in_zip": directory.as_posix(),
        "setup": setup,
        "optimizer": "Adam",
        "score_rule": "Fit and score on the same four {0,1}² points. Class 1 iff probability > 0.5.",
        "period_mode": "Period-normalised Jacobi waveforms",
        "seed_rows": len(rows),
        "methods": {name: {key: report[key] for key in ("m", "gate", "solves", "median_loss")}
                    for name, report in methods.items()},
    }


def prepare_inputs(protocols):
    rows = []

    def add_points(dataset, split, coordinates, xor_labels=None, checkerboard_labels=None):
        for index, (x1, x2) in enumerate(coordinates):
            row = {"dataset": dataset, "split": split, "index": index, "x1": float(x1), "x2": float(x2)}
            if xor_labels is not None:
                row["xor_label"] = int(xor_labels[index])
            if checkerboard_labels is not None:
                row["checkerboard_label"] = int(checkerboard_labels[index])
            rows.append(row)

    add_points("truth_table_01", "train_and_evaluation",
               ((0, 0), (0, 1), (1, 0), (1, 1)), xor_labels=(0, 1, 1, 0))
    add_points("three_phase_truth_table_pm1", "train_and_evaluation",
               ((-1, -1), (-1, 1), (1, -1), (1, 1)), xor_labels=(0, 1, 1, 0))

    counts = {(task["setup"]["train_points"], task["setup"]["test_points"])
              for tasks in protocols.values() for task in tasks.values()}
    require(len(counts) == 1, "Decoupled archives do not describe one shared coordinate set")
    train_points, test_points = counts.pop()
    rng = np.random.default_rng(110514)
    for split, count in (("train", train_points), ("test", test_points)):
        points = rng.uniform(-1, 1, (count, 2))
        xor = points[:, 0] * points[:, 1] < 0
        cells = np.floor((points + 1) * 2).astype(np.int64).clip(0, 3)
        parity = (cells[:, 0] + cells[:, 1]) % 2
        add_points("decoupled_continuous", split, points, xor_labels=xor, checkerboard_labels=parity)

    rng = np.random.default_rng(1111)
    for split, count in (("train", 2000), ("validation", 10000)):
        points = rng.uniform(-1.2, 1.2, (count, 2)).astype(np.float32)
        xor = points[:, 0] * points[:, 1] < 0
        add_points("three_phase_dense_xor", split, points, xor_labels=xor)

    rng = np.random.default_rng(1111)
    for split, count in (("train", 3000), ("validation", 12000)):
        points = rng.uniform(-2, 2, (count, 2)).astype(np.float32)
        parity = np.sin(math.pi * points[:, 0]) * np.sin(math.pi * points[:, 1]) < 0
        add_points("three_phase_checkerboard", split, points, checkerboard_labels=parity)
    return rows


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with ZipFile(DATA / "source_records.zip") as archive:
        require(len(set(archive.namelist())) == len(archive.namelist()), "Duplicate archive member")
        decoupled, protocols, exact = prepare_decoupled(archive)
        phase, phase_settings, cancellation = prepare_three_phase(archive)
        legacy = prepare_legacy_four_point(archive)
        sources = (*SOURCE_FILES, *(DZ / LEGACY_FOLDER / name for name in LEGACY_FILES))
        hashes = {path.as_posix(): hashlib.sha256(archive.read(path.as_posix())).hexdigest()
                  for path in sources}
    input_rows = prepare_inputs(protocols)

    metadata = {
        "source_archive": "source_records.zip",
        "source_sha256": hashes,
        "legacy_four_point_jacobi": legacy,
        "decoupled": {
            "optimizer": "Adam",
            "loss": "Binary cross-entropy with logits, averaged over examples within each fit",
            "score_rule": "Class 1 iff logit > 0. Test metrics use the final update.",
            "data": {
                "distribution": "Uniform on [-1,1]^2",
                "rng": "numpy.random.default_rng(110514)",
                "draw_order": "Restart for each task. Draw training coordinates first and test coordinates second.",
                "notes": "The two tasks use the same coordinates and different labels. The main protocol preserves the FP64 draws; the pilot casts them to FP32.",
            },
            "initialization": "numpy.random.default_rng(20261114); copy each generated seed vector across methods",
            "minibatches": "torch.manual_seed(20261114); sample with replacement on the training device, using each batch for all methods and seeds",
            "protocols": protocols,
            "csv_columns": DECOUPLED_FIELDS,
            "csv_rows": len(decoupled),
        },
        "exact_checkerboard": {
            "coordinates": "200,000 uniform points on [-1,1]^2 from numpy.random.default_rng(19112026)",
            "implementation": "scipy.special.ellipj and ellipk",
            "notes": "One deterministic coordinate sample shared across all moduli, both formulas and both archived protocols.",
            "outcomes": exact,
        },
        "three_phase": {
            "main_setup": phase_settings,
            "ablation_setup": {"steps": 900, "seeds": 5, "optimizer": "Adam", "lr": 0.025,
                               "training_type": "full-batch"},
            "data": {
                "rng": "numpy.random.default_rng(1111) restarted per task",
                "four_points": "The four {-1,1}² corners, used for fitting and evaluation",
                "dense_xor": "Uniform [-1.2,1.2]², 2,000 train and 10,000 validation, class 1 iff xy < 0",
                "checkerboard": "Uniform [-2,2]², 3,000 train and 12,000 validation, class 1 iff sin(πx)sin(πy) < 0",
            },
            "score_rule": "Choose midpoint or final snapshot by validation accuracy, breaking ties on validation BCE; report the same split.",
            "ablation_missing_metrics": "The archive supplies only per-seed validation accuracy for the ablations.",
            "raw_wave_cancellation": cancellation,
            "csv_columns": PHASE_FIELDS,
            "csv_rows": len(phase),
        },
        "synthetic_inputs": {
            "csv_columns": INPUT_FIELDS,
            "csv_rows": len(input_rows),
            "index": "Zero-based within each dataset and split, in draw order",
            "missing_labels": "A blank field marks a target that was not used for the dataset.",
        },
    }

    write_rows(DATA / "decoupled_trials.csv", DECOUPLED_FIELDS, decoupled)
    write_rows(DATA / "three_phase_trials.csv", PHASE_FIELDS, phase)
    write_rows(DATA / "synthetic_inputs.csv", INPUT_FIELDS, input_rows)
    (DATA / "protocols.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rebuilt {len(decoupled):,} decoupled trials, {len(phase):,} three-phase trials and {len(input_rows):,} input rows.")


if __name__ == "__main__":
    main()
