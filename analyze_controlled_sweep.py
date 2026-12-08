"""Analyze completed cells in data/controlled-sweep and generate summary tables & figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SWEEP_DIR = HERE / "data" / "controlled-sweep"
FIGURES_DIR = HERE / "figures"

ROUNDS = (
    (1, "four-point", "Four-point XOR"),
    (2, "dense-xor", "Dense XOR"),
    (3, "checkerboard", "4×4 Checkerboard"),
    (4, "rrf-ltr", "Learning to Rank"),
)
PROFILES = ("unit", "positive-wide", "signed")
PRECISIONS = ("float32", "float64")


def load_cell_csv(round_id: int, task: str, profile: str, precision: str) -> list[dict[str, Any]] | None:
    path = SWEEP_DIR / f"round{round_id:02}_{task}_{profile}_{precision}.csv"
    if not path.is_file():
        return None
    npz_path = SWEEP_DIR / f"round{round_id:02}_{task}_{profile}_{precision}.npz"
    primary = "mrr" if task == "rrf-ltr" else "accuracy"
    max_primary = None
    med_primary = None
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as z:
            st = z["status"] == 0
            vals = z[primary]
            max_primary = np.full(vals.shape[0], np.nan, dtype=np.float64)
            med_primary = np.full(vals.shape[0], np.nan, dtype=np.float64)
            for idx in range(vals.shape[0]):
                ok = st[idx]
                if np.any(ok):
                    v = vals[idx][ok]
                    max_primary[idx] = float(np.max(v))
                    med_primary[idx] = float(np.median(v))
    rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            eid = int(row["entry_id"])
            parsed: dict[str, Any] = {
                "entry_id": eid,
                "entry_type": row["entry_type"],
                "name": row["name"],
                "parameter_count": int(row["parameter_count"]),
                "attempted": int(row["attempted"]),
                "valid": int(row["valid"]),
                "passed": int(row["passed"]),
            }
            for key, val in row.items():
                if key.startswith(("mean_", "std_")):
                    parsed[key] = float(val) if val != "" else float("nan")
            if max_primary is not None and eid < len(max_primary):
                parsed[f"max_{primary}"] = float(max_primary[eid])
                parsed[f"median_{primary}"] = float(med_primary[eid])
            rows.append(parsed)
    return rows


def summarize_available() -> dict[str, Any]:
    summary: dict[str, Any] = {"cells": {}}
    for round_id, task, label in ROUNDS:
        primary = "mrr" if task == "rrf-ltr" else "accuracy"
        for profile in PROFILES:
            for precision in PRECISIONS:
                key = f"round{round_id:02}_{task}_{profile}_{precision}"
                rows = load_cell_csv(round_id, task, profile, precision)
                if rows is None:
                    continue
                pairs = [r for r in rows if r["entry_type"] == "pair"]
                standalones = [r for r in rows if r["entry_type"] != "pair"]

                def sort_key(r: dict[str, Any]):
                    val = r.get(f"mean_{primary}", float("nan"))
                    return (
                        -r["passed"] if task == "four-point" else -(val if np.isfinite(val) else -1.0),
                        -(val if np.isfinite(val) else -1.0),
                        r["mean_loss"] if np.isfinite(r["mean_loss"]) else 1e9,
                    )

                top_pairs = sorted(pairs, key=sort_key)[:10]
                top_standalones = sorted(standalones, key=sort_key)[:10]
                by_name = {r["name"]: r for r in rows}

                cell_info = {
                    "round": round_id,
                    "task": task,
                    "label": label,
                    "profile": profile,
                    "precision": precision,
                    "seeds": rows[0]["attempted"] if rows else 0,
                    "entries": len(rows),
                    "pair_count": len(pairs),
                    "standalone_count": len(standalones),
                    "pairs_with_any_pass": sum(1 for r in pairs if r["passed"] > 0),
                    "pairs_all_pass": sum(1 for r in pairs if r["passed"] == r["attempted"]),
                    "total_pair_passes": sum(r["passed"] for r in pairs),
                    "total_pair_valid": sum(r["valid"] for r in pairs),
                    "top_pairs": [
                        {
                            "name": r["name"],
                            "params": r["parameter_count"],
                            "attempted": r["attempted"],
                            "valid": r["valid"],
                            "passed": r["passed"],
                            f"mean_{primary}": r[f"mean_{primary}"],
                            f"std_{primary}": r[f"std_{primary}"],
                            f"median_{primary}": r.get(f"median_{primary}", float("nan")),
                            f"max_{primary}": r.get(f"max_{primary}", float("nan")),
                            "mean_loss": r["mean_loss"],
                        }
                        for r in top_pairs
                    ],
                    "top_standalones": [
                        {
                            "name": r["name"],
                            "type": r["entry_type"],
                            "params": r["parameter_count"],
                            "attempted": r["attempted"],
                            "valid": r["valid"],
                            "passed": r["passed"],
                            f"mean_{primary}": r[f"mean_{primary}"],
                            f"std_{primary}": r[f"std_{primary}"],
                            f"median_{primary}": r.get(f"median_{primary}", float("nan")),
                            f"max_{primary}": r.get(f"max_{primary}", float("nan")),
                            "mean_loss": r["mean_loss"],
                        }
                        for r in top_standalones
                    ],
                    "benchmarks": {
                        name: {
                            "params": by_name[name]["parameter_count"],
                            "attempted": by_name[name]["attempted"],
                            "valid": by_name[name]["valid"],
                            "passed": by_name[name]["passed"],
                            f"mean_{primary}": by_name[name][f"mean_{primary}"],
                            f"std_{primary}": by_name[name][f"std_{primary}"],
                            f"median_{primary}": by_name[name].get(f"median_{primary}", float("nan")),
                            f"max_{primary}": by_name[name].get(f"max_{primary}", float("nan")),
                            "mean_loss": by_name[name]["mean_loss"],
                        }
                        for name in (
                            "Identity × Identity",
                            "Square × Constant 1",
                            "Constant 1 × Square",
                            "Constant 1 × Constant 1",
                            "Sin × Tanh",
                            "Cos × Tanh",
                            "Cosh × Tanh",
                            "Jacobi sn (m=0.90) × Tanh",
                            "Jacobi sn (m=0.99) × Tanh",
                            "Simple Standard Neuron",
                            "Bio Oscillating Neuron",
                            "Bio Dendritic Neuron",
                            "Bio Sparse Event Neuron",
                            "Bio Hybrid Neuron",
                            "Full BioMLP (Scalar)",
                            "Full BioMLP (4-Channel)",
                            "Dz3 Shared Mix Natural",
                            "Dz3 Independent Mix Natural",
                            "Dz3 Independent Mix Normalised",
                            "Dz3 Independent Elliptic (m=0.90)",
                            "Dz3 Independent Elliptic (m=0.99)",
                            "Dz3 Independent Sines",
                            "ThreePhase Shared (120°)",
                            "ThreePhase Independent (120°)",
                            "ThreePhase Independent (No Offsets)",
                            "TwoPhase Independent (180°)",
                            "Learnable RRF-Tanh",
                            "Learnable RRF-Linear",
                        )
                        if name in by_name
                    },
                }
                summary["cells"][key] = cell_info
    return summary


def render_four_round_figure(summary: dict[str, Any], precision: str = "float32", profile: str = "signed") -> Path | None:
    """Render a clean 4-panel unified controlled comparison figure when all 4 rounds exist."""
    keys = [
        f"round01_four-point_{profile}_{precision}",
        f"round02_dense-xor_{profile}_{precision}",
        f"round03_checkerboard_{profile}_{precision}",
        f"round04_rrf-ltr_{profile}_{precision}",
    ]
    if not all(k in summary["cells"] for k in keys):
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK = "#243642"
    RIDGE = "#314b62"
    ACCENT = "#d4882a"
    BIO = "#2d7d6f"
    MULTI = "#6b4c9a"

    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 9,
        "mathtext.fontset": "stix",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })

    featured = [
        ("Full BioMLP (4-Channel)", "bio", "#1f5f53"),
        ("Full BioMLP (Scalar)", "bio", "#1f5f53"),
        ("Bio Dendritic Neuron", "bio", BIO),
        ("Bio Hybrid Neuron", "bio", BIO),
        ("Bio Sparse Event Neuron", "bio", BIO),
        ("Bio Oscillating Neuron", "bio", BIO),
        ("Dz3 Independent Elliptic (m=0.90)", "multi", MULTI),
        ("Dz3 Independent Elliptic (m=0.99)", "multi", MULTI),
        ("Dz3 Independent Mix Natural", "multi", MULTI),
        ("Dz3 Independent Mix Normalised", "multi", MULTI),
        ("Dz3 Independent Sines", "multi", MULTI),
        ("ThreePhase Independent (120°)", "multi", MULTI),
        ("ThreePhase Independent (No Offsets)", "multi", MULTI),
        ("Dz3 Shared Mix Natural", "multi", "#8e7cc3"),
        ("ThreePhase Shared (120°)", "multi", "#8e7cc3"),
        ("Best pair in round", "best_pair", "#1b6ca8"),
        ("Jacobi sn (m=0.99) × Tanh", "pair", ACCENT),
        ("Sin × Tanh", "pair", ACCENT),
        ("Simple Standard Neuron", "ctrl", "#7c8b96"),
    ]
    divider_after = 14  # horizontal separator between Phil's novel architectures and search/affine controls

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.6))
    panel_meta = [
        (axes[0, 0], keys[0], "(A) Round 1: Four-point XOR (exact % of 3,000)", "passed_pct", []),
        (axes[0, 1], keys[1], "(B) Round 2: Dense XOR (best-seed bar, mean dot)", "acc_max", [(83.3333, "5/6 single-proj.", "#b03a2e")]),
        (axes[1, 0], keys[2], "(C) Round 3: 4×4 Checkerboard (best-seed bar, mean dot)", "acc_max", [(77.6190, "163/210 single-proj.", "#b03a2e")]),
        (axes[1, 1], keys[3], "(D) Round 4: Ranking (best-seed bar, mean dot)", "mrr_max", [(0.7420, "Eq. RRF", "#b03a2e"), (0.9104, "BM25", "#1f6f50")]),
    ]

    for ax, key, title, metric_kind, ref_lines in panel_meta:
        cell = summary["cells"][key]
        bm = cell["benchmarks"]
        best_p = cell["top_pairs"][0]
        names, vals, aux_vals, colors = [], [], [], []
        for name, kind, col in featured:
            if kind == "best_pair":
                row = best_p
                short = f"Search pair: {row['name']}"
                if len(short) > 28:
                    short = short.replace("Jacobi sn (m=0.99)", "sn(.99)").replace("Jacobi sn (m=0.90)", "sn(.90)").replace("Jacobi sn norm (m=0.90)", "sn* (.90)").replace("Wiggle (sin·tanh)", "Wiggle")
            else:
                if name not in bm:
                    continue
                row = bm[name]
                short = name.replace("Jacobi sn (m=0.99) × Tanh", "sn(0.99) × Tanh")
                short = short.replace("Simple Standard Neuron", "Standard affine")
                short = short.replace("Bio Oscillating Neuron", "Bio Oscillating")
                short = short.replace("Bio Dendritic Neuron", "Bio Dendritic")
                short = short.replace("Bio Sparse Event Neuron", "Bio Sparse Event")
                short = short.replace("Bio Hybrid Neuron", "Bio Hybrid")
                short = short.replace("Full BioMLP (Scalar)", "Full BioMLP (1ch)")
                short = short.replace("Full BioMLP (4-Channel)", "Full BioMLP (4ch)")
                short = short.replace("Dz3 Shared Mix Natural", "Dz3 Shared Mix")
                short = short.replace("Dz3 Independent Mix Natural", "Dz3 Indep. Mix Nat.")
                short = short.replace("Dz3 Independent Mix Normalised", "Dz3 Indep. Mix Norm.")
                short = short.replace("Dz3 Independent Sines", "Dz3 Indep. Sines")
                short = short.replace("Dz3 Independent Elliptic (m=0.90)", "Dz3 Indep. m=.90")
                short = short.replace("Dz3 Independent Elliptic (m=0.99)", "Dz3 Indep. m=.99")
                short = short.replace("ThreePhase Shared (120°)", "3-Phase Shared")
                short = short.replace("ThreePhase Independent (120°)", "3-Phase Indep. (120°)")
                short = short.replace("ThreePhase Independent (No Offsets)", "3-Phase Indep. (0°)")
            names.append(f"{short} ({row['params']}p)")
            if metric_kind == "passed_pct":
                vals.append(100.0 * row["passed"] / max(1, row["attempted"]))
                aux_vals.append(float("nan"))
            elif metric_kind == "acc_max":
                mx = row.get("max_accuracy", float("nan"))
                mn = row.get("mean_accuracy", float("nan"))
                vals.append(100.0 * mx if np.isfinite(mx) else (100.0 * mn if np.isfinite(mn) else 0.0))
                aux_vals.append(100.0 * mn if np.isfinite(mn) else float("nan"))
            else:
                # Round 4: lead with best single-seed MRR (bar) and overlay mean MRR (marker)
                mx = row.get("max_mrr", float("nan"))
                mn = row.get("mean_mrr", float("nan"))
                vals.append(mx if np.isfinite(mx) else (mn if np.isfinite(mn) else 0.0))
                aux_vals.append(mn if np.isfinite(mn) else float("nan"))
            colors.append(col)

        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, edgecolor=INK, linewidth=0.42, height=0.72)
        if metric_kind in ("acc_max", "mrr_max"):
            ax.scatter(aux_vals, y, s=15, color="white", edgecolor=INK, linewidth=0.8, zorder=5, label="Across-seed mean")
        ax.axhline(divider_after + 0.5, color=INK, linestyle=":", linewidth=0.75, alpha=0.65)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.4)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="semibold", pad=12)
        ax.grid(axis="x", linestyle=":", alpha=0.45, color=INK)
        ax.set_axisbelow(True)
        if metric_kind in ("passed_pct", "acc_max"):
            ax.set_xlim(0, 105)
        else:
            ax.set_xlim(0.70, 0.96)
        for ref_val, ref_lbl, ref_col in ref_lines:
            ax.axvline(ref_val, color=ref_col, linestyle="--", linewidth=1.0, zorder=4)
            ax.text(
                ref_val,
                -0.8,
                ref_lbl,
                color=ref_col,
                fontsize=6.6,
                fontweight="semibold",
                ha="center",
                va="bottom",
                clip_on=False,
            )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.tight_layout(pad=1.0, w_pad=1.2, h_pad=1.6)
    out = FIGURES_DIR / f"controlled-four-rounds-{profile}-{precision}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08, metadata={"Title": "Controlled four-round single-output comparison", "CreationDate": None})
    plt.close(fig)
    return out


def _short_prim_label(name: str) -> str:
    return (
        name.replace("Hard sigmoid (PyTorch)", "Hard sig (PT)")
        .replace("Jacobi sn norm (m=0.90)", "Jacobi sn* (.90)")
        .replace("Jacobi sn norm (m=0.99)", "Jacobi sn* (.99)")
        .replace("Jacobi sn (m=0.90)", "Jacobi sn (.90)")
        .replace("Jacobi sn (m=0.99)", "Jacobi sn (.99)")
        .replace("Wiggle (sin·tanh)", "Wiggle (sin·tanh)")
        .replace("Smooth absolute", "Smooth abs")
        .replace("Gaussian cosine", "Gauss cos")
        .replace("Error function", "Erf")
        .replace("Coth (floored)", "Coth (floor)")
        .replace("Compact bump", "Bump")
    )


PARITY_GROUPS: list[tuple[str, str, list[str]]] = [
    ("Odd Periodic", "Odd Per.", [
        "Sin", "Tan", "Triangle", "Sawtooth",
        "Jacobi sn (m=0.90)", "Jacobi sn (m=0.99)",
        "Jacobi sn norm (m=0.90)", "Jacobi sn norm (m=0.99)",
    ]),
    ("Odd Monotonic / Singular", "Odd Mono.", [
        "Identity", "Cube", "Signed log1p", "Arctan", "Sinh", "Tanh",
        "Sinh × cosh", "Arsinh", "Hard tanh", "Softsign", "Error function",
        "Sign", "Reciprocal", "Csch", "Coth", "Coth (floored)",
    ]),
    ("Even Bowl / Osc.", "Even Bowl", [
        "Square", "Absolute", "Smooth absolute", "Cosh",
        "Sinh squared", "Chirp", "Wiggle (sin·tanh)",
    ]),
    ("Even Bell / Localised", "Even Bell", [
        "Cos", "Sinc", "Sech", "Gaussian", "Laplace",
        "Cauchy", "Ricker", "Gaussian cosine", "Tent", "Compact bump",
    ]),
    ("Asym. / Pos.-Mono.", "Pos. Mono.", [
        "Constant 1", "Sigmoid", "Hard sigmoid", "Hard sigmoid (PyTorch)",
        "Step", "Softplus", "Exp", "Expm1",
    ]),
    ("Domain-Restricted", "Dom. Restr.", [
        "Square root", "Arcsin", "Arccos", "Arcosh", "Artanh",
        "Logit", "Log", "Log1p", "Log barrier",
    ]),
]


def render_round1_heatmap(precision: str = "float32") -> Path | None:
    """Render a full-page 2x2 58x58 labelled heatmap (3 profiles + positive-wide asymmetry)."""
    import activation_zoo_single_neuron as eng

    names = [spec.name for spec in eng._ACTIVATION_SPECS]
    short_names = [_short_prim_label(nm) for nm in names]
    n = len(names)
    mats = []
    for profile in PROFILES:
        rows = load_cell_csv(1, "four-point", profile, precision)
        if rows is None:
            return None
        by_name = {r["name"]: r["passed"] / r["attempted"] for r in rows if r["entry_type"] == "pair"}
        mat = np.zeros((n, n), dtype=np.float64)
        for i, p1 in enumerate(names):
            for j, p2 in enumerate(names):
                mat[i, j] = 100.0 * by_name.get(f"{p1} × {p2}", 0.0)
        mats.append(mat)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK = "#243642"
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })

    cats = []
    start = 0
    for idx, spec in enumerate(eng._ACTIVATION_SPECS):
        if idx > 0 and spec.category != eng._ACTIVATION_SPECS[idx - 1].category:
            cats.append((start, idx, eng._ACTIVATION_SPECS[idx - 1].category))
            start = idx
    cats.append((start, n, eng._ACTIVATION_SPECS[-1].category))

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 9.6))
    asym_mat = mats[1] - mats[1].T  # positive-wide M - M^T

    panels = [
        (axes[0, 0], mats[0], "(A) Unit (3,000 seeds)", "YlGnBu", 0.0, 100.0),
        (axes[0, 1], mats[1], "(B) Positive-wide (3,000 seeds)", "YlGnBu", 0.0, 100.0),
        (axes[1, 0], mats[2], "(C) Signed (3,000 seeds)", "YlGnBu", 0.0, 100.0),
        (axes[1, 1], asym_mat, "(D) Positive-wide asymmetry $M - M^{\\mathsf{T}}$", "RdBu_r", -100.0, 100.0),
    ]

    ticks = np.arange(n)
    im_main = None
    im_asym = None
    for idx_p, (ax, mat, title, cmap, vmin, vmax) in enumerate(panels):
        im = ax.imshow(mat, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        if idx_p < 3:
            im_main = im
        else:
            im_asym = im
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="semibold", pad=5)
        for _, end, _ in cats[:-1]:
            line_col = "#243642" if idx_p == 3 else "white"
            ax.axhline(end - 0.5, color=line_col, linewidth=0.75, alpha=0.85)
            ax.axvline(end - 0.5, color=line_col, linewidth=0.75, alpha=0.85)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(short_names, fontsize=4.3, rotation=90, va="top", ha="center")
        ax.set_yticklabels(short_names, fontsize=4.3)
        ax.tick_params(axis="both", which="major", length=1.8, width=0.4, pad=1.2)
        if idx_p in (0, 2):
            ax.set_ylabel("Part 1  $f(\\omega z + \\phi)$", fontsize=8.0, labelpad=3)
        if idx_p in (2, 3):
            ax.set_xlabel("Part 2  $g(z)$", fontsize=8.0, labelpad=3)

    fig.subplots_adjust(left=0.11, right=0.91, top=0.96, bottom=0.11, wspace=0.26, hspace=0.28)
    cax1 = fig.add_axes([0.925, 0.555, 0.016, 0.39])
    cb1 = fig.colorbar(im_main, cax=cax1)
    cb1.set_label("Exact XOR fits (% of 3,000 seeds)", fontsize=7.6)
    cb1.ax.tick_params(labelsize=7.0)

    cax2 = fig.add_axes([0.925, 0.115, 0.016, 0.36])
    cb2 = fig.colorbar(im_asym, cax=cax2)
    cb2.set_label("Part 1 − Part 2 advantage (pp)", fontsize=7.6)
    cb2.ax.tick_params(labelsize=7.0)

    out = FIGURES_DIR / f"round1-zoo-heatmap-{precision}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06, metadata={"Title": "Round 1 58x58 activation pair solve-rate heatmap", "CreationDate": None})
    plt.close(fig)
    return out


def render_parity_block_figure(precision: str = "float32") -> Path | None:
    """Render a dedicated full-page parity-reordered 58x58 block table + 6x6 algebra + 4-round SVD."""
    import activation_zoo_single_neuron as eng

    rows_u = load_cell_csv(1, "four-point", "unit", precision)
    if rows_u is None:
        return None
    by_name = {r["name"]: r["passed"] / r["attempted"] for r in rows_u if r["entry_type"] == "pair"}

    ordered_names: list[str] = []
    group_spans: list[tuple[int, int, str, str]] = []
    for full_lbl, short_lbl, members in PARITY_GROUPS:
        s = len(ordered_names)
        ordered_names.extend(members)
        group_spans.append((s, len(ordered_names), full_lbl, short_lbl))

    spec_set = {s.name for s in eng._ACTIVATION_SPECS}
    assert set(ordered_names) == spec_set and len(ordered_names) == len(spec_set), "Parity group mismatch"

    n = len(ordered_names)
    short_names = [_short_prim_label(nm) for nm in ordered_names]
    M = np.zeros((n, n), dtype=np.float64)
    for i, a in enumerate(ordered_names):
        for j, b in enumerate(ordered_names):
            M[i, j] = 100.0 * by_name.get(f"{a} × {b}", 0.0)

    # 6x6 block means
    ng = len(group_spans)
    B = np.zeros((ng, ng), dtype=np.float64)
    for gi, (s1, e1, _, _) in enumerate(group_spans):
        for gj, (s2, e2, _, _) in enumerate(group_spans):
            B[gi, gj] = float(M[s1:e1, s2:e2].mean())

    # Centered SVD cumulative variance across rounds
    svd_curves: list[tuple[str, np.ndarray, str]] = []
    svd_specs = [
        ("R1 Four-point (unit)", 1, "four-point", "unit", "passed", "#1b6ca8"),
        ("R1 Four-point (pos-wide)", 1, "four-point", "positive-wide", "passed", "#d4882a"),
        ("R1 Four-point (signed)", 1, "four-point", "signed", "passed", "#2d7d6f"),
        ("R2 Dense XOR (unit)", 2, "dense-xor", "unit", "mean_accuracy", "#6b4c9a"),
        ("R3 Checkerboard (unit)", 3, "checkerboard", "unit", "mean_accuracy", "#b03a2e"),
        ("R4 Ranking (signed)", 4, "rrf-ltr", "signed", "mean_mrr", "#314b62"),
    ]
    for lbl, rid, task, prof, col, color in svd_specs:
        r_rows = load_cell_csv(rid, task, prof, precision)
        if r_rows is None:
            continue
        rmap = {r["name"]: r for r in r_rows if r["entry_type"] == "pair"}
        X = np.zeros((n, n), dtype=np.float64)
        for i, a in enumerate(ordered_names):
            for j, b in enumerate(ordered_names):
                val = rmap[f"{a} × {b}"][col]
                X[i, j] = float(val) if np.isfinite(val) else 0.0
        Xc = X - X.mean()
        sv = np.linalg.svd(Xc, compute_uv=False)
        cum = 100.0 * np.cumsum(sv**2) / max(1e-12, float(np.sum(sv**2)))
        svd_curves.append((lbl, cum[:8], color))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    INK = "#243642"
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(8.2, 10.2))
    gs = GridSpec(2, 2, height_ratios=[2.45, 1.0], width_ratios=[1.12, 1.0], hspace=0.34, wspace=0.28)
    ax_main = fig.add_subplot(gs[0, :])
    ax_blk = fig.add_subplot(gs[1, 0])
    ax_svd = fig.add_subplot(gs[1, 1])

    # Panel A: Full 58x58 reordered matrix with spacious 5.6pt labels
    im = ax_main.imshow(M, origin="upper", cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="equal", interpolation="nearest")
    ticks = np.arange(n)
    ax_main.set_xticks(ticks)
    ax_main.set_yticks(ticks)
    ax_main.set_xticklabels(short_names, fontsize=5.6, rotation=90, va="top", ha="center")
    ax_main.set_yticklabels(short_names, fontsize=5.6)
    ax_main.tick_params(axis="both", which="major", length=2.2, width=0.45, pad=1.5)
    ax_main.set_title("(A) Round 1 (Unit, FP32) reordered by primitive parity, monotonicity, and domain", loc="left", fontsize=9.5, fontweight="semibold", pad=8)
    ax_main.set_ylabel("Part 1  $f(\\omega z + \\phi)$", fontsize=8.5, labelpad=4)
    ax_main.set_xlabel("Part 2  $g(z)$", fontsize=8.5, labelpad=4)

    for s, e, full_lbl, short_lbl in group_spans:
        if e < n:
            ax_main.axhline(e - 0.5, color="#b03a2e", linewidth=1.0, alpha=0.9)
            ax_main.axvline(e - 0.5, color="#b03a2e", linewidth=1.0, alpha=0.9)
        mid = 0.5 * (s + e - 1)
        ax_main.text(n + 0.8, mid, short_lbl, va="center", ha="left", fontsize=6.8, fontweight="semibold", color="#b03a2e", clip_on=False)

    cbar = fig.colorbar(im, ax=ax_main, fraction=0.025, pad=0.11)
    cbar.set_label("Exact XOR fits (% of 3,000 seeds)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)

    # Panel B: 6x6 block mean table
    short_cls = [g[3] for g in group_spans]
    ax_blk.imshow(B, origin="upper", cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="equal")
    ax_blk.set_xticks(np.arange(ng))
    ax_blk.set_yticks(np.arange(ng))
    ax_blk.set_xticklabels(short_cls, fontsize=7.0, rotation=38, ha="right")
    ax_blk.set_yticklabels(short_cls, fontsize=7.0)
    ax_blk.set_title("(B) Block-mean solve rate (%)", loc="left", fontsize=9.0, fontweight="semibold", pad=6)
    ax_blk.set_xlabel("Part 2 class", fontsize=8.0)
    ax_blk.set_ylabel("Part 1 class", fontsize=8.0)
    for i in range(ng):
        for j in range(ng):
            val = B[i, j]
            txt_col = "white" if val >= 52.0 else INK
            ax_blk.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.2, fontweight="semibold", color=txt_col)

    # Panel C: Centered SVD cumulative variance
    ranks = np.arange(1, 9)
    for lbl, curve, color in svd_curves:
        ax_svd.plot(ranks, curve, marker="o", markersize=3.5, linewidth=1.35, label=lbl, color=color)
    ax_svd.set_title("(C) Low-rank structure (centered SVD)", loc="left", fontsize=9.0, fontweight="semibold", pad=6)
    ax_svd.set_xlabel("Singular rank $k$", fontsize=8.0)
    ax_svd.set_ylabel("Cumulative variance (%)", fontsize=8.0)
    ax_svd.set_xticks(ranks)
    ax_svd.set_ylim(30, 102)
    ax_svd.grid(True, linestyle=":", alpha=0.45, color=INK)
    ax_svd.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.9)
    for spine in ("top", "right"):
        ax_svd.spines[spine].set_visible(False)

    out = FIGURES_DIR / f"round1-parity-blocks-{precision}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08, metadata={"Title": "Parity-reordered 58x58 XOR block algebra and SVD spectrum", "CreationDate": None})
    plt.close(fig)
    return out


def paired_precision_check() -> dict[str, Any]:
    """Compare FP32 vs FP64 on exact seed-matched cohorts (0..N-1) across all available cells."""
    paired: dict[str, Any] = {}
    for round_id, task, _ in ROUNDS:
        primary = "mrr" if task == "rrf-ltr" else "accuracy"
        for profile in PROFILES:
            p32 = SWEEP_DIR / f"round{round_id:02}_{task}_{profile}_float32.npz"
            p64 = SWEEP_DIR / f"round{round_id:02}_{task}_{profile}_float64.npz"
            if not (p32.is_file() and p64.is_file()):
                continue
            with np.load(p32, allow_pickle=False) as z32, np.load(p64, allow_pickle=False) as z64:
                n = min(int(z32["seed_id"].shape[0]), int(z64["seed_id"].shape[0]))
                st32 = z32["status"][:, :n]
                st64 = z64["status"][:, :n]
                v32 = z32[primary][:, :n]
                v64 = z64[primary][:, :n]
                both_ok = (st32 == 0) & (st64 == 0)
                diff = np.abs(v32[both_ok] - v64[both_ok])
                valid_rate_32 = float((st32 == 0).mean())
                valid_rate_64 = float((st64 == 0).mean())
                key = f"round{round_id:02}_{task}_{profile}"
                paired[key] = {
                    "matched_seeds": n,
                    "entries": int(st32.shape[0]),
                    "status_agree_pct": float(100.0 * (st32 == st64).mean()),
                    "valid_pct_f32": float(100.0 * valid_rate_32),
                    "valid_pct_f64": float(100.0 * valid_rate_64),
                    f"mean_abs_{primary}_diff": float(np.mean(diff)) if diff.size else float("nan"),
                    f"median_abs_{primary}_diff": float(np.median(diff)) if diff.size else float("nan"),
                    f"p95_abs_{primary}_diff": float(np.percentile(diff, 95)) if diff.size else float("nan"),
                }
    return paired


def main() -> None:
    summary = summarize_available()
    summary["paired_precision"] = paired_precision_check()
    out_path = SWEEP_DIR / "analysis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Analyzed {len(summary['cells'])} completed cells -> {out_path}")
    for key, info in summary["cells"].items():
        primary = "mrr" if info["task"] == "rrf-ltr" else "accuracy"
        best_p = info["top_pairs"][0]
        best_s = info["top_standalones"][0]
        print(
            f"{key:42s} | pairs_pass>=1: {info['pairs_with_any_pass']:4d} "
            f"| best pair: {best_p['name']} ({best_p['passed']}/{best_p['attempted']}, {primary}={best_p[f'mean_{primary}']:.4f}) "
            f"| best standalone: {best_s['name']} ({best_s['passed']}/{best_s['attempted']}, {primary}={best_s[f'mean_{primary}']:.4f})"
        )
    if summary["paired_precision"]:
        print("\n=== PAIRED FP32 vs FP64 CHECK ===")
        for key, p in summary["paired_precision"].items():
            mkey = [k for k in p if k.startswith("mean_abs_")][0]
            print(f"{key:34s} (n={p['matched_seeds']:4d}) | status_agree={p['status_agree_pct']:6.2f}% | {mkey}={p[mkey]:.5f}")
    for precision in PRECISIONS:
        hm = render_round1_heatmap(precision=precision)
        if hm is not None:
            print(f"Rendered heatmap: {hm}")
        pb = render_parity_block_figure(precision=precision)
        if pb is not None:
            print(f"Rendered parity blocks: {pb}")
        for profile in PROFILES:
            fig_path = render_four_round_figure(summary, precision=precision, profile=profile)
            if fig_path is not None:
                print(f"Rendered figure: {fig_path}")


if __name__ == "__main__":
    main()
