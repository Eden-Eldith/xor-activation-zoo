"""Verify complementary QR-orthogonal multi-wave initialisation on Round 4 (learning to rank).

Compares the archived native XOR initialisers (tuned for zero-centred [-1, 1]^2
parity flips) against a single unified, domain-agnostic complementary projection
initialiser for all eight independent multi-wave standalone architectures on
the frozen four-channel ranking dataset (x in [0, 1]^4):
  - QR-orthogonal row directions in R^4 scaled to norm 0.5
  - Centred projection offsets c ~ N(-0.4, 0.1)
  - Single-lobe starting frequencies omega ~ N(1.0, 0.15)
  - Oscillating parameters (omega, phi, beta) strictly at weight_decay = 0.0

Holds architecture, parameter count, budget (3,500 Adam updates), learning rate
(0.02), minibatch schedule, and seed cohorts (3,000 FP32, 300 FP64) identical
to the main controlled sweep. Writes data/multiwave_ranking_init.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import activation_zoo_single_neuron as engine
import run_controlled_sweep as sweep

SWEEP_DIR = HERE / "data" / "controlled-sweep"
OUT_JSON = HERE / "data" / "multiwave_ranking_init.json"

MULTIWAVE_NAMES = (
    "Dz3 Independent Elliptic (m=0.90)",
    "Dz3 Independent Elliptic (m=0.99)",
    "Dz3 Independent Mix Natural",
    "Dz3 Independent Mix Normalised",
    "Dz3 Independent Sines",
    "ThreePhase Independent (120°)",
    "ThreePhase Independent (No Offsets)",
    "TwoPhase Independent (180°)",
)

BM25_MRR = 0.9104166666666667  # exact 96-query BM25 baseline (0.9104)
EQ_RRF_MRR = 0.7420


def apply_complementary_qr_init(batch: engine.BatchedStandaloneFamilyFit, seed_ids: tuple[int, ...]) -> None:
    """Assign deterministic per-seed QR-orthogonal projections, centred offsets, and gentle frequencies."""
    with torch.no_grad():
        s_count = len(seed_ids)
        k_waves = int(batch.tensors["w"].shape[1])
        d_in = int(batch.tensors["w"].shape[2])
        w_rows = []
        c_rows = []
        om_rows = []
        for seed in seed_ids:
            g = torch.Generator(device="cpu").manual_seed(20261208 + int(seed) * 1009)
            raw = torch.randn((d_in, k_waves), generator=g, dtype=torch.float64)
            q, _ = torch.linalg.qr(raw)  # [D, K] orthonormal columns
            w_rows.append(q.T * 0.5)     # [K, D] orthogonal rows of norm 0.5
            c_rows.append(-0.4 + 0.1 * torch.randn((k_waves,), generator=g, dtype=torch.float64))
            om_rows.append(1.0 + 0.15 * torch.randn((k_waves,), generator=g, dtype=torch.float64))
        w0 = torch.stack(w_rows, dim=0)
        c0 = torch.stack(c_rows, dim=0)
        om0 = torch.stack(om_rows, dim=0)
        batch.tensors["w"].copy_(w0.to(device=batch.device, dtype=batch.dtype))
        batch.tensors["c"].copy_(c0.to(device=batch.device, dtype=batch.dtype))
        batch.tensors["omega"].copy_(om0.to(device=batch.device, dtype=batch.dtype))


def run_entry_qr(cell: engine.PreparedCell, spec: engine.StandaloneSpec, n_seeds: int, chunk_size: int) -> dict[str, np.ndarray]:
    parts = []
    start = 0
    while start < n_seeds:
        stop = min(start + chunk_size, n_seeds)
        seeds = tuple(range(start, stop))
        batch = engine.BatchedStandaloneFamilyFit(
            spec.family, (spec,), seeds, cell.steps, cell.learning_rate,
            cell.dataset.input_dim, cell.dataset.task, cell.device, cell.train_x, cell.train_y,
            dtype=cell.dtype, initialization=cell.initialization, schedule=cell.schedule,
        )
        apply_complementary_qr_init(batch, seeds)
        graph = engine._capture_cuda_step_graph(torch, batch)
        for step_idx in range(2, cell.steps):
            batch.load_minibatch(step_idx)
            graph.replay()
        res = engine._evaluate_logits_minibatched(
            torch, batch.forward_on, batch.n_fits, batch.status, cell.dataset,
            cell.test_x, cell.test_y, cell.batch_size, cell.device, is_probability_output=False,
        )
        parts.append(res)
        del graph, batch
        torch.cuda.empty_cache()
        start = stop
    merged = {}
    for key in ("code", "loss", "accuracy", "mrr", "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10"):
        merged[key] = np.concatenate([p[key] for p in parts], axis=0)
    return merged


def summarize_metrics(name: str, params: int, init_mode: str, precision: str, n_seeds: int, res: dict[str, np.ndarray], eq_threshold: float) -> dict:
    ok = res["code"] == 0
    mrr = res["mrr"][ok]
    loss = res["loss"][ok]
    r1 = res["recall_at_1"][ok]
    r5 = res["recall_at_5"][ok]
    r10 = res["recall_at_10"][ok]
    ndcg = res["ndcg_at_10"][ok]
    best_idx = int(np.argmax(mrr))
    return {
        "name": name,
        "parameter_count": int(params),
        "init_mode": init_mode,
        "precision": precision,
        "seeds": int(n_seeds),
        "valid": int(ok.sum()),
        "max_mrr": float(mrr[best_idx]),
        "mean_mrr": float(mrr.mean()),
        "std_mrr": float(mrr.std()),
        "median_mrr": float(np.median(mrr)),
        "mean_loss": float(loss.mean()),
        "std_loss": float(loss.std()),
        "mean_recall_at_1": float(r1.mean()),
        "mean_recall_at_5": float(r5.mean()),
        "mean_recall_at_10": float(r10.mean()),
        "mean_ndcg_at_10": float(ndcg.mean()),
        "passed_eq_rrf": int((mrr > eq_threshold).sum()),
        "passed_bm25": int((mrr > BM25_MRR).sum()),
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sweep.gpu_budget(torch, 0)
    dataset = sweep.prepare("rrf-ltr")
    eq_threshold = float(dataset.metadata["baselines"]["Uniform RRF (equal)"]["mrr"])
    records = []

    t_all = time.perf_counter()
    for precision, n_seeds, chunk in (("float32", 3000, 1500), ("float64", 300, 300)):
        # Load native baseline metrics from completed controlled-sweep .npz
        npz_path = SWEEP_DIR / f"round04_rrf-ltr_unit_{precision}.npz"
        with np.load(npz_path, allow_pickle=False) as z:
            entry_names = [str(x) for x in z["entry_name"]]
            native_arrays = {k: z[k] for k in ("status", "loss", "accuracy", "mrr", "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10", "parameter_count")}

        cell = sweep.new_cell(dataset, "unit", precision, "cuda:0")
        print(f"\n=== Round 4 Complementary QR Multi-Wave Init ({precision}, {n_seeds} seeds) ===", flush=True)
        for name in MULTIWAVE_NAMES:
            spec = engine.STANDALONE_MODELS[name]
            pcount = engine.entry_parameter_count(spec, dataset.input_dim, dataset.task)
            idx = entry_names.index(name)
            nat_res = {
                "code": native_arrays["status"][idx],
                "loss": native_arrays["loss"][idx],
                "accuracy": native_arrays["accuracy"][idx],
                "mrr": native_arrays["mrr"][idx],
                "recall_at_1": native_arrays["recall_at_1"][idx],
                "recall_at_5": native_arrays["recall_at_5"][idx],
                "recall_at_10": native_arrays["recall_at_10"][idx],
                "ndcg_at_10": native_arrays["ndcg_at_10"][idx],
            }
            nat_rec = summarize_metrics(name, pcount, "native_xor", precision, n_seeds, nat_res, eq_threshold)
            records.append(nat_rec)

            t0 = time.perf_counter()
            qr_res = run_entry_qr(cell, spec, n_seeds, chunk)
            qr_rec = summarize_metrics(name, pcount, "qr_orthogonal", precision, n_seeds, qr_res, eq_threshold)
            records.append(qr_rec)

            print(
                f"  {name:35s} | Native: MAX={nat_rec['max_mrr']:.4f} mean={nat_rec['mean_mrr']:.4f}+/-{nat_rec['std_mrr']:.4f} BCE={nat_rec['mean_loss']:.4f} >BM25={nat_rec['passed_bm25']:4d} "
                f"| QR: MAX={qr_rec['max_mrr']:.4f} mean={qr_rec['mean_mrr']:.4f}+/-{qr_rec['std_mrr']:.4f} med={qr_rec['median_mrr']:.4f} BCE={qr_rec['mean_loss']:.4f} >BM25={qr_rec['passed_bm25']:4d} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    payload = {
        "protocol": {
            "task": "rrf-ltr",
            "steps": sweep.STEPS,
            "learning_rate": sweep.LR,
            "batch_size": sweep.BATCH_SIZE,
            "osc_weight_decay": 0.0,
            "qr_init": {"w_row_norm": 0.5, "c_mean": -0.4, "c_std": 0.1, "omega_mean": 1.0, "omega_std": 0.15},
        },
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {len(records)} records to {OUT_JSON} in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
