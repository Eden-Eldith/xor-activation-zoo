"""Envelope ablation for the leading Round 3 checkerboard pairs (paper Section 5.8).

What configuration does training give the localised Part 1 on this target,
how far do the final decisions depend on it, and what happens to training
when it is flattened early?  All 3 pairs x 6 envelope settings x 12 seeds train together
in ONE batched fit (216 units, one 3,500-step loop) so the GPU does the work
instead of Python kernel-launch overhead.

* normal training, then Part 1 replaced by exactly 1 (decision-level ablation);
* envelope flattened (omega = phi = 0, Adam state cleared) at update
  0, 200, 400, 800 or 1,600 and training continued.

Writes one record per pair, envelope setting and seed to data/envelope_ablation.json.

Usage:  python -B verify_envelope_ablation.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))
import activation_zoo_single_neuron as zoo  # noqa: E402

DEV, STEPS = ("cuda" if torch.cuda.is_available() else "cpu"), 3500
SEEDS = tuple(range(12))
PAIRS = (("Laplace", "Sin", "unit"), ("Sech", "Sin", "unit"), ("Cauchy", "Wiggle (sin·tanh)", "positive-wide"))
FLATTEN = (None, 0, 200, 400, 800, 1600)           # None = normal training
VARIANTS = [(p, k) for p in PAIRS for k in FLATTEN]
S = len(SEEDS)

ds = zoo.prepare_dataset("checkerboard")
opts = dict(dtype=torch.float32, device=DEV)
TX, TY = torch.tensor(ds.train_x, **opts), torch.tensor(ds.train_y, **opts)
EX, EY = torch.tensor(ds.test_x, **opts), torch.tensor(ds.test_y, device=DEV).bool()
sched = torch.tensor(zoo.build_minibatch_schedule(ds, STEPS, 256), device=DEV)

fit = zoo.BatchedPairFit(tuple((zoo.ACTIVATIONS[a], zoo.ACTIVATIONS[b]) for (a, b, _), _ in VARIANTS), SEEDS, STEPS,
                         0.02, DEV, TX, TY, dtype="float32", initialization="unit", schedule=sched)


def rows(v):
    return slice(v * S, (v + 1) * S)


pw = zoo.pair_seed_parameters(torch, SEEDS, "positive-wide", 2, opts)
with torch.no_grad():
    for v, ((_, _, prof), _) in enumerate(VARIANTS):
        if prof == "positive-wide":
            fit.params[rows(v)] = pw

flatten_steps = {}
for v, (_, k) in enumerate(VARIANTS):
    if k is not None:
        flatten_steps.setdefault(k, []).append(v)
for step in range(STEPS):
    for v in flatten_steps.get(step, ()):
        with torch.no_grad():  # Part 1 := f(0) everywhere; clear Adam state for omega and phi
            fit.params[rows(v), 3:5] = 0.0
            fit.exp_avg[rows(v), 3:5] = 0.0
            fit.exp_avg_sq[rows(v), 3:5] = 0.0
    fit.load_minibatch(step)
    fit.step()

# ---- evaluation on the held-out draw and a 4000x4000 midpoint grid over [-1, 1]^2
G = 4000
g = (np.arange(G) + 0.5) / G * 2 - 1
GRID = torch.tensor(np.stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")], 1), **opts)
cell = torch.clamp(torch.floor((GRID + 1) * 2).long(), 0, 3)
GY = ((cell[:, 0] + cell[:, 1]) % 2).bool()
n = fit.params.shape[0]


def evaluate(x, y, chunk=100_000):
    full_hit = torch.zeros(n, dtype=torch.float64, device=DEV)
    abl_hit, flips = full_hit.clone(), full_hit.clone()
    f_lo = torch.full((n,), np.inf, device=DEV)
    f_hi = torch.full((n,), -np.inf, device=DEV)
    p = fit.params.detach()
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            xb, yb = x[i:i + chunk], y[i:i + chunk]
            z = (xb @ p[:, :2].T).T + p[:, 2:3]
            f, _ = fit.phase_groups.evaluate(torch, p[:, 3:4] * z + p[:, 4:5])
            gz, _ = fit.gate_groups.evaluate(torch, z)
            full = (f * gz + p[:, 5:6]) >= 0
            abl = (gz + p[:, 5:6]) >= 0
            full_hit += (full == yb).double().sum(1)
            abl_hit += (abl == yb).double().sum(1)
            flips += (full != abl).double().sum(1)
            f_lo = torch.minimum(f_lo, f.min(1).values)
            f_hi = torch.maximum(f_hi, f.max(1).values)
    return [t.cpu().numpy() for t in (full_hit / len(x), abl_hit / len(x), flips / len(x), f_lo, f_hi)]


te_full, te_abl, te_flip, _, _ = evaluate(EX, EY)
po_full, po_abl, po_flip, f_lo, f_hi = evaluate(GRID, GY)
prm = fit.params.detach().cpu().numpy()
status = fit.status.cpu().numpy()

for pi, (a, b, prof) in enumerate(PAIRS):
    print(f"\n{a} x {b} ({prof}), seeds 0-11")
    for fi, k in enumerate(FLATTEN):
        v = pi * len(FLATTEN) + fi
        r = rows(v)
        label = "normal training      " if k is None else f"envelope flat @ {k:4d} "
        line = (f"  {label}: held-out {100*te_full[r].mean():6.2f}% (min {100*te_full[r].min():6.2f}, "
                f"max {100*te_full[r].max():6.2f}) population {100*po_full[r].mean():6.3f}%  valid {int((status[r] == 0).sum())}/12")
        if k is None:
            line += (f"\n     |omega| max {np.abs(prm[r, 3]).max():.4f}, |phi| max {np.abs(prm[r, 4]).max():.4f}; "
                     f"Part 1 over the square: {f_lo[r].min():.4f} .. {f_hi[r].max():.4f}"
                     f"\n     Part 1 := 1 ablation: held-out {100*te_abl[r].mean():.2f}%, population {100*po_abl[r].mean():.3f}%; "
                     f"decisions changed: held-out max {100*te_flip[r].max():.3f}%, square max {100*po_flip[r].max():.3f}%")
        print(line)

# ---- one record per (pair, envelope setting, seed), for data/ and the HF dataset
runs = []
for pi, (a, b, prof) in enumerate(PAIRS):
    for fi, k in enumerate(FLATTEN):
        v = pi * len(FLATTEN) + fi
        for si, seed in enumerate(SEEDS):
            u = v * S + si
            runs.append({
                "task": "checkerboard", "pair": f"{a} × {b}", "profile": prof,
                "envelope": "learned" if k is None else "flattened", "flatten_at_update": k, "seed_id": seed,
                "status": int(status[u]), "steps": STEPS,
                "heldout_accuracy": float(te_full[u]), "population_accuracy": float(po_full[u]),
                "part1_const_heldout_accuracy": float(te_abl[u]), "part1_const_population_accuracy": float(po_abl[u]),
                "part1_const_heldout_decisions_changed": float(te_flip[u]),
                "part1_const_square_decisions_changed": float(po_flip[u]),
                "part1_min_over_square": float(f_lo[u]), "part1_max_over_square": float(f_hi[u]),
                "w1": float(prm[u, 0]), "w2": float(prm[u, 1]), "c": float(prm[u, 2]),
                "omega": float(prm[u, 3]), "phi": float(prm[u, 4]), "b": float(prm[u, 5]),
            })
out = PAPER / "data" / "envelope_ablation.json"
out.write_text(json.dumps({
    "script": "verify_envelope_ablation.py", "device": DEV, "precision": "float32", "steps": STEPS,
    "learning_rate": 0.02, "batch_size": 256, "seeds": list(SEEDS), "flatten_at_updates": [k for k in FLATTEN if k],
    "flatten_rule": "omega = phi = 0 and their Adam moments cleared at the listed update; training then continues",
    "population_grid": f"{G}x{G} midpoint grid over [-1, 1]^2",
    "part1_const": "learned Part 1 replaced by exactly 1 after training (decision-level substitution)",
    "runs": runs,
}, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"\nwrote {out} ({len(runs)} runs)")
