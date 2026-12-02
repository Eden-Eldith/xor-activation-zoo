"""Single-projection ceilings for dense XOR and the 4x4 checkerboard.

Reproduces the numbers behind Theorems 3.1-3.2 and the Round 2/3 ceiling
analysis in main.tex, and writes data/single_projection_ceilings.json:

1. exact rational ceiling of the diagonal projection on the 4x4 checkerboard
   (163/210) and its switch points;
2. exact line-length (projected-density) sweep over projection angles for
   dense XOR (recovers 5/6) and the checkerboard;
3. the best single-sinusoid stripe rule and natural-period stripes;
4. scores of the population-optimal rules on the controlled sweep's own
   3,072 training / 10,000 held-out coordinates;
5. re-fits of the top single-projection pairs with the paper's reference
   fitter (BatchedPairFit, FP32, unit/positive-wide profiles, 3,500 Adam
   updates), checked seed-for-seed against the sweep archive, plus the
   population accuracy of each learned rule on a midpoint grid.

Usage:  python -B verify_single_projection_ceilings.py [--seeds 12] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "data" / "controlled-sweep"
REFITS = [
    ("checkerboard", "unit", "Laplace", "Sin"),
    ("checkerboard", "unit", "Sech", "Sin"),
    ("checkerboard", "unit", "Constant 1", "Sin"),
    ("checkerboard", "positive-wide", "Cauchy", "Wiggle (sin·tanh)"),
    ("checkerboard", "positive-wide", "Cos", "Gaussian cosine"),
    ("dense-xor", "unit", "Constant 1", "Sinc"),
]


# ---------------------------------------------------------------- geometry
def cells(task):
    if task == "dense-xor":
        return [(a1, a1 + 1, a2, a2 + 1, int((a1 + .5) * (a2 + .5) < 0)) for a1 in (-1, 0) for a2 in (-1, 0)]
    return [(-1 + .5 * i, -.5 + .5 * i, -1 + .5 * j, -.5 + .5 * j, (i + j) % 2) for i in range(4) for j in range(4)]


def projected_densities(task, theta_deg, ns):
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    t = np.linspace(-(abs(c) + abs(s)), abs(c) + abs(s), ns)
    dens = [np.zeros_like(t), np.zeros_like(t)]
    for a1, b1, a2, b2, lab in cells(task):
        p1, q1 = sorted((a1 * c, b1 * c))
        p2, q2 = sorted((a2 * s, b2 * s))
        overlap = np.minimum(q1, t - p2) - np.maximum(p1, t - q2)
        dens[lab] += np.clip(overlap, 0, None) / abs(c * s)
    return t, dens


def bayes_accuracy_sweep(task, angles_deg, ns, device):
    """Exact projected densities for many angles at once on the GPU (torch, float64)."""
    import torch
    th = torch.deg2rad(torch.as_tensor(angles_deg, dtype=torch.float64, device=device))[:, None]
    c, s = torch.cos(th), torch.sin(th)
    span = c.abs() + s.abs()
    u = torch.linspace(-1, 1, ns, dtype=torch.float64, device=device)[None, :]
    t = u * span
    d = [torch.zeros_like(t), torch.zeros_like(t)]
    for a1, b1, a2, b2, lab in cells(task):
        p1, q1 = torch.minimum(a1 * c, b1 * c), torch.maximum(a1 * c, b1 * c)
        p2, q2 = torch.minimum(a2 * s, b2 * s), torch.maximum(a2 * s, b2 * s)
        overlap = torch.minimum(q1, t - p2) - torch.maximum(p1, t - q2)
        d[lab] += overlap.clamp_min(0) / (c * s).abs()
    acc = torch.trapezoid(torch.maximum(d[0], d[1]), t, dim=1) / torch.trapezoid(d[0] + d[1], t, dim=1)
    return acc.cpu().numpy()


def bayes_accuracy(task, theta_deg, ns=60001):
    t, (d0, d1) = projected_densities(task, theta_deg, ns)
    return float(np.trapezoid(np.maximum(d0, d1), t) / np.trapezoid(d0 + d1, t))


def exact_checkerboard_diagonal():
    n = {k: sum(1 for i in range(4) for j in range(4) if i + j == k) for k in range(-1, 8)}
    total, switches = Fraction(0), []
    for k in range(8):
        a, b = n[k], n[k - 1]
        total += Fraction(a * a + a * b + b * b, 2 * (a + b))
        if 0 < k < 7:
            switches.append(Fraction(k) + Fraction(b, a + b))
    t_switches = [s / 2 - 2 for s in switches]  # cell units s = 2(x1+x2) + 4
    return total / 16, t_switches


def labels(x, task):
    if task == "dense-xor":
        return (x[:, 0] * x[:, 1] < 0).astype(np.int8)
    cell = np.clip(np.floor((x + 1.0) * 2.0).astype(np.int64), 0, 3)
    return ((cell[:, 0] + cell[:, 1]) % 2).astype(np.int8)


def sinusoid_ceiling():
    """Best rule of the form sin(a*(x1+x2) + c) > beta on the checkerboard (CuPy on the GPU)."""
    import cupy as cp
    t, (d0, d1) = projected_densities("checkerboard", 45.0, 400001)
    tsum = cp.asarray(t * np.sqrt(2.0))          # unit-normal coordinate -> x1 + x2
    d0, d1 = cp.asarray(d0), cp.asarray(d1)
    total = float((d0 + d1).sum())

    def acc_both(a, c, beta):
        rule = cp.sin(a * tsum + c) > beta
        hit1 = float((d1 * rule).sum() + (d0 * ~rule).sum()) / total
        return max(hit1, 1.0 - hit1)

    def neg(p):
        return -acc_both(*p)

    starts = [(a, c, 0.0) for a in np.linspace(3.0, 9.0, 61) for c in np.linspace(0, 2 * np.pi, 13)]
    start = min(starts, key=neg)
    res = minimize(neg, start, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    natural = max(acc_both(2 * np.pi, c, b) for c in np.linspace(0, 2 * np.pi, 361) for b in (-0.1, 0.0, 0.1))
    return {"best_sinusoid_accuracy": -res.fun, "best_sinusoid_period_in_x1_plus_x2": 2 * np.pi / abs(res.x[0]),
            "best_sinusoid_threshold": float(res.x[2]), "natural_period_stripes_accuracy": natural}


# ---------------------------------------------------------------- re-fits
def refit(seeds, device, grid_n):
    import sys
    import torch

    sys.path.insert(0, str(HERE))
    import activation_zoo_single_neuron as zoo

    g = (np.arange(grid_n) + 0.5) / grid_n * 2 - 1
    grid = np.stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")], 1)
    out = []
    for task, profile, p1, p2 in REFITS:
        ds = zoo.prepare_dataset(task)
        opts = dict(dtype=torch.float32, device=device)
        sched = torch.tensor(zoo.build_minibatch_schedule(ds, 3500, 256), device=device)
        fit = zoo.BatchedPairFit(((zoo.ACTIVATIONS[p1], zoo.ACTIVATIONS[p2]),), tuple(range(seeds)), 3500, 0.02,
                                 device, torch.tensor(ds.train_x, **opts), torch.tensor(ds.train_y, **opts),
                                 dtype="float32", initialization=profile, schedule=sched)
        for step in range(3500):
            fit.load_minibatch(step)
            fit.step()
        gy = torch.tensor(labels(grid, task), device=device).bool()
        with torch.no_grad():
            lg, _, _ = fit.forward_on(torch.tensor(ds.test_x, **opts))
            test_acc = ((lg >= 0) == torch.tensor(ds.test_y, device=device).bool()).double().mean(1).cpu().numpy()
            hits = torch.zeros(seeds, dtype=torch.float64, device=device)
            for i in range(0, len(grid), 250_000):
                lg, _, _ = fit.forward_on(torch.tensor(grid[i:i + 250_000], **opts))
                hits += ((lg >= 0) == gy[i:i + 250_000]).double().sum(1)
            pop = (hits / len(grid)).cpu().numpy()
        npz = np.load(SWEEP / f"round0{3 if task == 'checkerboard' else 2}_{task}_{profile}_float32.npz")
        sweep = npz["accuracy"][list(npz["entry_name"]).index(f"{p1} × {p2}"), :seeds]
        prm = fit.params.detach().cpu().numpy()
        out.append({
            "task": task, "profile": profile, "pair": f"{p1} × {p2}", "seeds": seeds,
            "status_ok": int((fit.status == 0).sum()),
            "refit_heldout_mean": float(test_acc.mean()), "sweep_heldout_mean": float(sweep.mean()),
            "max_abs_refit_minus_sweep_pp": float(100 * np.abs(test_acc - sweep).max()),
            "population_mean": float(pop.mean()), "population_min": float(pop.min()), "population_max": float(pop.max()),
            "projection_angle_deg_mean": float((np.degrees(np.arctan2(prm[:, 1], prm[:, 0])) % 180).mean()),
            "final_abs_omega_max": float(np.abs(prm[:, 3]).max()),
            "seed0_params_w1_w2_c_omega_phi_b": [float(v) for v in prm[0]],
        })
        r = out[-1]
        print(f"{r['pair']:28s} {task:12s} {profile:13s} held-out {100*r['refit_heldout_mean']:.2f}% "
              f"(sweep {100*r['sweep_heldout_mean']:.2f}%, max diff {r['max_abs_refit_minus_sweep_pp']:.2f} pp) | "
              f"population {100*r['population_mean']:.3f}% [{100*r['population_min']:.3f}, {100*r['population_max']:.3f}] | "
              f"|omega| max {r['final_abs_omega_max']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--grid", type=int, default=4000)
    args = ap.parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    exact, t_switches = exact_checkerboard_diagonal()
    print(f"checkerboard diagonal ceiling = {exact} = {float(exact):.6f}; switch points in x1+x2: {[str(s) for s in t_switches]}")
    sweep = {}
    for task in ("dense-xor", "checkerboard"):
        grid = np.round(np.arange(0.01, 45.0001, 0.01), 2)
        accs = np.concatenate([bayes_accuracy_sweep(task, grid[i:i + 500], 60001, device) for i in range(0, len(grid), 500)])
        sweep[task] = {"argmax_deg": float(grid[accs.argmax()]), "max": float(accs.max()),
                       "at_deg": {str(a): bayes_accuracy(task, a, 400001) for a in (30, 40, 43, 44, 44.5, 45)}}
        print(f"{task}: angle sweep max {100*accs.max():.4f}% at {grid[accs.argmax()]:.2f} deg")

    rng = np.random.default_rng(110514)  # identical to prepare_dataset() for dense-xor/checkerboard
    tr_x, te_x = rng.uniform(-1, 1, (3072, 2)), rng.uniform(-1, 1, (10000, 2))
    t_cut = np.array([float(s) for s in t_switches])
    draw = {}
    for name, x in (("train_3072", tr_x), ("heldout_10000", te_x)):
        strip = (np.abs(x.sum(1)) < 2 / 3).astype(np.int8)
        checker = (np.searchsorted(t_cut, x.sum(1)) % 2).astype(np.int8)
        draw[name] = {"dense_xor_optimal_strip": float((strip == labels(x, "dense-xor")).mean()),
                      "checkerboard_optimal_rule": float((checker == labels(x, "checkerboard")).mean())}
    print("optimal rules on the sweep's own draws:", json.dumps(draw))
    sin = sinusoid_ceiling()
    print("single-sinusoid stripes:", json.dumps(sin))
    fits = refit(args.seeds, device, args.grid)

    result = {"checkerboard_diagonal_exact": str(exact), "checkerboard_diagonal_float": float(exact),
              "checkerboard_switch_points_x1_plus_x2": [str(s) for s in t_switches],
              "dense_xor_exact": "5/6", "angle_sweep": sweep, "optimal_rules_on_sweep_draws": draw,
              "checkerboard_sinusoid": sin, "refits": fits, "device": device}
    (HERE / "data" / "single_projection_ceilings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote data/single_projection_ceilings.json")


if __name__ == "__main__":
    main()
