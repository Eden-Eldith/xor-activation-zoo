#!/usr/bin/env python3
"""Stream a Wiggle Zoo trials.jsonl (any size) and write small per-pair tables you can upload.

    python zoo_trials_extract.py path/to/trials.jsonl [--settings settings.json] [--zoo wiggle_activation_zoo.py]

Writes next to trials.jsonl:
  zoo_modes.csv      one row per pair: how every fit ended, which route the solves used,
                     the collapse-trap check, and trapped-at-init vs collapsed cross-tab
  zoo_params.csv     one row per pair x end mode: 5/50/95th percentiles of the final parameters
  zoo_global.txt     totals over the whole run

Reads one line (one pair) at a time, so memory stays small. It is JSON-parsing bound and
uses one CPU core; nothing here needs the GPU. If `orjson` is installed it is used (2-3x faster).

End modes per fit:
  solved_solid   4/4 correct and every row |logit| >= 0.1
  solved_knife   4/4 correct but some row |logit| < 0.1 (sits on the decision line)
  collapse       |w1|+|w2| < 1e-3: inputs switched off, every row identical
  acc_0.75 / acc_0.50 / acc_0.25 / acc_0.00   valid but wrong on 1/2/3/4 rows (not collapsed)
  domain_part1 / domain_part2 / nonfinite_*    failed runs, by stage

Route of each solved fit (h(z) = Part1(omega*z+phi) * Part2(z), a = h + b):
  root   the sign of h alone already gives XOR (the two factors' zero-crossings do the work, b not needed)
  bias   h has one sign on all rows (or the wrong pattern) and the threshold b makes the split
  layout well = the 1-rows sit outside the 0-rows along z; bump = the 1-rows sit inside

Collapse trap (exact second-order condition at w = 0, p = 1/2):
  the collapsed point is a local minimum in the two weight modes iff |h''(c)| <= h'(c)^2.
  trap_holds / trap_violated count collapsed fits that satisfy / break it (finite differences,
  so pole or kink neighbours can show up as violations).
  If PyTorch and wiggle_activation_zoo.py are importable, the exact starting parameters of every
  seed are rebuilt and trapped-at-init is cross-tabbed against the outcome.
"""
import argparse, csv, json, math, sys
from pathlib import Path
from collections import Counter, defaultdict

# ---- numpy copy of the zoo catalogue (same 64 functions, real domains) ----
import numpy as np
from scipy.special import erf
pi=np.pi
def sp(x): return np.logaddexp(0,x)
def sech(x): d=np.exp(-np.abs(x)); return 2*d/(1+d*d)
def bump(x):
    inside=np.abs(x)<1; den=np.where(inside,1-x*x,1.0)
    return np.where(inside,np.exp(1-1/den),0.0)
SA,SL=1.6732632423543772,1.0507009873554805
ALL=lambda x: np.isfinite(x)
F={
"Identity":(lambda x:x,None),"Square":(lambda x:x*x,None),"Cube":(lambda x:x**3,None),
"Absolute":(np.abs,None),"Smooth absolute":(lambda x:np.hypot(x,1)-1,None),
"Reciprocal":(lambda x:1/x,lambda x:x!=0),"Square root":(np.sqrt,lambda x:x>=0),
"Signed log1p":(lambda x:np.sign(x)*np.log1p(np.abs(x)),None),"Constant 1":(lambda x:x*0+1,None),
"Sin":(np.sin,None),"Cos":(np.cos,None),"Tan":(np.tan,None),"Arctan":(np.arctan,None),
"Arcsin":(np.arcsin,lambda x:np.abs(x)<=1),"Arccos":(np.arccos,lambda x:np.abs(x)<=1),
"Sinc":(lambda x:np.sinc(x/pi),None),"Chirp":(lambda x:np.sin(x*x),None),
"Triangle":(lambda x:1-4*np.abs(np.mod(x/(2*pi)+0.25,1)-0.5),None),
"Sawtooth":(lambda x:2*np.mod(x/(2*pi)+0.5,1)-1,None),
"Sinh":(np.sinh,None),"Cosh":(np.cosh,None),"Tanh":(np.tanh,None),
"Sinh × cosh":(lambda x:np.sinh(x)*np.cosh(x),None),"Sinh squared":(lambda x:np.sinh(x)**2,None),
"Sech":(sech,None),"Csch":(lambda x:1/np.sinh(x),lambda x:x!=0),"Coth":(lambda x:1/np.tanh(x),lambda x:x!=0),
"Coth (floored)":(lambda x:1/np.where(np.tanh(x)<0,-np.maximum(np.abs(np.tanh(x)),1e-3),np.maximum(np.abs(np.tanh(x)),1e-3)),None),
"Arsinh":(np.arcsinh,None),"Arcosh":(np.arccosh,lambda x:x>=1),"Artanh":(np.arctanh,lambda x:np.abs(x)<1),
"Sigmoid":(lambda x:1/(1+np.exp(-x)),None),"Hard sigmoid":(lambda x:np.clip(0.2*x+0.5,0,1),None),
"Hard sigmoid (PyTorch)":(lambda x:np.clip(x/6+0.5,0,1),None),"Hard tanh":(lambda x:np.clip(x,-1,1),None),
"Softsign":(lambda x:x/(1+np.abs(x)),None),"Error function":(erf,None),
"Logit":(lambda x:np.log(x/(1-x)),lambda x:(x>0)&(x<1)),"Step":(lambda x:(x>=0)*1.0,None),"Sign":(np.sign,None),
"ReLU":(lambda x:np.maximum(x,0),None),"Leaky ReLU":(lambda x:np.where(x>=0,x,0.01*x),None),
"ReLU6":(lambda x:np.clip(x,0,6),None),"Squared ReLU":(lambda x:np.maximum(x,0)**2,None),
"ELU":(lambda x:np.where(x>0,x,np.expm1(np.minimum(x,0))),None),
"CELU":(lambda x:np.maximum(x,0)+np.minimum(0,0.5*np.expm1(np.minimum(x,0)/0.5)),None),
"SELU":(lambda x:SL*np.where(x>0,x,SA*np.expm1(np.minimum(x,0))),None),
"GELU":(lambda x:0.5*x*(1+erf(x/np.sqrt(2))),None),"SiLU":(lambda x:x/(1+np.exp(-x)),None),
"Mish":(lambda x:x*np.tanh(sp(x)),None),"Hard swish":(lambda x:x*np.clip(x/6+0.5,0,1),None),
"Softplus":(sp,None),"Exp":(np.exp,None),"Expm1":(np.expm1,None),
"Log":(np.log,lambda x:x>0),"Log1p":(np.log1p,lambda x:x>-1),"Log barrier":(lambda x:-np.log(2-x),lambda x:x<2),
"Gaussian":(lambda x:np.exp(-x*x),None),"Laplace":(lambda x:np.exp(-np.abs(x)),None),
"Cauchy":(lambda x:1/(1+x*x),None),"Ricker":(lambda x:(1-np.clip(x,-100,100)**2)*np.exp(-0.5*np.clip(x,-100,100)**2),None),
"Gaussian cosine":(lambda x:np.exp(-x*x)*np.cos(x),None),"Tent":(lambda x:np.maximum(0,1-np.abs(x)),None),
"Compact bump":(bump,None),
}
def ev(name,x):
    f,dom=F[name]
    with np.errstate(all='ignore'):
        v=f(x)
        ok=np.isfinite(x)&np.isfinite(v)
        if dom is not None: ok&=dom(x)
    return np.where(ok,v,np.nan)

try:
    import orjson
    loads = orjson.loads
except ImportError:
    loads = json.loads

XOR_Y = (0, 1, 1, 0)
MODES = ("solved_solid", "solved_knife", "collapse", "acc_0.75", "acc_0.50", "acc_0.25", "acc_0.00",
         "domain_part1", "domain_part2", "nonfinite_projection", "nonfinite_part1", "nonfinite_part2",
         "nonfinite_loss", "nonfinite_gradient", "other")

def h_vals(n1, n2, om, ph, z):
    z = np.asarray(z, dtype=float)
    return ev(n1, om * z + ph) * ev(n2, z)

def derivs(n1, n2, om, ph, z, eps=1e-4):
    zz = np.array([z - eps, z, z + eps])
    h = h_vals(n1, n2, om, ph, zz)
    return (h[2] - h[0]) / (2 * eps), (h[2] - 2 * h[1] + h[0]) / eps ** 2

def trapped_many(n1, n2, om, ph, c, eps=1e-4):
    zz = np.stack([c - eps, c, c + eps])
    h = ev(n1, om * zz + ph) * ev(n2, zz)
    d1 = (h[2] - h[0]) / (2 * eps); d2 = (h[2] - 2 * h[1] + h[0]) / eps ** 2
    ok = np.isfinite(d1) & np.isfinite(d2)
    return np.where(ok, np.abs(d2) <= d1 * d1 * (1 + 1e-3) + 1e-6, False), ok

def trapped(n1, n2, om, ph, c):
    d1, d2 = derivs(n1, n2, om, ph, c)
    if not (math.isfinite(d1) and math.isfinite(d2)):
        return None
    return abs(d2) <= d1 * d1 * (1 + 1e-3) + 1e-6

def end_mode(t):
    st = t["status"]
    if st == "domain":
        return "domain_part1" if t.get("stage") == "part1" else "domain_part2"
    if st == "nonfinite":
        return "nonfinite_" + str(t.get("stage"))
    if st != "ok":
        return "other"
    p = t["parameters"]
    if t["accuracy"] == 1.0:
        return "solved_solid" if min(abs(2 * a) for a in t["a"]) >= 0.1 else "solved_knife"
    if abs(p["w1"]) + abs(p["w2"]) < 1e-3:
        return "collapse"
    return "acc_%.2f" % t["accuracy"]

def route_and_layout(n1, n2, t):
    p, z = t["parameters"], t["z"]
    h = h_vals(n1, n2, p["omega"], p["phi"], z)
    if not np.all(np.isfinite(h)):
        return None, None
    s = h >= 0
    route = "root" if (s[1] and s[2] and not s[0] and not s[3]) else "bias"
    m = (z[0] + z[3]) / 2
    layout = "well" if abs(z[1] - m) > abs(z[0] - m) else "bump"
    return route, layout

def pct(values, q):
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    if not v:
        return ""
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return f"{v[lo] + (v[hi] - v[lo]) * (k - lo):.6g}"

def load_inits(args, trials_path):
    """Rebuild exact starting parameters with the zoo's own initial_parameters()."""
    try:
        import importlib.util, torch
        zoo_path = Path(args.zoo) if args.zoo else Path(__file__).with_name("wiggle_activation_zoo.py")
        spec = importlib.util.spec_from_file_location("wiggle_zoo_module", zoo_path)
        zoo = importlib.util.module_from_spec(spec); spec.loader.exec_module(zoo)
        settings_path = Path(args.settings) if args.settings else trials_path.with_name("settings.json")
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        profile, seeds = settings["initialization"], settings["seeds"]
        inits = [zoo.initial_parameters(torch, s, profile).tolist() for s in range(seeds)]
        print(f"Rebuilt {seeds} starting points ({profile} init) from {zoo_path.name}")
        return np.array(inits, dtype=float)
    except Exception as error:
        print(f"Trapped-at-init columns skipped ({type(error).__name__}: {error})")
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials")
    ap.add_argument("--settings", help="settings.json (default: next to trials.jsonl)")
    ap.add_argument("--zoo", help="wiggle_activation_zoo.py (default: next to this script)")
    args = ap.parse_args()
    trials_path = Path(args.trials)
    out_dir = trials_path.parent
    inits = load_inits(args, trials_path)

    mode_cols = list(MODES)
    extra = ["route_root", "route_bias", "layout_well", "layout_bump", "trap_holds", "trap_violated",
             "init_trapped", "init_trapped_collapsed", "init_free", "init_free_collapsed",
             "median_min_abs_logit_solved", "wrong_row_00", "wrong_row_01", "wrong_row_10", "wrong_row_11"]
    param_fields = ("omega", "phi", "w_abs", "c", "b", "loss")
    totals = Counter()
    with open(out_dir / "zoo_modes.csv", "w", newline="", encoding="utf-8") as f_modes, \
         open(out_dir / "zoo_params.csv", "w", newline="", encoding="utf-8") as f_params:
        wm = csv.writer(f_modes); wm.writerow(["pair_id", "part1", "part2", "seeds"] + mode_cols + extra)
        wp = csv.writer(f_params)
        wp.writerow(["pair_id", "part1", "part2", "mode", "n"] + [f"{k}_{q}" for k in param_fields for q in ("p05", "p50", "p95")])
        with open(trials_path, "rb") as f:
            for n_line, line in enumerate(f, 1):
                d = loads(line)
                n1, n2 = d["part1"], d["part2"]
                modes = Counter(); ex = Counter(); margins = []
                if inits is not None:
                    I = inits
                    tr0_all, ok0_all = trapped_many(n1, n2, I[:, 3], I[:, 4], I[:, 2] + (I[:, 0] + I[:, 1]) / 2)
                params = defaultdict(lambda: defaultdict(list))
                for t in d["trials"]:
                    m = end_mode(t); modes[m] += 1
                    p = t["parameters"]
                    if t["status"] == "ok":
                        rec = params[m]
                        for k in ("omega", "phi", "c", "b"):
                            rec[k].append(p[k])
                        rec["w_abs"].append(abs(p["w1"]) + abs(p["w2"]))
                        rec["loss"].append(t["loss"])
                    if m.startswith("solved"):
                        margins.append(min(abs(2 * a) for a in t["a"]))
                        r, lay = route_and_layout(n1, n2, t)
                        if r:
                            ex["route_" + r] += 1; ex["layout_" + lay] += 1
                    elif m.startswith("acc_"):
                        for i, (pred, y) in enumerate(zip(t["predictions"], XOR_Y)):
                            if pred != y:
                                ex["wrong_row_" + ("00", "01", "10", "11")[i]] += 1
                    if m == "collapse":
                        tr = trapped(n1, n2, p["omega"], p["phi"], p["c"])
                        if tr is not None:
                            ex["trap_holds" if tr else "trap_violated"] += 1
                    if inits is not None and t["status"] == "ok":
                        tr0 = bool(tr0_all[t["seed"]]) if ok0_all[t["seed"]] else None
                        if tr0 is not None:
                            key = "init_trapped" if tr0 else "init_free"
                            ex[key] += 1
                            if m == "collapse":
                                ex[key + "_collapsed"] += 1
                margins.sort()
                med = f"{margins[len(margins) // 2]:.6g}" if margins else ""
                wm.writerow([d["pair_id"], n1, n2, len(d["trials"])] + [modes[k] for k in mode_cols]
                            + [ex[k] for k in extra[:-5]] + [med] + [ex[k] for k in extra[-4:]])
                for m, rec in params.items():
                    wp.writerow([d["pair_id"], n1, n2, m, len(rec["loss"])]
                                + [pct(rec[k], q) for k in param_fields for q in (0.05, 0.5, 0.95)])
                totals.update(modes); totals.update(ex)
                if n_line % 256 == 0:
                    print(f"{n_line} pairs read", flush=True)
    fits = sum(totals[k] for k in MODES)
    lines = [f"pairs {n_line}", f"fits {fits}"] + [f"{k:24} {totals[k]:>10}  {100 * totals[k] / fits:6.2f}%" for k in MODES] \
            + [f"{k:24} {totals[k]:>10}" for k in extra if not k.startswith("median")]
    (out_dir / "zoo_global.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); print(f"Wrote zoo_modes.csv, zoo_params.csv, zoo_global.txt in {out_dir}")

if __name__ == "__main__":
    main()
