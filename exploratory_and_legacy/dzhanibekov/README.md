# Dzhanibekov neuron: decoupled waves and harder XOR

**Update:** 19 November 2026  
**Context:** Correction to the original `dzhanibekov_xor.py` single-neuron experiment and to the synchronised, 2π-period-normalised waveform plot.

## What changed

**1. Natural Jacobi periods are restored.** For physical Jacobi waveforms, `sn(u|m)` has full period `4K(m)` (where `K(m)` is the complete elliptic integral of the first kind). The previous script evaluated `sn((2K/π)*u|m)`, forcing the full period to `2π` for all `m`. In the patched single-neuron script, `--period-mode physical` is now the default; `--period-mode normalised` reproduces the old calculation. The plot also displays independent, explicitly labelled *illustrative phase offsets*, rather than setting all waves to phase zero.

**2. The harder XOR model now has independently projected waves.** An earlier three-phase comparison was accidentally restricted to one shared affine projection, preventing the different waves from carving independent decision surfaces. The `dzhanibekov_xor_decoupled.py` experiment now uses:

```
z_k(x) = w[k,0]*x1 + w[k,1]*x2 + c[k]
a(x) = beta + sum(k=0..2) A[k] * sn(omega[k]*z_k + phi[k] | m[k]) * tanh(z_k)
logit(x) = 2*a(x)
```

with independently learned `(w[k,0], w[k,1], c[k], omega[k], phi[k], A[k])` for every component: **19 trainable parameters including `beta`**. `sn(u|0) = sin(u)`. The mixed bank uses `m=[0,.9,.99]`; comparison models use three pure sine waves, three sn(.9), three sn(.99), mixed Jacobi with normalised periods, and a 13-effective-parameter shared-projection control. All candidate models receive the same pre-generated random initial parameter arrays and the same minibatches for each seed.

**Research distinction:** Period-normalising a wave is *not* an expressivity restriction when each branch learns unconstrained `omega` and `phi` — those scalings can be absorbed into the learned parameters. Natural periods matter for their physical interpretation, the plot, and the optimisation parameterisation. The important **geometric capacity difference** for 2D XOR is giving branches independent projections `z_k`.

## Exact 4×4 checkerboard construction

For either `m=.9` or `m=.99`, let `K=ellipk(m)` and define **two independent, ungated Jacobi waves**:

```
F(x,y) = sn(K + 4*K*(x+y) | m) - sn(K + 4*K*(x-y) | m)
y_hat = 1 if F(x,y) > 0 else 0
```

On a continuous `[-1,1]²` domain, the target is alternating parity across four equal-width bins on each axis. The resulting decision boundary follows the 4×4 checkerboard (apart from boundary conventions exactly on separating grid lines). The code tests 200,000 independent random points for each `m` in `[0,.9,.99]` and obtained **200,000/200,000 correct for all three**. This is a **hand-constructed representational witness**, not the output of random-initialisation gradient training.

An almost identical **gated** solution fits the 19-parameter three-wave architecture: set `z1=x+y+10`, `z2=x-y+10`, `omega1=omega2=4*K`, `phi1=phi2=K-40*K`, `A1=1`, `A2=-1`, `A3=0`, `beta=0`. The `tanh(z)` factors are essentially 1 in this domain; the gated version also classified all 200,000 points correctly in the numerical sample (not an assertion of exact equality right on mathematical bin boundaries).

## Train-from-random benchmark: newly defined datasets

Five matched seeds, **900 Adam steps**, learning rate `.03`, batch size 256, FP32 on CPU. 3,072 fixed random training points and **10,000 held-out** continuous points for each of two tasks. Dense XOR label is `x1*x2 < 0`; 4×4 checkerboard label is XOR of the two four-bin parity indices. These definitions, initialization and training settings are explicit in the source; results are **not claimed to duplicate** the 14–15 November earlier benchmark.

| Model | Continuous XOR mean accuracy | 4×4 checkerboard mean accuracy |
|---|---:|---:|
| Single Wiggle gate | 76.05% | 60.02% |
| Three mixed waves, **shared projection** | 82.74% | 63.35% |
| Three independent sine waves | 90.67% | 64.91% |
| Independent mixed, **normalised periods** | 93.03% | **70.44%** |
| Independent mixed, **natural periods** | 92.24% | 69.79% |
| Independent sn(.90) ×3, natural | **97.20%** | 62.82% |
| Independent sn(.99) ×3, natural | 95.29% | 62.18% |

A key distinction: **representability** of exact 4×4 parity is established by the construction; **optimisation reliability from random initialisations** is measured by the training runs. The random-trained models do *not* yet consistently reach the exact construction on the checkerboard. Five seeds are a preliminary benchmark, not a final reliability estimate.

## Commands

```bash
# Corrected original single-wave XOR zoo, natural Jacobi periods by default
python dzhanibekov_xor.py --period-mode physical --seeds 1000 --steps 7000 --lr 0.015 --fp64

# To reproduce the earlier normalised-period single-wave experiment
python dzhanibekov_xor.py --period-mode normalised --seeds 1000 --steps 7000 --lr 0.015 --fp64

# New THREE independently projected waves + harder XOR tests (the included dataset)
python dzhanibekov_xor_decoupled.py --task both --seeds 5 --steps 900 --lr 0.03 --batch-size 256 --terms 16

# Optional: higher precision, longer training for independent-wave experiments
python dzhanibekov_xor_decoupled.py --task both --seeds 1000 --steps 7000 --lr 0.015 --fp64 --terms 24
```

The script selects CUDA automatically if PyTorch reports CUDA availability, otherwise uses CPU. It outputs `summary.json`, per-task `results.json` and `all_seeds.csv`, corrected natural wave plot, training decision surfaces, and an exact checkerboard construction plot.

## Contents

- `dzhanibekov_xor.py`: patched drop-in single-wave experiment with `--period-mode` switch.
- `dzhanibekov_xor_decoupled.py`: complete three-branch model, shared/sine/elliptic controls, dense XOR and 4×4 parity, analytic constructions, and plotted decision maps.
- `original/`: unmodified original baseline script and the user's previous **1000-seed** results for comparison.
- `results/`: new reproducible **five-seed** training results and checkerboard construction checks.
- `plots/`: natural unsynchronised waves, exact checkerboard, and learned boundaries.
- `dzhanibekov_decoupled_release_run.log`: textual benchmark output.

Verification: the patched single-wave script run with `--period-mode normalised` produced exactly the same successes and losses as the original in a 5-seed/200-step spot check.
