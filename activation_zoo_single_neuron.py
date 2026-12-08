"""CUDA engine for the single-output activation and neuron benchmark.

The primitive catalogue and vectorized pair engine descend from
wiggle_activation_zoo_with_ranking.py. This engine uses one fitted batch at a
time and only exports per-seed metrics. It has no GUI or dataset indexing side
effects and does not dispatch jobs.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


TASK_IDS = ("four-point", "dense-xor", "checkerboard", "rrf-ltr")
INITIALIZATION_PROFILES = ("unit", "positive-wide", "signed")
PRECISIONS = ("float32", "float64")
JACOBI_FOURIER_TERMS = 16
CUDA_CHECK_INTERVAL = 25
RRF_CHANNEL_NAMES = ("TF-IDF Cosine", "Fuzzy (Char-3g)", "BM25", "Jaccard")
XOR_INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
XOR_TARGETS = (0, 1, 1, 0)
DEFAULT_RANKING_INPUTS = Path(__file__).resolve().parent / "data" / "ranking_inputs.npz"
_JACOBI_TENSOR_CACHE: dict[tuple[Any, ...], tuple[Any, float, Any]] = {}


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True when an exception represents a CUDA out-of-memory error."""
    name = type(exc).__name__
    if "OutOfMemoryError" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "alloc" in msg)


def elliptic_k_agm(m: float) -> float:
    """Exact complete elliptic integral K(m) via Gauss AGM (zero SciPy overhead)."""
    if m == 0.0:
        return math.pi / 2.0
    if not (0.0 <= m < 1.0):
        raise ValueError(f"Elliptic parameter m must satisfy 0 <= m < 1, got {m}")
    a = 1.0
    b = math.sqrt(1.0 - m)
    # Quadratic convergence reaches float64 machine precision in <= 8 iterations.
    for _ in range(10):
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        a, b = a_next, b_next
        if abs(a - b) <= 1e-15 * a:
            break
    return math.pi / (2.0 * a)


def jacobi_fourier_series(m: float, terms: int = JACOBI_FOURIER_TERMS) -> tuple[np.ndarray, float, float]:
    """Return (coefficients, angle_scale, natural_period) for Jacobi sn(u | m).

    sn(u | m) = sum_{n=0}^{terms-1} coeff[n] * sin((2n + 1) * (pi / (2*K(m))) * u).
    Natural physical period is 4 * K(m).
    """
    if m == 0.0:
        coeff = np.zeros(terms, dtype=np.float64)
        coeff[0] = 1.0
        return coeff, 1.0, 2.0 * math.pi
    k_val = elliptic_k_agm(m)
    k_comp = elliptic_k_agm(1.0 - m)
    nome_q = math.exp(-math.pi * k_comp / k_val)
    n = np.arange(terms, dtype=np.float64)
    coeff = (2.0 * math.pi / (math.sqrt(m) * k_val)) * (nome_q ** (n + 0.5)) / (1.0 - nome_q ** (2.0 * n + 1.0))
    return coeff, math.pi / (2.0 * k_val), 4.0 * k_val


def evaluate_jacobi_sn(torch, x, m: float, normalised: bool = False, terms: int = JACOBI_FOURIER_TERMS):
    """Differentiable Jacobi sn(u | m) using cached device-resident Fourier coefficients."""
    key = (m, normalised, terms, str(x.device), x.dtype)
    cached = _JACOBI_TENSOR_CACHE.get(key)
    if cached is None:
        coeff_np, scale, _ = jacobi_fourier_series(m, terms)
        eff_scale = 1.0 if normalised else scale
        coeff_t = torch.tensor(coeff_np, device=x.device, dtype=x.dtype)
        harmonics_t = torch.arange(1, 2 * terms, 2, device=x.device, dtype=x.dtype)
        cached = (coeff_t, eff_scale, harmonics_t)
        _JACOBI_TENSOR_CACHE[key] = cached
    coeff_t, eff_scale, harmonics_t = cached
    scaled = x * eff_scale
    return (torch.sin(scaled.unsqueeze(-1) * harmonics_t) * coeff_t).sum(dim=-1)


# =============================================================================
# PRIMITIVE ACTIVATION CATALOGUE (PART 1 × PART 2 WIGGLE PAIRS)
# =============================================================================

ActivationFunction = Callable[[Any, Any], Any]


@dataclass(frozen=True)
class ActivationSpec:
    name: str
    category: str
    formula: str
    function: ActivationFunction
    domain: str = "All real x"
    domain_check: Optional[ActivationFunction] = None

    def evaluate(self, torch, x):
        """Evaluate the displayed formula without implicit domain clipping."""
        return self.function(torch, x)

    def valid_mask(self, torch, x):
        """Return an elementwise mask for finite inputs in the real domain."""
        finite = torch.isfinite(x)
        if self.domain_check is None:
            return finite
        return finite & self.domain_check(torch, x)


def _zoo_signed_floor(torch, x, floor: float = 1e-3):
    return torch.where(x < 0, -x.abs().clamp_min(floor), x.abs().clamp_min(floor))


def _zoo_sech(torch, x):
    decaying = torch.exp(-x.abs())
    return 2 * decaying / (1 + decaying.square())


def _zoo_csch(torch, x):
    abs_x = x.abs()
    return 2 * x.sign() * torch.exp(-abs_x) / -torch.expm1(-2 * abs_x)


def _zoo_signed_log1p(torch, x):
    positive = x.clamp_min(0).log1p()
    negative = -(-x).clamp_min(0).log1p()
    return torch.where(x >= 0, positive, negative)


def _zoo_triangle(torch, x):
    return 1 - 4 * ((x / (2 * math.pi) + 0.25).remainder(1) - 0.5).abs()


def _zoo_tan_domain(torch, x):
    wide_x = x.to(torch.float64)
    pole_index = ((wide_x - math.pi / 2) / math.pi).round()
    pole = (pole_index * math.pi + math.pi / 2).to(x.dtype)
    return (x != pole) | (wide_x.abs() >= math.pi / torch.finfo(x.dtype).eps)


def _zoo_softplus(torch, x):
    return torch.logaddexp(torch.zeros_like(x), x)


def _zoo_bump(torch, x):
    inside = x.abs() < 1
    denominator = torch.where(inside, 1 - x.square(), torch.ones_like(x))
    return torch.where(inside, torch.exp(1 - denominator.reciprocal()), torch.zeros_like(x))


def _zoo_ricker(torch, x):
    squared = x.clamp(-100, 100).square()
    return (1 - squared) * torch.exp(-0.5 * squared)


_ACTIVATION_SPECS = (
    ActivationSpec("Identity", "Algebraic", "x", lambda t, x: x),
    ActivationSpec("Square", "Algebraic", "x²", lambda t, x: x.square()),
    ActivationSpec("Cube", "Algebraic", "x³", lambda t, x: x.pow(3)),
    ActivationSpec("Absolute", "Algebraic", "|x|", lambda t, x: x.abs()),
    ActivationSpec("Smooth absolute", "Algebraic", "√(1 + x²) − 1", lambda t, x: t.hypot(x, t.ones_like(x)) - 1),
    ActivationSpec("Reciprocal", "Algebraic", "1/x", lambda t, x: x.reciprocal(), "x ≠ 0", lambda t, x: x != 0),
    ActivationSpec("Square root", "Algebraic", "√x", lambda t, x: x.sqrt(), "x ≥ 0", lambda t, x: x >= 0),
    ActivationSpec("Signed log1p", "Algebraic", "sign(x)·log(1 + |x|)", _zoo_signed_log1p),
    ActivationSpec("Constant 1", "Algebraic", "1", lambda t, x: x * 0 + 1),
    ActivationSpec("Sin", "Trigonometric", "sin(x)", lambda t, x: x.sin()),
    ActivationSpec("Cos", "Trigonometric", "cos(x)", lambda t, x: x.cos()),
    ActivationSpec("Tan", "Trigonometric", "tan(x)", lambda t, x: x.tan(), "x ≠ π/2 + kπ", _zoo_tan_domain),
    ActivationSpec("Arctan", "Trigonometric", "arctan(x)", lambda t, x: x.atan()),
    ActivationSpec("Arcsin", "Trigonometric", "arcsin(x)", lambda t, x: x.asin(), "|x| ≤ 1", lambda t, x: x.abs() <= 1),
    ActivationSpec("Arccos", "Trigonometric", "arccos(x)", lambda t, x: x.acos(), "|x| ≤ 1", lambda t, x: x.abs() <= 1),
    ActivationSpec("Sinc", "Trigonometric", "sin(x)/x, with sinc(0) = 1", lambda t, x: t.sinc(x / math.pi)),
    ActivationSpec("Chirp", "Trigonometric", "sin(x²)", lambda t, x: t.sin(x.square())),
    ActivationSpec("Triangle", "Trigonometric", "triangle(x), period 2π", _zoo_triangle),
    ActivationSpec("Sawtooth", "Trigonometric", "2·frac(x/(2π) + ½) − 1", lambda t, x: 2 * (x / (2 * math.pi) + 0.5).remainder(1) - 1),
    ActivationSpec("Wiggle (sin·tanh)", "Trigonometric", "sin(x)·tanh(x)", lambda t, x: x.sin() * x.tanh()),
    ActivationSpec("Jacobi sn (m=0.90)", "Elliptic / Dzhanibekov", "sn(x | m=0.90), natural period 4K", lambda t, x: evaluate_jacobi_sn(t, x, 0.90, False)),
    ActivationSpec("Jacobi sn (m=0.99)", "Elliptic / Dzhanibekov", "sn(x | m=0.99), natural period 4K", lambda t, x: evaluate_jacobi_sn(t, x, 0.99, False)),
    ActivationSpec("Jacobi sn norm (m=0.90)", "Elliptic / Dzhanibekov", "sn((2K/π)x | m=0.90), period 2π", lambda t, x: evaluate_jacobi_sn(t, x, 0.90, True)),
    ActivationSpec("Jacobi sn norm (m=0.99)", "Elliptic / Dzhanibekov", "sn((2K/π)x | m=0.99), period 2π", lambda t, x: evaluate_jacobi_sn(t, x, 0.99, True)),
    ActivationSpec("Sinh", "Hyperbolic", "sinh(x)", lambda t, x: x.sinh()),
    ActivationSpec("Cosh", "Hyperbolic", "cosh(x)", lambda t, x: x.cosh()),
    ActivationSpec("Tanh", "Hyperbolic", "tanh(x)", lambda t, x: x.tanh()),
    ActivationSpec("Sinh × cosh", "Hyperbolic", "sinh(x)·cosh(x) = ½·sinh(2x)", lambda t, x: x.sinh() * x.cosh()),
    ActivationSpec("Sinh squared", "Hyperbolic", "sinh²(x)", lambda t, x: x.sinh().square()),
    ActivationSpec("Sech", "Hyperbolic", "1/cosh(x)", _zoo_sech),
    ActivationSpec("Csch", "Hyperbolic", "1/sinh(x)", _zoo_csch, "x ≠ 0", lambda t, x: x != 0),
    ActivationSpec("Coth", "Hyperbolic", "1/tanh(x)", lambda t, x: x.tanh().reciprocal(), "x ≠ 0", lambda t, x: x != 0),
    ActivationSpec("Coth (floored)", "Hyperbolic", "1/(signed floor of tanh(x) at 0.001)", lambda t, x: _zoo_signed_floor(t, x.tanh()).reciprocal()),
    ActivationSpec("Arsinh", "Hyperbolic", "arcsinh(x)", lambda t, x: x.asinh()),
    ActivationSpec("Arcosh", "Hyperbolic", "arccosh(x)", lambda t, x: x.acosh(), "x ≥ 1", lambda t, x: x >= 1),
    ActivationSpec("Artanh", "Hyperbolic", "arctanh(x)", lambda t, x: x.atanh(), "|x| < 1", lambda t, x: x.abs() < 1),
    ActivationSpec("Sigmoid", "Sigmoid and gates", "1/(1 + e^(−x))", lambda t, x: x.sigmoid()),
    ActivationSpec("Hard sigmoid", "Sigmoid and gates", "clip(0.2x + 0.5, 0, 1)", lambda t, x: (0.2 * x + 0.5).clamp(0, 1)),
    ActivationSpec("Hard sigmoid (PyTorch)", "Sigmoid and gates", "clip(x/6 + 0.5, 0, 1)", lambda t, x: t.nn.functional.hardsigmoid(x)),
    ActivationSpec("Hard tanh", "Sigmoid and gates", "clip(x, −1, 1)", lambda t, x: t.nn.functional.hardtanh(x)),
    ActivationSpec("Softsign", "Sigmoid and gates", "x/(1 + |x|)", lambda t, x: t.nn.functional.softsign(x)),
    ActivationSpec("Error function", "Sigmoid and gates", "erf(x)", lambda t, x: x.erf()),
    ActivationSpec("Logit", "Sigmoid and gates", "log(x/(1−x))", lambda t, x: t.logit(x), "0 < x < 1", lambda t, x: (x > 0) & (x < 1)),
    ActivationSpec("Step", "Sigmoid and gates", "1 if x ≥ 0, else 0", lambda t, x: (x >= 0).to(x.dtype) + x * 0),
    ActivationSpec("Sign", "Sigmoid and gates", "sign(x)", lambda t, x: x.sign()),
    ActivationSpec("Softplus", "Exponential and log", "log(1 + e^x)", _zoo_softplus),
    ActivationSpec("Exp", "Exponential and log", "e^x", lambda t, x: x.exp()),
    ActivationSpec("Expm1", "Exponential and log", "e^x − 1", lambda t, x: x.expm1()),
    ActivationSpec("Log", "Exponential and log", "log(x)", lambda t, x: x.log(), "x > 0", lambda t, x: x > 0),
    ActivationSpec("Log1p", "Exponential and log", "log(1 + x)", lambda t, x: x.log1p(), "x > −1", lambda t, x: x > -1),
    ActivationSpec("Log barrier", "Exponential and log", "−log(2 − x)", lambda t, x: -(2 - x).log(), "x < 2", lambda t, x: x < 2),
    ActivationSpec("Gaussian", "Localised responses", "e^(−x²)", lambda t, x: t.exp(-x.square())),
    ActivationSpec("Laplace", "Localised responses", "e^(−|x|)", lambda t, x: t.exp(-x.abs())),
    ActivationSpec("Cauchy", "Localised responses", "1/(1 + x²)", lambda t, x: (1 + x.square()).reciprocal()),
    ActivationSpec("Ricker", "Localised responses", "(1 − x²)e^(−x²/2)", _zoo_ricker),
    ActivationSpec("Gaussian cosine", "Localised responses", "e^(−x²)·cos(x)", lambda t, x: t.exp(-x.square()) * x.cos()),
    ActivationSpec("Tent", "Localised responses", "max(0, 1 − |x|)", lambda t, x: (1 - x.abs()).relu()),
    ActivationSpec("Compact bump", "Localised responses", "exp(1 − 1/(1 − x²)) if |x| < 1, else 0", _zoo_bump),
)

ACTIVATIONS = {spec.name: spec for spec in _ACTIVATION_SPECS}


def activation_names(category: str | None = None) -> tuple[str, ...]:
    """Return primitive activation names, optionally filtered by category."""
    return tuple(spec.name for spec in _ACTIVATION_SPECS if category is None or spec.category == category)


def activation_categories() -> tuple[str, ...]:
    """Return ordered unique primitive activation categories."""
    return tuple(dict.fromkeys(spec.category for spec in _ACTIVATION_SPECS))


# =============================================================================
# STANDALONE ACTIVATION REGISTRY (INDEPENDENT NON-MIX-AND-MATCH ARCHITECTURES)
# =============================================================================

@dataclass(frozen=True)
class StandaloneSpec:
    name: str
    category: str
    family: str
    formula: str
    params: dict[str, Any]


_STANDALONE_SPECS = (
    # --- Dzhanibekov Single-Wave (dzhanibekov_xor.py) ---
    StandaloneSpec("Dz Linear", "Dzhanibekov Single", "dz_single", "2·(z + β)", {"kind": "linear", "m": None, "gate": "one", "normalised": False}),
    StandaloneSpec("Dz Tanh", "Dzhanibekov Single", "dz_single", "2·(tanh(ωz + φ) + β)", {"kind": "tanh", "m": None, "gate": "one", "normalised": False}),
    StandaloneSpec("Dz Sin", "Dzhanibekov Single", "dz_single", "2·(sin(ωz + φ) + β)", {"kind": "sin", "m": None, "gate": "one", "normalised": False}),
    StandaloneSpec("Dz Sin × Tanh", "Dzhanibekov Single", "dz_single", "2·(sin(ωz + φ)·tanh(z) + β)", {"kind": "sin", "m": None, "gate": "tanh", "normalised": False}),
    StandaloneSpec("Dz Jacobi sn (m=0.90)", "Dzhanibekov Single", "dz_single", "2·(sn(ωz + φ | 0.90) + β)", {"kind": "sn", "m": 0.90, "gate": "one", "normalised": False}),
    StandaloneSpec("Dz Jacobi sn (m=0.90) × Tanh", "Dzhanibekov Single", "dz_single", "2·(sn(ωz + φ | 0.90)·tanh(z) + β)", {"kind": "sn", "m": 0.90, "gate": "tanh", "normalised": False}),
    StandaloneSpec("Dz Jacobi sn (m=0.99)", "Dzhanibekov Single", "dz_single", "2·(sn(ωz + φ | 0.99) + β)", {"kind": "sn", "m": 0.99, "gate": "one", "normalised": False}),
    StandaloneSpec("Dz Jacobi sn (m=0.99) × Tanh", "Dzhanibekov Single", "dz_single", "2·(sn(ωz + φ | 0.99)·tanh(z) + β)", {"kind": "sn", "m": 0.99, "gate": "tanh", "normalised": False}),
    StandaloneSpec("Dz Jacobi sn norm (m=0.90)", "Dzhanibekov Single", "dz_single", "2·(sn_2π(ωz + φ | 0.90) + β)", {"kind": "sn", "m": 0.90, "gate": "one", "normalised": True}),
    StandaloneSpec("Dz Jacobi sn norm (m=0.90) × Tanh", "Dzhanibekov Single", "dz_single", "2·(sn_2π(ωz + φ | 0.90)·tanh(z) + β)", {"kind": "sn", "m": 0.90, "gate": "tanh", "normalised": True}),
    StandaloneSpec("Dz Jacobi sn norm (m=0.99)", "Dzhanibekov Single", "dz_single", "2·(sn_2π(ωz + φ | 0.99) + β)", {"kind": "sn", "m": 0.99, "gate": "one", "normalised": True}),
    StandaloneSpec("Dz Jacobi sn norm (m=0.99) × Tanh", "Dzhanibekov Single", "dz_single", "2·(sn_2π(ωz + φ | 0.99)·tanh(z) + β)", {"kind": "sn", "m": 0.99, "gate": "tanh", "normalised": True}),

    # --- Dzhanibekov Three-Wave Decoupled (dzhanibekov_xor_decoupled.py) ---
    StandaloneSpec("Dz3 Single Wiggle", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + A₀·sin(ω₀z₀ + φ₀)·tanh(z₀))", {"mode": "single", "ms": (0.0, 0.0, 0.0), "normalised": False}),
    StandaloneSpec("Dz3 Shared Mix Natural", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sn(ω_k·z₀ + φ_k | m_k)·tanh(z₀)), m=(0,0.9,0.99)", {"mode": "shared", "ms": (0.0, 0.90, 0.99), "normalised": False}),
    StandaloneSpec("Dz3 Independent Sines", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sin(ω_k·z_k + φ_k)·tanh(z_k))", {"mode": "independent", "ms": (0.0, 0.0, 0.0), "normalised": False}),
    StandaloneSpec("Dz3 Independent Mix Normalised", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sn_2π(ω_k·z_k + φ_k | m_k)·tanh(z_k)), m=(0,0.9,0.99)", {"mode": "independent", "ms": (0.0, 0.90, 0.99), "normalised": True}),
    StandaloneSpec("Dz3 Independent Mix Natural", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sn(ω_k·z_k + φ_k | m_k)·tanh(z_k)), m=(0,0.9,0.99)", {"mode": "independent", "ms": (0.0, 0.90, 0.99), "normalised": False}),
    StandaloneSpec("Dz3 Independent Elliptic (m=0.90)", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sn(ω_k·z_k + φ_k | 0.90)·tanh(z_k))", {"mode": "independent", "ms": (0.90, 0.90, 0.90), "normalised": False}),
    StandaloneSpec("Dz3 Independent Elliptic (m=0.99)", "Dzhanibekov Three-Wave", "dz_decoupled", "2·(β + Σ A_k·sn(ω_k·z_k + φ_k | 0.99)·tanh(z_k))", {"mode": "independent", "ms": (0.99, 0.99, 0.99), "normalised": False}),

    # --- Multi-Phase Neurons (three_phase_xor_experiment.py & three_phase_ablation.py) ---
    StandaloneSpec("ThreePhase Single Wiggle", "Multi-Phase", "multi_phase", "g·sin(ωz + φ)·tanh(z) + b", {"mode": "single", "branches": 1, "offsets": (0.0, 0.0, 0.0)}),
    StandaloneSpec("ThreePhase Shared (120°)", "Multi-Phase", "multi_phase", "tanh(z)·Σ(r_k·sin(ωz+δ_k)+i_k·cos(ωz+δ_k)) + b", {"mode": "shared", "branches": 3, "offsets": (0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)}),
    StandaloneSpec("ThreePhase Independent (120°)", "Multi-Phase", "multi_phase", "Σ tanh(z_k)·(r_k·sin(ω_k·z_k+δ_k)+i_k·cos(ω_k·z_k+δ_k)) + b", {"mode": "independent", "branches": 3, "offsets": (0.0, -2.0 * math.pi / 3.0, -4.0 * math.pi / 3.0)}),
    StandaloneSpec("ThreePhase Independent (No Offsets)", "Multi-Phase", "multi_phase", "Σ tanh(z_k)·(r_k·sin(ω_k·z_k)+i_k·cos(ω_k·z_k)) + b", {"mode": "independent", "branches": 3, "offsets": (0.0, 0.0, 0.0)}),
    StandaloneSpec("TwoPhase Independent (180°)", "Multi-Phase", "multi_phase", "Σ_{k=1..2} tanh(z_k)·(r_k·sin(ω_k·z_k+δ_k)+i_k·cos(ω_k·z_k+δ_k)) + b", {"mode": "independent", "branches": 2, "offsets": (0.0, -math.pi, 0.0)}),

    # --- Scalar-output controls from the bio-inspired research programme ---
    StandaloneSpec("Simple Standard Neuron", "Bio-Inspired", "simple_neuron", "w·x + b", {"kind": "standard"}),
    StandaloneSpec("Bio Oscillating Neuron", "Bio-Inspired", "bio_single", "2·(sin(ωz+φ)·tanh(z)+b)", {"arch": "oscillating"}),
    StandaloneSpec("Bio Dendritic Neuron", "Bio-Inspired", "bio_single", "Four tanh compartments, learned lateral mixing, one oscillating soma", {"arch": "dendritic"}),
    StandaloneSpec("Bio Sparse Event Neuron", "Bio-Inspired", "bio_single", "Soft event input gate followed by a scalar affine logit", {"arch": "sparse"}),
    StandaloneSpec("Bio Hybrid Neuron", "Bio-Inspired", "bio_single", "Soft event input gate feeding one dendritic soma", {"arch": "hybrid"}),

    # --- Learning-to-Rank RRF (RFF-Tanh.py) ---
    StandaloneSpec("Learnable RRF-Tanh", "RRF Learning-to-Rank", "rrf", "tanh(α·Σ softmax(w)·s) / tanh(α)", {"curved": True}),
    StandaloneSpec("Learnable RRF-Linear", "RRF Learning-to-Rank", "rrf", "Σ softmax(w)·s (linear RRF fusion control)", {"curved": False}),

    # --- Full BioMLP (WiggleGPT v1.1 / V1-OLD model_bio.py: Dendritic -> SparseEvent -> c_proj) ---
    StandaloneSpec("Full BioMLP (Scalar)", "Bio-Inspired", "bio_single", "Dendritic oscillating soma (1ch) -> SparseEvent (gate+transform+osc) -> c_proj", {"arch": "biomlp_scalar"}),
    StandaloneSpec("Full BioMLP (4-Channel)", "Bio-Inspired", "bio_single", "Dendritic oscillating soma (4ch) -> SparseEvent (gate+transform+osc) -> c_proj", {"arch": "biomlp_4ch"}),
)

STANDALONE_MODELS = {spec.name: spec for spec in _STANDALONE_SPECS}


def standalone_names(category: str | None = None) -> tuple[str, ...]:
    """Return standalone activation names, optionally filtered by category."""
    return tuple(spec.name for spec in _STANDALONE_SPECS if category is None or spec.category == category)


def standalone_categories() -> tuple[str, ...]:
    """Return ordered unique standalone categories."""
    return tuple(dict.fromkeys(spec.category for spec in _STANDALONE_SPECS))


@dataclass(frozen=True)
class TaskDataset:
    task: str
    input_dim: int
    train_x: np.ndarray           # [N_train, D] float64
    train_y: np.ndarray           # [N_train] float64
    test_x: np.ndarray            # [N_test, D] float64
    test_y: np.ndarray            # [N_test] float64
    is_ltr: bool = False
    balanced_minibatch: bool = False
    test_query_slices: tuple[tuple[int, int, int], ...] = ()
    metadata: dict[str, Any] = None  # type: ignore[assignment]


def _compute_ltr_metrics_from_ranks(ranks_of_pos: np.ndarray) -> dict[str, float]:
    """Compute exact MRR, Recall@1/5/10, and nDCG@10 from per-query positive ranks."""
    n_queries = len(ranks_of_pos)
    if n_queries == 0:
        return {"mrr": 0.0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "ndcg_at_10": 0.0}
    finite = np.isfinite(ranks_of_pos) & (ranks_of_pos > 0)
    rr = np.where(finite, 1.0 / np.where(finite, ranks_of_pos, 1.0), 0.0)
    r1 = np.where(finite & (ranks_of_pos <= 1.0), 1.0, 0.0)
    r5 = np.where(finite & (ranks_of_pos <= 5.0), 1.0, 0.0)
    r10 = np.where(finite & (ranks_of_pos <= 10.0), 1.0, 0.0)
    ndcg10 = np.where(
        finite & (ranks_of_pos <= 10.0),
        1.0 / np.log2(np.where(finite, ranks_of_pos, 1.0) + 1.0),
        0.0,
    )
    return {
        "mrr": float(rr.mean()),
        "recall_at_1": float(r1.mean()),
        "recall_at_5": float(r5.mean()),
        "recall_at_10": float(r10.mean()),
        "ndcg_at_10": float(ndcg10.mean()),
    }


def _ranking_dataset(path: str | Path) -> TaskDataset:
    """Load the frozen candidate features instead of building an index per cell."""
    with np.load(path, allow_pickle=False) as archive:
        train_x = np.asarray(archive["train_x"], dtype=np.float64)
        train_y = np.asarray(archive["train_y"], dtype=np.float64)
        test_x = np.asarray(archive["test_x"], dtype=np.float64)
        test_y = np.asarray(archive["test_y"], dtype=np.float64)
        slices = tuple(tuple(map(int, row)) for row in archive["test_query_slices"])
    for x, y in ((train_x, train_y), (test_x, test_y)):
        if x.ndim != 2 or x.shape[1] != 4 or y.shape != (len(x),) or not len(x):
            raise ValueError("Frozen ranking inputs must contain four features and one label per row.")
        if not (np.isfinite(x).all() and ((x >= 0.0) & (x <= 1.0)).all() and np.isin(y, (0.0, 1.0)).all()):
            raise ValueError("Ranking features must be finite in [0,1] and labels must be binary.")
    if not slices:
        raise ValueError("Frozen ranking inputs must include test query slices.")
    ranks = np.full(len(slices), np.inf, dtype=np.float64)
    previous_end = 0
    for query, (start, end, positive) in enumerate(slices):
        if start != previous_end or not start < end <= len(test_x) or positive < -1 or positive >= end - start:
            raise ValueError("Frozen ranking query slices do not partition the test rows.")
        positives = np.flatnonzero(test_y[start:end] == 1.0)
        if positives.tolist() != ([positive] if positive >= 0 else []):
            raise ValueError("Frozen ranking query slices and binary labels disagree.")
        if positive >= 0:
            fused = test_x[start:end] @ np.full(4, 0.25, dtype=np.float64)
            score = fused[positive]
            ranks[query] = 1.0 + (fused > score).sum() + 0.5 * ((fused == score).sum() - 1)
        previous_end = end
    if previous_end != len(test_x):
        raise ValueError("Frozen ranking query slices do not cover the entire test set.")
    return TaskDataset(
        task="rrf-ltr", input_dim=4, train_x=train_x, train_y=train_y, test_x=test_x,
        test_y=test_y, is_ltr=True, balanced_minibatch=True, test_query_slices=slices,
        metadata={
            "definition": "Frozen DCDM four-channel candidate ranking",
            "train_rows": len(train_x), "test_rows": len(test_x), "test_queries": len(slices),
            "baselines": {"Uniform RRF (equal)": _compute_ltr_metrics_from_ranks(ranks)},
        },
    )


def prepare_dataset(
    task: str,
    *,
    ranking_inputs_path: str | Path = DEFAULT_RANKING_INPUTS,
    train_points: int = 3072,
    test_points: int = 10000,
) -> TaskDataset:
    """Materialize fixed inputs shared by every profile, precision and seed."""

    if task == "four-point":
        x = np.asarray(XOR_INPUTS, dtype=np.float64)
        y = np.asarray(XOR_TARGETS, dtype=np.float64)
        return TaskDataset(
            task=task,
            input_dim=2,
            train_x=x,
            train_y=y,
            test_x=x,
            test_y=y,
            metadata={"definition": "Classic 4-row XOR truth table (00, 01, 10, 11)", "train_rows": 4, "test_rows": 4},
        )

    if task in ("dense-xor", "checkerboard"):
        rng = np.random.default_rng(110514)
        tr_x = rng.uniform(-1.0, 1.0, size=(train_points, 2))
        te_x = rng.uniform(-1.0, 1.0, size=(test_points, 2))
        if task == "dense-xor":
            tr_y = (tr_x[:, 0] * tr_x[:, 1] < 0.0).astype(np.float64)
            te_y = (te_x[:, 0] * te_x[:, 1] < 0.0).astype(np.float64)
            defn = "Continuous [-1, 1]^2 quadrant XOR (1 iff x1 * x2 < 0)"
        else:
            tr_cell = np.clip(np.floor((tr_x + 1.0) * 2.0).astype(np.int64), 0, 3)
            te_cell = np.clip(np.floor((te_x + 1.0) * 2.0).astype(np.int64), 0, 3)
            tr_y = ((tr_cell[:, 0] + tr_cell[:, 1]) % 2).astype(np.float64)
            te_y = ((te_cell[:, 0] + te_cell[:, 1]) % 2).astype(np.float64)
            defn = "Continuous [-1, 1]^2 4x4 checkerboard parity XOR"
        return TaskDataset(
            task=task,
            input_dim=2,
            train_x=tr_x,
            train_y=tr_y,
            test_x=te_x,
            test_y=te_y,
            metadata={"definition": defn, "train_rows": train_points, "test_rows": test_points},
        )

    if task == "rrf-ltr":
        return _ranking_dataset(ranking_inputs_path)

    raise ValueError(f"Unknown task {task!r}; choose from {TASK_IDS}.")


@lru_cache(maxsize=120_000)
def initial_pair_parameters(torch, seed: int, profile: str, input_dim: int):
    """Deterministic CPU-generated initial vector for a Wiggle pair.

    Preserves the exact draw order for input_dim == 2 so four-point results
    match the original wiggle_activation_zoo.py bit-for-bit.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    draws = torch.rand(input_dim + 3, generator=generator, dtype=torch.float64, device="cpu")
    w = (draws[:input_dim] - 0.5) * 0.30
    c = 0.35 + 0.05 * draws[input_dim]
    omega = 0.8 + 0.4 * draws[input_dim + 1]
    phi = 0.025 + 0.05 * draws[input_dim + 2]
    if profile == "positive-wide":
        c = c + 1.5
    elif profile == "signed":
        w = 4.0 * w
        c = c - 0.375
        omega = 2.5 + draws[input_dim + 1]
        phi = 2.0 * draws[input_dim + 2] - 1.0
    return torch.cat((w, torch.stack((c, omega, phi, torch.zeros_like(c)))))


def build_minibatch_schedule(dataset: TaskDataset, steps: int, batch_size: int) -> np.ndarray | None:
    """Precompute a shared deterministic minibatch index schedule [steps, B]."""
    n_train = len(dataset.train_y)
    if not dataset.balanced_minibatch and batch_size >= n_train:
        return None
    rng = np.random.default_rng(20261114)
    if dataset.balanced_minibatch:
        pos_idx = np.flatnonzero(dataset.train_y > 0.5)
        neg_idx = np.flatnonzero(dataset.train_y <= 0.5)
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            if batch_size < 2:
                raise ValueError('Ranking minibatches must contain positive and negative rows.')
            n_pos = max(1, batch_size // 4)
            n_neg = batch_size - n_pos
            pos_draws = rng.choice(pos_idx, size=(steps, n_pos), replace=True)
            neg_draws = rng.choice(neg_idx, size=(steps, n_neg), replace=True)
            return np.concatenate((pos_draws, neg_draws), axis=1).astype(np.int64)
    eff_b = min(batch_size, n_train)
    return rng.integers(0, n_train, size=(steps, eff_b), dtype=np.int64)


# =============================================================================
# SHARED CUDA GRAPH CAPTURE & MINIBATCHED HELD-OUT EVALUATOR
# =============================================================================

_BATCH_HEALTHY = 0
_BATCH_PROJECTION = 1
_BATCH_DOMAIN1 = 2
_BATCH_DOMAIN2 = 3
_BATCH_NONFINITE1 = 4
_BATCH_NONFINITE2 = 5
_BATCH_LOSS = 6
_BATCH_GRADIENT = 7

STATUS_LABELS = {0: 'ok', 1: 'nonfinite_projection', 2: 'domain_part1',
                 3: 'domain_part2', 4: 'nonfinite_part1', 5: 'nonfinite_part2',
                 6: 'nonfinite_output_or_loss', 7: 'nonfinite_gradient'}


def _capture_cuda_step_graph(torch, batch_obj):
    """Warm up 2 steps on a side stream (populates caches), then capture CUDA Graph."""
    main_stream = torch.cuda.current_stream()
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(main_stream)
    with torch.cuda.stream(warm_stream):
        batch_obj.load_minibatch(0)
        batch_obj.step()
        batch_obj.load_minibatch(1)
        batch_obj.step()
    main_stream.wait_stream(warm_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warm_stream):
        batch_obj.step()
    main_stream.wait_stream(warm_stream)
    return graph


def _run_step_loop_with_graph(
    torch,
    make_batch_fn: Callable[[], Any],
    steps: int,
    device: str,
    graph_enabled: bool,
    cancel: threading.Event,
    announce: Callable[[str], None],
    *,
    profile: bool = False,
) -> tuple[Any, str, bool, int, dict]:
    """Run any fixed-shape batch object (pairs or standalone family) with CUDA Graph replay."""
    setup_started = time.perf_counter() if profile else 0.0
    batch = make_batch_fn()
    completed = 0
    mode = "cuda_eager"
    graph = None

    if graph_enabled and steps > 2 and not cancel.is_set():
        try:
            graph = _capture_cuda_step_graph(torch, batch)
        except (AttributeError, RuntimeError) as exc:
            if _is_cuda_oom(exc):
                raise
            announce(f"CUDA graph unavailable, falling back to eager batching: {str(exc).splitlines()[0]}")
            batch = None
            graph = None
        else:
            completed = 2
            mode = "cuda_graph"

    if batch is None:
        batch = make_batch_fn()
    warmup_steps = completed
    timings = {}
    if profile:
        torch.cuda.synchronize(device)
        loop_started = time.perf_counter()
        timings["setup_seconds"] = loop_started - setup_started
    step_fn = graph.replay if graph is not None else batch.step
    while completed < steps and not cancel.is_set():
        end = min(completed + CUDA_CHECK_INTERVAL, steps)
        for step_idx in range(completed, end):
            batch.load_minibatch(step_idx)
            step_fn()
        completed = end
        if batch.active_count() == 0:
            break

    if profile:
        torch.cuda.synchronize(device)
        timings["replay_seconds"] = time.perf_counter() - loop_started
        timings["warmup_steps"] = warmup_steps
        timings["replay_steps"] = completed - warmup_steps
    cancelled = cancel.is_set() and completed < steps
    return batch, mode, cancelled, completed, timings


def _evaluate_logits_minibatched(
    torch,
    forward_chunk_fn: Callable[[Any, Any], tuple[Any, Any, Any]],
    n_fits: int,
    train_status,
    dataset: TaskDataset,
    test_x_dev,
    test_y_dev,
    eval_batch_size: int,
    device,
    *,
    is_probability_output: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate all fits in a batch on held-out data in minibatches (flat VRAM)."""
    with torch.no_grad():
        eval_code = train_status.clone()
        loss_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
        correct_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
        n_test = int(test_x_dev.shape[0])
        queries = dataset.test_query_slices if dataset.is_ltr else ()
        # The frozen ranking data consists of complete, contiguous queries
        # smaller than a minibatch. Score those rows once at the query shape.
        query_batches = bool(
            queries
            and queries[0][0] == 0
            and queries[-1][1] == n_test
            and all(0 < end - start <= eval_batch_size for start, end, _ in queries)
            and all(left[1] == right[0] for left, right in zip(queries, queries[1:]))
        )
        batches = queries if query_batches else (
            (start, min(start + eval_batch_size, n_test), -1)
            for start in range(0, n_test, eval_batch_size)
        )
        if queries:
            rr_sum = torch.zeros_like(loss_sum)
            r1_sum = torch.zeros_like(loss_sum)
            r5_sum = torch.zeros_like(loss_sum)
            r10_sum = torch.zeros_like(loss_sum)
            ndcg10_sum = torch.zeros_like(loss_sum)

        def add_query_rank(scores, pos_local, healthy):
            pos_score = scores[:, pos_local : pos_local + 1]
            greater = (scores > pos_score).sum(dim=1).to(torch.float64)
            ties = ((scores == pos_score).sum(dim=1) - 1).clamp_min(0).to(torch.float64)
            rank = 1.0 + greater + 0.5 * ties
            rr_sum.add_(torch.where(healthy, 1.0 / rank, 0.0))
            r1_sum.add_(healthy & (rank <= 1.0))
            r5_sum.add_(healthy & (rank <= 5.0))
            r10_sum.add_(healthy & (rank <= 10.0))
            ndcg10_sum.add_(torch.where(healthy & (rank <= 10.0), 1.0 / torch.log2(rank + 1.0), 0.0))

        for start, end, pos_local in batches:
            bx = test_x_dev[start:end]
            by = test_y_dev[start:end]
            out, batch_loss, batch_code = forward_chunk_fn(bx, by)
            eval_code = torch.where(eval_code.eq(_BATCH_HEALTHY), batch_code, eval_code)
            healthy = eval_code.eq(_BATCH_HEALTHY)
            count = float(end - start)
            loss_sum += torch.where(healthy, batch_loss.to(torch.float64) * count, 0.0)
            preds = (out >= 0.5) if is_probability_output else (out >= 0.0)
            hits = preds.eq(by.unsqueeze(0) > 0.5).to(torch.float64).sum(dim=1)
            correct_sum += torch.where(healthy, hits, 0.0)
            if query_batches and pos_local >= 0:
                add_query_rank(out, pos_local, healthy)

        if queries and not query_batches:
            for s0, s1, pos_local in queries:
                if pos_local < 0 or s1 <= s0:
                    continue
                if (s1 - s0) <= eval_batch_size:
                    scores, _, q_code = forward_chunk_fn(test_x_dev[s0:s1], None)
                    eval_code = torch.where(eval_code.eq(_BATCH_HEALTHY), q_code, eval_code)
                else:
                    parts = []
                    for c0 in range(s0, s1, eval_batch_size):
                        c1 = min(c0 + eval_batch_size, s1)
                        sc_part, _, q_code = forward_chunk_fn(test_x_dev[c0:c1], None)
                        eval_code = torch.where(eval_code.eq(_BATCH_HEALTHY), q_code, eval_code)
                        parts.append(sc_part)
                    scores = torch.cat(parts, dim=1)

                add_query_rank(scores, pos_local, eval_code.eq(_BATCH_HEALTHY))

        out_dict: dict[str, np.ndarray] = {
            "code": eval_code.cpu().numpy(),
            "loss": (loss_sum / max(1, n_test)).cpu().numpy(),
            "accuracy": (correct_sum / max(1, n_test)).cpu().numpy(),
        }
        if queries:
            n_q = len(queries)
            out_dict["mrr"] = (rr_sum / n_q).cpu().numpy()
            out_dict["recall_at_1"] = (r1_sum / n_q).cpu().numpy()
            out_dict["recall_at_5"] = (r5_sum / n_q).cpu().numpy()
            out_dict["recall_at_10"] = (r10_sum / n_q).cpu().numpy()
            out_dict["ndcg_at_10"] = (ndcg10_sum / n_q).cpu().numpy()

    return out_dict


class _ActivationGroups:
    def __init__(self, torch, activations, seeds: int, device):
        groups: dict[ActivationSpec, list[int]] = {}
        for index, activation in enumerate(activations):
            groups.setdefault(activation, []).append(index)
        self.activations = tuple(groups)
        self.sizes = tuple(len(pairs) * seeds for pairs in groups.values())
        self.seeds = seeds
        self.order = self.inverse = None
        order = [pair for pairs in groups.values() for pair in pairs]
        # Part 1 is already grouped in row-major catalogue tiles. When Part
        # 2 repeats, permute whole pairs and retain their internal seed order.
        if any(index != pair for index, pair in enumerate(order)):
            inverse = [0] * len(order)
            for index, pair in enumerate(order):
                inverse[pair] = index
            self.order = torch.tensor(order, device=device, dtype=torch.int64)
            self.inverse = torch.tensor(inverse, device=device, dtype=torch.int64)

    def evaluate(self, torch, inputs):
        if len(self.activations) == 1:
            activation = self.activations[0]
            mask = activation.valid_mask(torch, inputs)
            return activation.evaluate(torch, inputs), mask
        if self.order is not None:
            inputs = inputs.unflatten(0, (-1, self.seeds)).index_select(0, self.order).flatten(0, 1)
        chunks = inputs.split(self.sizes, dim=0)
        outputs = []
        masks = []
        for activation, values in zip(self.activations, chunks):
            masks.append(activation.valid_mask(torch, values))
            outputs.append(activation.evaluate(torch, values))
        output, mask = torch.cat(outputs), torch.cat(masks)
        if self.inverse is None:
            return output, mask
        return (
            output.unflatten(0, (-1, self.seeds)).index_select(0, self.inverse).flatten(0, 1),
            mask.unflatten(0, (-1, self.seeds)).index_select(0, self.inverse).flatten(0, 1),
        )


def pair_seed_parameters(torch, seed_ids, initialization, input_dim, options):
    return torch.stack([
        initial_pair_parameters(torch, seed, initialization, input_dim) for seed in seed_ids
    ]).to(**options)


def pair_adam_factors(torch, steps, learning_rate, options):
    counts = torch.arange(1, steps + 1, device=options["device"], dtype=torch.float64)
    step_sizes = (-learning_rate / (1.0 - 0.9 ** counts)).to(options["dtype"])
    corrections = (1.0 - 0.999 ** counts).sqrt().to(options["dtype"])
    return step_sizes, corrections


class BatchedPairFit:
    """Vectorized Adam fitter for [len(pairs) * len(seed_ids)] Wiggle pairs on one device."""

    def __init__(
        self,
        pair_activations: tuple[tuple[ActivationSpec, ActivationSpec], ...],
        seed_ids: tuple[int, ...],
        steps: int,
        learning_rate: float,
        device: str,
        train_x,
        train_y,
        *,
        dtype: str = "float32",
        initialization: str = "unit",
        schedule=None,
        starting_points=None,
        adam_factors=None,
    ):
        import torch

        self.torch = torch
        self.pairs = tuple(pair_activations)
        self.seed_ids = tuple(seed_ids)
        self.seeds = len(self.seed_ids)
        self.steps = steps
        self.learning_rate = learning_rate
        self.initialization = initialization
        self.dtype = dtype
        self.input_dim = int(train_x.shape[1])

        dev = torch.device(device)
        options = {"device": dev, "dtype": getattr(torch, dtype)}
        if starting_points is None:
            starting_points = pair_seed_parameters(
                torch, self.seed_ids, initialization, self.input_dim, options
            )
        if adam_factors is None:
            adam_factors = pair_adam_factors(torch, steps, learning_rate, options)
        self.adam_step_sizes, self.adam_corrections = adam_factors
        params = starting_points.repeat((len(self.pairs), 1))
        self.params = params.requires_grad_(True)
        self.exp_avg = torch.zeros_like(params)
        self.exp_avg_sq = torch.zeros_like(params)
        self.completed = torch.zeros(len(params), device=dev, dtype=torch.int64)
        self.status = torch.zeros(len(params), device=dev, dtype=torch.int8)

        self.train_x = train_x
        self.train_y = train_y
        self.schedule = schedule

        if schedule is None:
            self.batch_x = train_x
            self.batch_y = train_y
        else:
            first_ids = schedule[0]
            self.batch_x = train_x.index_select(0, first_ids).clone()
            self.batch_y = train_y.index_select(0, first_ids).clone()

        self.phase_groups = _ActivationGroups(torch, (pair[0] for pair in self.pairs), self.seeds, dev)
        self.gate_groups = _ActivationGroups(torch, (pair[1] for pair in self.pairs), self.seeds, dev)

    def load_minibatch(self, step_idx: int) -> None:
        if self.schedule is None:
            return
        ids = self.schedule[step_idx]
        self.batch_x.copy_(self.train_x.index_select(0, ids))
        self.batch_y.copy_(self.train_y.index_select(0, ids))

    def forward_on(self, x_mat, y_vec=None):
        torch = self.torch
        params = self.params
        d = self.input_dim
        z = (x_mat @ params[:, :d].T).T + params[:, d : d + 1]
        u = params[:, d + 1 : d + 2] * z + params[:, d + 2 : d + 3]
        phase, domain1 = self.phase_groups.evaluate(torch, u)
        gate, domain2 = self.gate_groups.evaluate(torch, z)
        a = phase * gate + params[:, d + 3 : d + 4]
        logits = 2.0 * a

        if y_vec is not None:
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            loss = bce(logits, y_vec.unsqueeze(0).expand_as(logits), reduction="none").mean(dim=1)
            loss_ok = torch.isfinite(logits).all(1) & torch.isfinite(loss)
        else:
            loss = None
            loss_ok = torch.isfinite(logits).all(1)

        code = torch.where(loss_ok, _BATCH_HEALTHY, _BATCH_LOSS)
        code = torch.where(torch.isfinite(gate).all(1), code, _BATCH_NONFINITE2)
        code = torch.where(torch.isfinite(phase).all(1), code, _BATCH_NONFINITE1)
        code = torch.where(domain2.all(1), code, _BATCH_DOMAIN2)
        code = torch.where(domain1.all(1), code, _BATCH_DOMAIN1)
        code = torch.where((torch.isfinite(z) & torch.isfinite(u)).all(1), code, _BATCH_PROJECTION)
        return logits, loss, code

    def step(self) -> None:
        torch = self.torch
        with torch.enable_grad():
            active = self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)
            _, loss, code = self.forward_on(self.batch_x, self.batch_y)
            healthy = active & code.eq(_BATCH_HEALTHY)
            grad, = torch.autograd.grad(loss, self.params, grad_outputs=healthy.to(self.params.dtype))

        with torch.no_grad():
            code = torch.where(healthy & ~torch.isfinite(grad).all(1), _BATCH_GRADIENT, code)
            self.status.copy_(torch.where(active, code, self.status))
            updated = active & code.eq(_BATCH_HEALTHY)
            self.completed.add_(updated)
            rows = updated[:, None]
            grad = torch.where(rows, grad, 0.0)

            first_moment = self.exp_avg.lerp(grad, 1.0 - 0.9)
            second_moment = self.exp_avg_sq.mul(0.999).addcmul(grad, grad, value=1.0 - 0.999)
            self.exp_avg.copy_(torch.where(rows, first_moment, self.exp_avg))
            self.exp_avg_sq.copy_(torch.where(rows, second_moment, self.exp_avg_sq))
            count_index = self.completed.clamp_min(1) - 1
            step_size = self.adam_step_sizes.index_select(0, count_index)[:, None]
            correction = self.adam_corrections.index_select(0, count_index)[:, None]
            denominator = (self.exp_avg_sq.sqrt() / correction).add_(1e-8)
            estimate = self.params.addcdiv(step_size * self.exp_avg, denominator)
            self.params.copy_(torch.where(rows, estimate, self.params))

    def active_count(self) -> int:
        return int((self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)).sum().item())


# ----- corrected standalone engine -----

_OSC_PARAM_SUFFIXES = ("omega", "phi", "baseline", "beta")


def _is_osc_param(name: str) -> bool:
    """Return True for frequency, phase or additive baseline parameters that must never receive weight decay."""
    return name in _OSC_PARAM_SUFFIXES or any(name.endswith(f"_{suffix}") for suffix in _OSC_PARAM_SUFFIXES)


class BatchedStandaloneFamilyFit:
    """Vectorized multi-model × multi-seed fitter for any homogeneous standalone family.

    Packs all M models in a family × all S seeds into F = M * S parallel fits
    with fixed tensor shapes so CUDA Graph replay accelerates the entire family
    in one simultaneous GPU launch.
    """

    def __init__(
        self,
        family: str,
        specs: tuple[StandaloneSpec, ...],
        seed_ids: tuple[int, ...],
        steps: int,
        learning_rate: float,
        input_dim: int,
        task: str,
        device: str,
        train_x,
        train_y,
        *,
        dtype: str = "float32",
        schedule=None,
        initialization: str = "unit",
    ):
        import torch

        self.torch = torch
        self.family = family
        self.specs = tuple(specs)
        self.n_models = len(self.specs)
        self.seed_ids = tuple(seed_ids)
        self.seeds = len(self.seed_ids)
        self.n_fits = self.n_models * self.seeds
        self.steps = steps
        self.learning_rate = learning_rate
        self.input_dim = input_dim
        self.task = task
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.is_rrf_prob = family == "rrf"
        self.initialization = initialization
        self.weight_decay = 0.01 if family == "rrf" else 0.0
        self.grad_clip = 0.0

        self.train_x = train_x
        self.train_y = train_y
        self.schedule = schedule
        if schedule is None:
            self.batch_x = train_x
            self.batch_y = train_y
        else:
            first_ids = schedule[0]
            self.batch_x = train_x.index_select(0, first_ids).clone()
            self.batch_y = train_y.index_select(0, first_ids).clone()

        self.tensors: dict[str, Any] = {}
        self.buffers: dict[str, Any] = {}
        self._init_family()

        self.param_keys = tuple(sorted(self.tensors))
        self.param_list = [self.tensors[k] for k in self.param_keys]
        # Partition oscillating parameters (omega, phi, baseline, beta) into a
        # dedicated Adam group with weight_decay=0.0 so frequency/phase dynamics
        # are never pulled toward flat/monotonic behaviour.
        self.osc_weight_decay = 0.0
        self.osc_param_keys = tuple(k for k in self.param_keys if _is_osc_param(k))
        self.param_weight_decays = [
            self.osc_weight_decay if _is_osc_param(k) else self.weight_decay
            for k in self.param_keys
        ]
        self.exp_avg = [torch.zeros_like(p) for p in self.param_list]
        self.exp_avg_sq = [torch.zeros_like(p) for p in self.param_list]
        self.status = torch.zeros(self.n_fits, device=self.device, dtype=torch.int8)
        self.completed = torch.zeros(self.n_fits, device=self.device, dtype=torch.int64)

    def _set_param(self, name, value):
        self.tensors[name] = value.to(device=self.device, dtype=self.dtype).contiguous().requires_grad_(True)

    def _repeat_models(self, value):
        return value.repeat((self.n_models,) + (1,) * (value.ndim - 1))

    def _affine_draws(self, branches: int):
        # Branch 0 starts at the same point for the shared and independent controls.
        # Disjoint deterministic streams provide the other branches.
        torch = self.torch
        return torch.stack(
            [
                torch.stack([
                    initial_pair_parameters(torch, seed + branch * 1_000_003, self.initialization, self.input_dim)
                    for seed in self.seed_ids
                ])
                for branch in range(branches)
            ],
            dim=1,
        )

    def _set_phasor(self, starts, *, frequency=True, phase=True):
        d = self.input_dim
        self._set_param("w", self._repeat_models(starts[..., :d]))
        self._set_param("c", self._repeat_models(starts[..., d]))
        if frequency:
            self._set_param("omega", self._repeat_models(starts[..., d + 1]))
        if phase:
            self._set_param("phi", self._repeat_models(starts[..., d + 2]))

    def _set_jacobi_tables(self, wave_parameters, normalised):
        torch = self.torch
        modes = len(wave_parameters[0])
        co = np.empty((self.n_models, modes, JACOBI_FOURIER_TERMS), dtype=np.float64)
        sc = np.empty((self.n_models, modes), dtype=np.float64)
        for model, (params, normal) in enumerate(zip(wave_parameters, normalised)):
            for wave, m in enumerate(params):
                coefficients, natural_scale, _ = jacobi_fourier_series(m)
                co[model, wave] = coefficients
                sc[model, wave] = 1.0 if normal else natural_scale
        self.buffers["coeff"] = torch.tensor(co, device=self.device, dtype=self.dtype).repeat_interleave(self.seeds, dim=0)
        self.buffers["scale"] = torch.tensor(sc, device=self.device, dtype=self.dtype).repeat_interleave(self.seeds, dim=0)
        self.buffers["harmonic"] = torch.arange(1, 2 * JACOBI_FOURIER_TERMS, 2, device=self.device, dtype=self.dtype)

    def _init_family(self):
        torch = self.torch
        spec = self.specs[0]
        params = spec.params
        self.kind = params.get("kind")
        self.branch_mode = params.get("mode")
        self.branches = params.get("branches", 1)
        zero = torch.zeros((self.n_fits, 1), dtype=torch.float64)

        if self.family == "bio_single":
            from bio_single_units import BioSingleUnit

            self.bio = BioSingleUnit(
                torch, params["arch"], self.input_dim, self.seed_ids, self.device, self.dtype,
                self.initialization, pair_initializer=initial_pair_parameters,
            )
            self.tensors = self.bio.params
        elif self.family == "rrf":
            base_logw = torch.tensor([0.45, 0.20, 0.20, 0.15], dtype=torch.float64).log()
            jitter = _seed_randn_rows(torch, self.seed_ids, (4,), std=0.15, salt=171)
            locations = [i for i, seed in enumerate(self.seed_ids) if seed == 0]
            if locations:
                jitter[locations[0]].zero_()
            self._set_param("weights", self._repeat_models(base_logw.unsqueeze(0) + jitter))
            self.curved = bool(params["curved"])
            if self.curved:
                log_a = _seed_randn_rows(torch, self.seed_ids, (1,), std=0.20, salt=172)
                if locations:
                    log_a[locations[0]].zero_()
                self._set_param("log_alpha", self._repeat_models(log_a))
            # No affine projection or phase exists on these fixed-start controls.
        elif self.family == "simple_neuron":
            # Native standard affine neuron init (wiggle_activation_zoo_with_ranking.py)
            self._set_param("w", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1, self.input_dim), std=2.0, salt=31)))
            self._set_param("c", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.5, salt=32)))
        elif self.family == "dz_single":
            # Native single-wave Dzhanibekov init (dzhanibekov_xor.py)
            nonlinear = self.kind != "linear"
            self._set_param("w", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1, self.input_dim), std=1.0, salt=1)))
            self._set_param("c", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=1.0, salt=2)))
            if nonlinear:
                self._set_param("omega", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, mean=3.0, salt=3)))
                self._set_param("phi", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, salt=4)))
            self._set_param("beta", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, salt=5)))
            self.buffers["use_tanh"] = torch.tensor(
                [item.params["gate"] == "tanh" for item in self.specs], device=self.device, dtype=torch.bool
            ).repeat_interleave(self.seeds).unsqueeze(1)
            if self.kind == "sn":
                self._set_jacobi_tables(
                    [(item.params["m"],) for item in self.specs],
                    [item.params["normalised"] for item in self.specs],
                )
        elif self.family == "dz_decoupled":
            # Native decoupled three-wave Dzhanibekov init (dzhanibekov_xor_decoupled.py)
            wave_count = 1 if self.branch_mode == "single" else 3
            affine_count = wave_count if self.branch_mode == "independent" else 1
            w_all = _seed_randn_rows(torch, self.seed_ids, (3, self.input_dim), std=0.9, salt=11)
            c_all = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.4, salt=12)
            om_all = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.25, mean=2.8, salt=13)
            base_phi = torch.tensor([-2.0 * math.pi / 3.0, 0.0, 2.0 * math.pi / 3.0], dtype=torch.float64)
            phi_all = base_phi.unsqueeze(0) + _seed_randn_rows(torch, self.seed_ids, (3,), std=0.35, salt=14)
            amp_all = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.12, mean=0.85, salt=15)
            beta_all = _seed_randn_rows(torch, self.seed_ids, (1,), std=0.05, salt=16)
            self._set_param("w", self._repeat_models(w_all[:, :affine_count]))
            self._set_param("c", self._repeat_models(c_all[:, :affine_count]))
            self._set_param("omega", self._repeat_models(om_all[:, :wave_count]))
            self._set_param("phi", self._repeat_models(phi_all[:, :wave_count]))
            self._set_param("amp", self._repeat_models(amp_all[:, :wave_count]))
            self._set_param("beta", self._repeat_models(beta_all))
            ms = [item.params["ms"][:wave_count] for item in self.specs]
            self.all_sine = not any(any(row) for row in ms)
            if not self.all_sine:
                self._set_jacobi_tables(ms, [item.params["normalised"] for item in self.specs])
        elif self.family == "multi_phase":
            # Native three-phase init (three_phase_xor_experiment.py)
            self._set_param("bias", zero)
            affine_count = self.branches if self.branch_mode == "independent" else 1
            w_all = _seed_randn_rows(torch, self.seed_ids, (3, self.input_dim), std=1.0, salt=24)
            self._set_param("w", self._repeat_models(w_all[:, :affine_count]))
            if self.branch_mode in ("single", "shared"):
                self._set_param("c", torch.full((self.n_fits, 1), 0.7, dtype=torch.float64))
                self._set_param("omega", torch.full((self.n_fits, 1), 1.9, dtype=torch.float64))
            else:
                c_all = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.3, mean=1.3, salt=25)
                om_all = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.25, mean=2.0, salt=26)
                self._set_param("c", self._repeat_models(c_all[:, : self.branches]))
                self._set_param("omega", self._repeat_models(om_all[:, : self.branches]))
            if self.branch_mode == "single":
                self._set_param("phi", self._repeat_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.7, salt=22)))
                self._set_param("gain", torch.full_like(zero, 2.0))
            else:
                self._set_param("real", torch.tensor([1.7, -0.4, 0.8], dtype=torch.float64)[: self.branches].repeat(self.n_fits, 1))
                self._set_param("imag", torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64)[: self.branches].repeat(self.n_fits, 1))
                self.buffers["offsets"] = torch.tensor(
                    [item.params["offsets"][: self.branches] for item in self.specs],
                    device=self.device, dtype=self.dtype,
                ).repeat_interleave(self.seeds, dim=0)
        else:
            raise ValueError(f"Unsupported standalone family: {self.family}")


    def load_minibatch(self, step_idx: int) -> None:
        if self.schedule is None:
            return
        ids = self.schedule[step_idx]
        self.batch_x.copy_(self.train_x.index_select(0, ids))
        self.batch_y.copy_(self.train_y.index_select(0, ids))

    def _projection(self, inputs):
        return self.torch.einsum("fkd,nd->fkn", self.tensors["w"], inputs) + self.tensors["c"].unsqueeze(-1)

    def _jacobi(self, angle):
        import fused_pair_cuda

        return fused_pair_cuda.fused_jacobi_standalone(
            self.torch, angle, self.buffers["coeff"], self.buffers["scale"],
        )

    def forward_on(self, x_mat, y_vec=None):
        torch = self.torch
        t = self.tensors
        if self.family == "bio_single":
            out = self.bio.forward(x_mat)
        elif self.family == "rrf":
            weights = t["weights"].softmax(dim=-1)
            fused = (x_mat @ weights.T).T
            if self.curved:
                alpha = t["log_alpha"].exp().clamp(min=1e-4, max=50.0)
                out = (alpha * fused).tanh() / alpha.tanh()
            else:
                out = fused.clamp(0.0, 1.0)
        else:
            z = self._projection(x_mat)
            if self.family == "simple_neuron":
                out = z[:, 0]
            elif self.family == "dz_single":
                ridge = z[:, 0]
                if self.kind == "linear":
                    wave = ridge
                else:
                    angle = t["omega"].unsqueeze(-1) * z + t["phi"].unsqueeze(-1)
                    if self.kind == "tanh":
                        wave = angle[:, 0].tanh()
                    elif self.kind == "sin":
                        wave = angle[:, 0].sin()
                    else:
                        wave = self._jacobi(angle)[:, 0]
                gate = torch.where(self.buffers["use_tanh"], ridge.tanh(), torch.ones_like(ridge))
                out = 2.0 * (wave * gate + t["beta"])
            elif self.family == "dz_decoupled":
                angle = t["omega"].unsqueeze(-1) * z + t["phi"].unsqueeze(-1)
                wave = angle.sin() if self.all_sine else self._jacobi(angle)
                out = 2.0 * ((t["amp"].unsqueeze(-1) * wave * z.tanh()).sum(dim=1) + t["beta"])
            elif self.branch_mode == "single":
                angle = t["omega"] * z[:, 0] + t["phi"]
                out = t["gain"] * angle.sin() * z[:, 0].tanh() + t["bias"]
            else:
                theta = t["omega"].unsqueeze(-1) * z + self.buffers["offsets"].unsqueeze(-1)
                branches = theta.sin() * t["real"].unsqueeze(-1) + theta.cos() * t["imag"].unsqueeze(-1)
                out = (branches * z.tanh()).sum(dim=1) + t["bias"]

        ok = torch.isfinite(out).all(1)
        loss = None
        if y_vec is not None:
            target = y_vec.unsqueeze(0).expand_as(out)
            if self.is_rrf_prob:
                loss = torch.nn.functional.binary_cross_entropy(out.clamp(1e-7, 1.0 - 1e-7), target, reduction="none").mean(dim=1)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target, reduction="none").mean(dim=1)
            ok &= torch.isfinite(loss)
        return out, loss, torch.where(ok, _BATCH_HEALTHY, _BATCH_LOSS)


    def step(self) -> None:
        torch = self.torch
        with torch.enable_grad():
            active = self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)
            _, loss, code = self.forward_on(self.batch_x, self.batch_y)
            healthy = active & code.eq(_BATCH_HEALTHY)
            grads = torch.autograd.grad(loss, self.param_list, grad_outputs=healthy.to(self.dtype))

        with torch.no_grad():
            grad_ok = torch.ones(self.n_fits, device=self.device, dtype=torch.bool)
            for g in grads:
                if g is not None:
                    grad_ok &= torch.isfinite(g).reshape(self.n_fits, -1).all(dim=1)
            code = torch.where(healthy & ~grad_ok, _BATCH_GRADIENT, code)
            self.status.copy_(torch.where(active, code, self.status))
            updated = active & code.eq(_BATCH_HEALTHY)
            self.completed.add_(updated)

            if self.grad_clip > 0.0:
                norm_sq = torch.zeros(self.n_fits, device=self.device, dtype=torch.float64)
                for g in grads:
                    if g is not None:
                        bcast = (self.n_fits,) + (1,) * (g.ndim - 1)
                        sg = torch.where(updated.view(bcast), g, 0.0)
                        norm_sq += sg.to(torch.float64).square().reshape(self.n_fits, -1).sum(dim=1)
                clip_scale = (self.grad_clip / (norm_sq.sqrt() + 1e-12)).clamp(max=1.0).to(self.dtype)
            else:
                clip_scale = None

            count = self.completed.clamp_min(1).to(torch.float64)
            step_size = (-self.learning_rate / (1.0 - 0.9 ** count)).to(self.dtype)
            corr = (1.0 - 0.999 ** count).sqrt().to(self.dtype)

            for p, m1, m2, g, wd in zip(self.param_list, self.exp_avg, self.exp_avg_sq, grads, self.param_weight_decays):
                if g is None:
                    continue
                bcast = (self.n_fits,) + (1,) * (p.ndim - 1)
                mask = updated.view(bcast)
                gc = torch.where(mask, g, 0.0)
                if clip_scale is not None:
                    gc = gc * clip_scale.view(bcast)
                new_m1 = m1.lerp(gc, 1.0 - 0.9)
                new_m2 = m2.mul(0.999).addcmul(gc, gc, value=1.0 - 0.999)
                m1.copy_(torch.where(mask, new_m1, m1))
                m2.copy_(torch.where(mask, new_m2, m2))
                denom = (m2.sqrt() / corr.view(bcast)).add_(1e-8)
                p_dec = p * (1.0 - self.learning_rate * wd) if wd > 0.0 else p
                estimate = p_dec.addcdiv(step_size.view(bcast) * m1, denom)
                p.copy_(torch.where(mask, estimate, p))

    def active_count(self) -> int:
        return int((self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)).sum().item())


def _seed_randn_rows(torch, seed_ids, shape, std=1.0, mean=0.0, salt=0):
    rows = []
    for seed in seed_ids:
        generator = torch.Generator(device="cpu").manual_seed(20261116 + int(seed) * 1009 + salt)
        rows.append(torch.randn(shape, generator=generator, dtype=torch.float64))
    return torch.stack(rows).mul_(std).add_(mean)


@dataclass(frozen=True)
class PairEntry:
    part1: str
    part2: str

    @property
    def name(self) -> str:
        return f"{self.part1} × {self.part2}"

    @property
    def category(self) -> str:
        return "Wiggle pair"

    @property
    def formula(self) -> str:
        return f"2·({self.part1}(ωz+φ)·{self.part2}(z)+b)"


Entry = PairEntry | StandaloneSpec


def catalogue(task: str) -> tuple[Entry, ...]:
    if task not in TASK_IDS:
        raise ValueError(f"Unknown task {task!r}; choose from {TASK_IDS}.")
    pairs = tuple(PairEntry(part1, part2) for part1 in ACTIVATIONS for part2 in ACTIVATIONS)
    standalones = tuple(
        item for item in _STANDALONE_SPECS
        if item.family != "rrf" or task == "rrf-ltr"
    )
    return pairs + standalones


def entry_group(entry: Entry) -> tuple:
    """Return a packable group. Members have identical active tensor shapes."""
    if isinstance(entry, PairEntry):
        return ("pair",)
    params = entry.params
    if entry.family == "dz_single":
        return (entry.family, params["kind"])
    if entry.family == "dz_decoupled":
        return (entry.family, params["mode"], any(params["ms"]))
    if entry.family == "multi_phase":
        return (entry.family, params["mode"], params["branches"])
    if entry.family == "bio_single":
        return (entry.family, params["arch"])
    if entry.family == "rrf":
        return (entry.family, params["curved"])
    return (entry.family,)


def entry_parameter_count(entry: Entry, input_dim: int, task: str) -> int:
    """Count the allocated trainable scalars for a single seed."""
    if isinstance(entry, PairEntry):
        return input_dim + 4
    family = entry.family
    params = entry.params
    if family == "simple_neuron":
        return input_dim + 1
    if family == "dz_single":
        return input_dim + (2 if params["kind"] == "linear" else 4)
    if family == "dz_decoupled":
        mode = params["mode"]
        return {
            "single": input_dim + 5,
            "shared": input_dim + 11,
            "independent": 3 * (input_dim + 4) + 1,
        }[mode]
    if family == "multi_phase":
        mode = params["mode"]
        return {
            "single": input_dim + 5,
            "shared": input_dim + 9,
            "independent": params["branches"] * (input_dim + 4) + 1,
        }[mode]
    if family == "bio_single":
        from bio_single_units import parameter_count

        return parameter_count(params["arch"], input_dim)
    if family == "rrf" and task == "rrf-ltr":
        return input_dim + int(params["curved"])
    raise ValueError(f"{entry.name} is inapplicable to {task!r}.")


@dataclass
class PreparedCell:
    dataset: TaskDataset
    steps: int = 3500
    batch_size: int = 256
    learning_rate: float = 0.02
    device: str = "cuda:0"
    dtype: str = "float32"
    initialization: str = "unit"
    cuda_graphs: bool = True

    def __post_init__(self):
        import torch

        if self.steps < 1 or self.batch_size < 1 or self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("Steps, batch size and finite learning rate must be positive.")
        if self.initialization not in INITIALIZATION_PROFILES or self.dtype not in PRECISIONS:
            raise ValueError("Unsupported initialisation profile or precision.")
        dev = torch.device(self.device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The activation sweep requires CUDA and does not train on CPU.")
        self.device = f"cuda:{0 if dev.index is None else dev.index}"
        if self.dtype == "float32":
            torch.set_float32_matmul_precision("highest")
        opts = {"device": self.device, "dtype": getattr(torch, self.dtype)}
        self.torch = torch
        self.train_x = torch.as_tensor(self.dataset.train_x, **opts)
        self.train_y = torch.as_tensor(self.dataset.train_y, **opts)
        self.test_x = torch.as_tensor(self.dataset.test_x, **opts)
        self.test_y = torch.as_tensor(self.dataset.test_y, **opts)
        schedule = build_minibatch_schedule(self.dataset, self.steps, self.batch_size)
        self.schedule = None if schedule is None else torch.as_tensor(schedule, device=self.device)
        self._pair_options = opts
        self._pair_seed_ids = ()
        self._pair_starting_points = None
        self._pair_adam_factors = None

    def pair_inputs(self, seeds):
        if self._pair_seed_ids != seeds:
            self._pair_starting_points = pair_seed_parameters(
                self.torch, seeds, self.initialization, self.dataset.input_dim, self._pair_options
            )
            self._pair_seed_ids = seeds
        if self._pair_adam_factors is None:
            self._pair_adam_factors = pair_adam_factors(
                self.torch, self.steps, self.learning_rate, self._pair_options
            )
        return self._pair_starting_points, self._pair_adam_factors


def run_batch(
    cell: PreparedCell,
    entries,
    seed_ids,
    profile_steps: int | None = None,
    score: bool = True,
    *,
    cancel: threading.Event | None = None,
    announce: Callable[[str], None] = print,
    use_fused: bool = True,
) -> dict:
    """Train one homogeneous shard and return compact arrays in entry-major order.

    Only this batch's model and device memory is retained. An OOM is propagated
    so the scheduler can shrink the entry or seed shard and replay identical
    starts and observations. Measured training time includes batch setup and
    graph capture. Probe updates are always capped by the configured budget.
    """
    entries, seeds = tuple(entries), tuple(map(int, seed_ids))
    steps = cell.steps if profile_steps is None else profile_steps
    if not entries or not seeds or not 0 < steps <= cell.steps:
        raise ValueError("Supply entries, seed IDs and an update count in the configured range.")
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Seed IDs must be distinct and nonnegative.")
    if len({entry_group(entry) for entry in entries}) != 1:
        raise ValueError("A batch may contain only entries with the same entry_group.")
    family = entry_group(entries[0])[0]
    if family == "pair" and use_fused:
        import fused_pair_cuda

        result = fused_pair_cuda.run_pair_batch_fused(
            cell, entries, seeds, steps=steps, score=score,
        )
        if profile_steps is not None:
            result.setdefault("setup_seconds", 0.0)
            result.setdefault("replay_seconds", result["train_seconds"])
            result.setdefault("warmup_steps", 0)
            result.setdefault("replay_steps", steps)
        return result
    torch = cell.torch
    shape = (len(entries), len(seeds))
    count = math.prod(shape)
    dataset = cell.dataset
    train_seconds = score_seconds = 0.0
    graph_notice = []

    def make_batch():
        if family == "pair":
            starting_points, adam_factors = cell.pair_inputs(seeds)
            return BatchedPairFit(
                tuple((ACTIVATIONS[item.part1], ACTIVATIONS[item.part2]) for item in entries),
                seeds, steps, cell.learning_rate, cell.device, cell.train_x, cell.train_y,
                dtype=cell.dtype, initialization=cell.initialization, schedule=cell.schedule,
                starting_points=starting_points, adam_factors=adam_factors,
            )
        return BatchedStandaloneFamilyFit(
            family, entries, seeds, steps, cell.learning_rate, dataset.input_dim,
            dataset.task, cell.device, cell.train_x, cell.train_y, dtype=cell.dtype,
            initialization=cell.initialization, schedule=cell.schedule,
        )

    def graph_message(message):
        graph_notice.append(message)
        announce(message)

    stop = cancel if cancel is not None else threading.Event()
    with torch.cuda.device(cell.device):
        torch.cuda.synchronize(cell.device)
        torch.cuda.reset_peak_memory_stats(cell.device)
        baseline_bytes = torch.cuda.memory_allocated(cell.device)
        start = time.perf_counter()
        batch, mode, cancelled, loop_steps, timings = _run_step_loop_with_graph(
            torch, make_batch, steps, cell.device, cell.cuda_graphs, stop, graph_message,
            profile=profile_steps is not None,
        )
        if not timings:
            torch.cuda.synchronize(cell.device)
        train_seconds = time.perf_counter() - start
        if cancelled:
            raise KeyboardInterrupt("Batch cancelled before all updates could finish.")
        if family == "pair":
            total_parameters = batch.params.numel()
        else:
            total_parameters = sum(param.numel() for param in batch.param_list)
        expected_parameters = sum(entry_parameter_count(item, dataset.input_dim, dataset.task) for item in entries) * len(seeds)
        if total_parameters != expected_parameters:
            raise RuntimeError(f"Trainable parameter count differs ({total_parameters} != {expected_parameters}).")
        start_score = time.perf_counter()
        metrics = {}
        if score:
            metrics = _evaluate_logits_minibatched(
                torch, batch.forward_on, count, batch.status, dataset, cell.test_x, cell.test_y,
                cell.batch_size, cell.device, is_probability_output=family == "rrf",
            )
        else:
            metrics["code"] = batch.status.cpu().numpy()
        metrics["steps"] = batch.completed.cpu().numpy().astype(np.int32, copy=False)
        peak = torch.cuda.max_memory_allocated(cell.device)
        peak_reserved = torch.cuda.max_memory_reserved(cell.device)
        if score:
            score_seconds = time.perf_counter() - start_score
        del batch
    healthy = metrics["code"] == _BATCH_HEALTHY
    metric_names = ("accuracy", "loss", "mrr", "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10")
    for name in metric_names:
        values = metrics.setdefault(name, np.full(count, np.nan, dtype=np.float64))
        values[~healthy] = np.nan
    metrics["status"] = metrics.pop("code").astype(np.int8, copy=False)
    return {
        **{name: array.reshape(shape) for name, array in metrics.items()},
        "train_seconds": train_seconds, "score_seconds": score_seconds,
        "peak_memory_bytes": peak, "peak_reserved_bytes": peak_reserved,
        "baseline_memory_bytes": baseline_bytes, "loop_steps": loop_steps,
        "execution": mode, "graph_fallback": graph_notice,
        **timings,
    }
