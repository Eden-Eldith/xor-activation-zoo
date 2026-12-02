#!/usr/bin/env python3
"""
Wiggle Activation Zoo — Unified Activation & Learning-to-Rank Runner
====================================================================
Tests Part 1 × Part 2 Wiggle activation pairs alongside standalone multi-wave,
multi-phase, Dzhanibekov, bio-inspired, and Learnable RRF architectures on
the same tasks, seeds, and training budgets.

Tasks:
    four-point    Classic 4-row XOR truth table (00, 01, 10, 11)
    dense-xor     Continuous [-1, 1]^2 quadrant XOR (x1 * x2 < 0)
    checkerboard  Continuous [-1, 1]^2 4x4 parity checkerboard
    rrf-ltr       Pointwise Learning-to-Rank (4-channel RRF) on a JSONL corpus
    rrf-toy       8-row synthetic RRF merge/keep table from RFF-Tanh.py

RRF Learning-to-Rank channels (zero Ollama, zero neural embeddings):
    1. Word TF-IDF Cosine (sublinear TF, smooth IDF)
    2. Fuzzy Character 3-gram Cosine (OOV/typo/morphology tolerant)
    3. Okapi BM25 (k1=1.5, b=0.75)
    4. Exact Token-Set Jaccard
    Rank signal: 61 / (60 + rank) if retrieved in top-K, else 0.0

Dependencies:
    Required: torch, numpy, scipy
    Optional: orjson (faster JSONL), nvidia-ml-py (GPU telemetry), psutil (RAM)
    GUI only: tkinter (stdlib on Windows desktop Python)

Run (Windows CMD or Linux):
    python wiggle_activation_zoo.py
    python wiggle_activation_zoo.py --list-functions
    python wiggle_activation_zoo.py --list-standalone
    python wiggle_activation_zoo.py --headless --task dense-xor --part1 all --part2 all --standalone all --device cuda --seeds 300
    python wiggle_activation_zoo.py --headless --task rrf-ltr --dataset DCDM_big_dataset.jsonl --part1 all --part2 all --standalone all --device cuda --seeds 300

Output structure (one consolidated timestamped folder per sweep):
    {output_dir}/wiggle_zoo_YYYY-MM-DD_HH-MM-SS_ffffff/
    ├── settings.json   # Complete config, formulas, hardware, RRF baselines
    ├── run.log         # Chronological timestamped sweep log
    ├── results.csv     # Flat summary table (UTF-8-SIG for Excel + pandas)
    ├── trials.jsonl    # Streaming per-entry & per-seed records (strict JSON)
    └── summary.json    # Final counts, leaderboard, phase timings

Key engineering invariants:
    - Pairs per CUDA batch ALWAYS means N pairs × ALL requested seeds. Batches
      split only on an actual CUDA out-of-memory error.
    - Standalone activations are batched by family across ALL models in each
      family × ALL seeds with CUDA Graph replay (never run serially).
    - Execution order: (1) build dataset/corpus index once, (2) train all
      selected pairs and standalone family groups, (3) score & rank all trained
      models in minibatches to keep VRAM flat during held-out evaluation.
    - Cancelling during Phase 2 still scores and saves all already-trained entries.
"""
from __future__ import annotations

import os
import sys

# =============================================================================
# EARLY WINDOWS RUNTIME & PYTORCH ENVIRONMENT GUARDS
# =============================================================================

if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
os.environ.setdefault("TORCHELASTIC_LOG_LEVEL", "ERROR")

import argparse
import csv
import importlib.metadata
import itertools
import json
import math
import multiprocessing as mp
import platform
import random
import re
import signal
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

try:
    import orjson

    def _json_loads(line: str | bytes) -> Any:
        return orjson.loads(line)

    HAS_ORJSON = True
except ImportError:
    _json_loads = json.loads
    HAS_ORJSON = False

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_NVML = True
except Exception:
    _NVML_HANDLE = None
    HAS_NVML = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


# =============================================================================
# CONSTANTS, TASK PROFILES, AND GENERAL UTILITIES
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

CPU_WORKERS = 4
DEFAULT_CUDA_BATCH_SIZE = 64
CUDA_CHECK_INTERVAL = 25
JACOBI_FOURIER_TERMS = 16
BIO_MLP_DEFAULT_HIDDEN = 16

XOR_INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
XOR_TARGETS = (0, 1, 1, 0)

# Exact 8-row rank table and labels from RFF-Tanh.py (rank 0 = not retrieved).
RRF_TOY_RANKS = (
    (1, 1, 1, 1),
    (2, 3, 1, 2),
    (5, 2, 3, 4),
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (25, 25, 0, 0),
    (0, 20, 25, 0),
)
RRF_TOY_TARGETS = (1, 1, 1, 0, 0, 0, 0, 0)
RRF_CHANNEL_NAMES = ("TF-IDF Cosine", "Fuzzy (Char-3g)", "BM25", "Jaccard")
RRF_TOY_CHANNEL_NAMES = ("Semantic", "Fuzzy", "BM25", "Jaccard")

TASK_IDS = ("four-point", "dense-xor", "checkerboard", "rrf-ltr", "rrf-toy")
TASK_LABELS = {
    "four-point": "Four-Point XOR (4 rows)",
    "dense-xor": "Dense XOR ([-1,1]^2)",
    "checkerboard": "Checkerboard XOR (4x4)",
    "rrf-ltr": "RRF Learning-to-Rank (JSONL)",
    "rrf-toy": "RRF Toy Table (8 rows)",
}
TASK_DEFAULTS = {
    "four-point": {"steps": 1500, "lr": 0.03, "batch_size": 4, "initialization": "unit"},
    "dense-xor": {"steps": 900, "lr": 0.03, "batch_size": 256, "initialization": "signed"},
    "checkerboard": {"steps": 900, "lr": 0.03, "batch_size": 256, "initialization": "signed"},
    "rrf-ltr": {"steps": 900, "lr": 0.03, "batch_size": 256, "initialization": "unit"},
    "rrf-toy": {"steps": 1000, "lr": 0.03, "batch_size": 8, "initialization": "unit"},
}

INITIALIZATION_PROFILES = ("unit", "positive-wide", "signed")
INITIALIZATION_DESCRIPTIONS = {
    "unit": "Start both activation inputs inside (0, 1).",
    "positive-wide": "Start both activation inputs above 1.",
    "signed": "Start with a wider projection and Wiggle frequency for signed inputs.",
}

DEFAULT_PART1 = ("Sin", "Cos", "Cosh", "Sinh")
DEFAULT_PART2 = ("Tanh", "Artanh", "Coth", "Sigmoid", "Hard sigmoid", "Sinh × cosh")
DEFAULT_STANDALONE = (
    "Dz Jacobi sn (m=0.90) × Tanh",
    "Dz3 Independent Mix Natural",
    "ThreePhase Independent (120°)",
    "Bio Oscillating Neuron",
    "Learnable RRF-Tanh",
)

STANDALONE_FAMILY_ORDER = (
    "dz_single",
    "dz_decoupled",
    "multi_phase",
    "simple_neuron",
    "rrf",
    "bio_mlp",
)

CSV_COLUMNS = (
    "entry_id",
    "entry_type",
    "name",
    "part1",
    "part2",
    "category",
    "formula",
    "task",
    "status",
    "parameter_count",
    "seeds_requested",
    "seeds_finished",
    "valid",
    "solved",
    "domain_failures",
    "nonfinite_failures",
    "best_accuracy",
    "mean_accuracy",
    "best_loss",
    "mean_loss",
    "best_mrr",
    "mean_mrr",
    "best_recall_at_1",
    "best_recall_at_5",
    "best_recall_at_10",
    "mean_recall_at_10",
    "best_ndcg_at_10",
    "mean_ndcg_at_10",
    "seconds",
    "execution",
)

_CPU_STOP = None
_JACOBI_TENSOR_CACHE: dict[tuple[float, bool, int, str, Any], tuple[Any, float, Any]] = {}


def timestamp() -> str:
    """Return local ISO-8601 timestamp with millisecond precision."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def hw_stats() -> str:
    """Return live GPU/VRAM/temp/power/CPU/RAM telemetry, or '' if unavailable."""
    parts: list[str] = []
    if HAS_NVML and _NVML_HANDLE is not None:
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
            util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
            temp = pynvml.nvmlDeviceGetTemperature(_NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
            power = pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE) / 1000.0
            parts.extend([
                f"GPU {util.gpu}%",
                f"VRAM {mem.used / 1e9:.1f}/{mem.total / 1e9:.1f}GB",
                f"{temp}°C",
                f"{power:.0f}W",
            ])
        except Exception:
            pass
    if HAS_PSUTIL:
        try:
            ram = psutil.virtual_memory()
            parts.append(f"CPU {psutil.cpu_percent():.0f}%")
            parts.append(f"RAM {ram.used / 1e9:.1f}/{ram.total / 1e9:.1f}GB")
        except Exception:
            pass
    return " | ".join(parts)


def atomic_write_json(path: Path, data: Any) -> Path:
    """Write strict JSON (allow_nan=False) via atomic same-directory replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def open_in_file_manager(path: str | Path) -> None:
    """Open a file or folder in the platform's native file manager."""
    target = str(Path(path))
    if sys.platform.startswith("win"):
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def clean_float(value: Any) -> float | None:
    """Map non-finite numbers to None for strict JSON serialization."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def find_default_jsonl() -> str:
    """Auto-detect a JSONL dataset placed beside this script."""
    preferred = (
        SCRIPT_DIR / "DCDM_big_dataset.jsonl",
        SCRIPT_DIR / "DCDM_big_dataset(1).jsonl",
    )
    for candidate in preferred:
        if candidate.is_file():
            return str(candidate)
    for candidate in sorted(SCRIPT_DIR.glob("*.jsonl")):
        if candidate.name != "trials.jsonl":
            return str(candidate)
    return str(preferred[0])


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

    # --- Simple XOR Neurons (test_xor_simple.py) ---
    StandaloneSpec("Simple Oscillating Neuron", "Simple Neurons", "simple_neuron", "2·sin(ωz + φ)·tanh(z)", {"kind": "oscillating"}),
    StandaloneSpec("Simple Standard Neuron", "Simple Neurons", "simple_neuron", "w·x + b", {"kind": "standard"}),

    # --- Bio-Inspired Neurons & MLPs (bio_inspired_neurons.py / bio_inspired_neurons2.py) ---
    StandaloneSpec("Bio Oscillating Neuron", "Bio-Inspired", "bio_mlp", "sin(ω(w·x+c)+φ)·tanh(w·x+c) + b", {"arch": "single_osc"}),
    StandaloneSpec("Bio Standard MLP", "Bio-Inspired", "bio_mlp", "2-layer ReLU MLP (h=16)", {"arch": "standard_mlp", "hidden": BIO_MLP_DEFAULT_HIDDEN}),
    StandaloneSpec("Bio Oscillating MLP", "Bio-Inspired", "bio_mlp", "2-layer OscillatingLinear MLP (h=16)", {"arch": "osc_mlp", "hidden": BIO_MLP_DEFAULT_HIDDEN}),
    StandaloneSpec("Bio Dendritic MLP", "Bio-Inspired", "bio_mlp", "2-layer DendriticCompartment(4) + Lateral + OscSoma MLP (h=16)", {"arch": "dendritic_mlp", "hidden": BIO_MLP_DEFAULT_HIDDEN, "compartments": 4}),
    StandaloneSpec("Bio Sparse MLP", "Bio-Inspired", "bio_mlp", "2-layer SparseEvent(th=0.5) MLP (h=16)", {"arch": "sparse_mlp", "hidden": BIO_MLP_DEFAULT_HIDDEN, "threshold": 0.5}),
    StandaloneSpec("Bio Hybrid MLP", "Bio-Inspired", "bio_mlp", "2-layer Dendritic(4) + SparseEvent(th=0.3) MLP (h=16)", {"arch": "hybrid_mlp", "hidden": BIO_MLP_DEFAULT_HIDDEN, "compartments": 4, "threshold": 0.3}),

    # --- Learning-to-Rank RRF (RFF-Tanh.py) ---
    StandaloneSpec("Learnable RRF-Tanh", "RRF Learning-to-Rank", "rrf", "tanh(α·Σ softmax(w)·s) / tanh(α)", {"curved": True}),
    StandaloneSpec("Learnable RRF-Linear", "RRF Learning-to-Rank", "rrf", "Σ softmax(w)·s (linear RRF fusion control)", {"curved": False}),
)

STANDALONE_MODELS = {spec.name: spec for spec in _STANDALONE_SPECS}


def standalone_names(category: str | None = None) -> tuple[str, ...]:
    """Return standalone activation names, optionally filtered by category."""
    return tuple(spec.name for spec in _STANDALONE_SPECS if category is None or spec.category == category)


def standalone_categories() -> tuple[str, ...]:
    """Return ordered unique standalone categories."""
    return tuple(dict.fromkeys(spec.category for spec in _STANDALONE_SPECS))


def standalone_effective_param_count(spec: StandaloneSpec, input_dim: int, task: str) -> int:
    """Return exact effective trainable parameter count per seed for a standalone spec."""
    fam = spec.family
    cfg = spec.params
    if fam == "dz_single":
        return input_dim + (2 if cfg["kind"] == "linear" else 4)
    if fam == "dz_decoupled":
        if cfg["mode"] == "single":
            return input_dim + 5
        if cfg["mode"] == "shared":
            return input_dim + 11
        return 3 * (input_dim + 4) + 1
    if fam == "multi_phase":
        if cfg["mode"] == "single":
            return input_dim + 5
        if cfg["mode"] == "shared":
            return input_dim + 9
        br = int(cfg["branches"])
        return br * (input_dim + 4) + 1
    if fam == "simple_neuron":
        return input_dim + (3 if cfg["kind"] == "oscillating" else 1)
    if fam == "rrf":
        if task in ("rrf-ltr", "rrf-toy"):
            return input_dim + (1 if cfg["curved"] else 0)
        return input_dim + (3 if cfg["curved"] else 2)
    # bio_mlp counts are computed directly from tensor shapes.
    return 0


# =============================================================================
# DATASETS & 4-CHANNEL SPARSE LEARNING-TO-RANK (RRF) INDEXER
# =============================================================================

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "her", "his",
    "one", "our", "out", "you", "your", "they", "their", "them", "its", "into",
    "more", "will", "would", "could", "should", "been", "being", "than", "then",
    "when", "where", "which", "who", "whom", "there", "here", "about", "just",
    "also", "only", "very", "even", "such", "some", "each", "other", "much",
    "like", "into", "over", "after", "before", "between", "under", "through",
    "does", "did", "doing", "because", "while", "most", "both", "many", "those",
    "these", "well", "back", "down", "still", "make", "made", "take", "know",
})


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


def _ranks_to_rrf_signals(ranks: np.ndarray) -> np.ndarray:
    """Exact RFF-Tanh.py rank transform: 61 / (60 + rank) for rank > 0, else 0."""
    return np.where(ranks > 0, 61.0 / (60.0 + ranks.astype(np.float64)), 0.0)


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


def _perturb_query_term(word: str, rng: np.random.Generator) -> str:
    """Apply mild stem truncation or interior transposition so Fuzzy Char-3g adds real signal."""
    if len(word) < 6:
        return word
    if rng.random() < 0.5:
        # Stem truncation (e.g. 'repetition' -> 'repetit')
        cut = int(rng.integers(1, 3))
        return word[:-cut]
    # Adjacent interior character swap (realistic typo)
    idx = int(rng.integers(1, len(word) - 2))
    return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]


def _build_rrf_ltr_dataset(
    dataset_path: str | Path,
    train_queries: int,
    test_queries: int,
    top_k: int,
    max_docs: int,
    announce: Callable[[str], None] | None = None,
) -> TaskDataset:
    """Build 4-channel sparse lexical index (TF-IDF, Char-3g Fuzzy, BM25, Jaccard)
    over an intact JSONL text corpus and generate keyword/fuzzy LTR queries.
    """
    from scipy import sparse

    def say(msg: str) -> None:
        if announce is not None:
            announce(msg)

    path = Path(dataset_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"RRF JSONL dataset not found: {path}. Select a valid .jsonl file with 'text' records."
        )

    t0 = time.perf_counter()
    say(f"RRF Index | Reading JSONL corpus {path.name}...")
    texts: list[str] = []
    with path.open("rb" if HAS_ORJSON else "r", **({} if HAS_ORJSON else {"encoding": "utf-8"})) as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                obj = _json_loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            raw = obj.get("text") or obj.get("content") or obj.get("passage") or ""
            if isinstance(raw, str) and raw.strip():
                texts.append(raw)
                if max_docs > 0 and len(texts) >= max_docs:
                    break

    n_docs = len(texts)
    if n_docs < 20:
        raise ValueError(f"JSONL dataset has only {n_docs} usable text records (need at least 20).")

    # --- Single-pass tokenization & CSR term-frequency matrix on intact corpus ---
    t_idx = time.perf_counter()
    vocab: dict[str, int] = {}
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    doc_lengths = np.zeros(n_docs, dtype=np.float32)

    for doc_i, doc_text in enumerate(texts):
        tokens = _WORD_RE.findall(doc_text.lower())
        doc_lengths[doc_i] = float(len(tokens))
        if tokens:
            counts = Counter(tokens)
            for tok, cnt in counts.items():
                wid = vocab.get(tok)
                if wid is None:
                    wid = len(vocab)
                    vocab[tok] = wid
                indices.append(wid)
                data.append(float(cnt))
        indptr.append(len(indices))

    n_vocab = len(vocab)
    if n_vocab == 0:
        raise ValueError("No valid tokens found in JSONL corpus.")

    tf_mat = sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(n_docs, n_vocab),
        dtype=np.float32,
    )
    del indices, data, indptr

    df = np.bincount(tf_mat.indices, minlength=n_vocab).astype(np.float32)
    min_df = 2 if n_docs >= 2000 else 1
    max_df = max(min_df + 1, int(0.65 * n_docs))
    keep_mask = (df >= min_df) & (df <= max_df)
    if int(keep_mask.sum()) >= 50:
        keep_cols = np.flatnonzero(keep_mask)
        tf_mat = tf_mat[:, keep_cols].tocsr()
        inv_vocab = [None] * n_vocab
        for tok, wid in vocab.items():
            inv_vocab[wid] = tok
        kept_words = [inv_vocab[int(c)] for c in keep_cols]
        vocab = {w: i for i, w in enumerate(kept_words) if w is not None}
        df = df[keep_cols]
        n_vocab = len(vocab)
    else:
        kept_words = [""] * n_vocab
        for tok, wid in vocab.items():
            kept_words[wid] = tok

    idf_tfidf = (np.log((float(n_docs) + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    idf_bm25 = np.log(1.0 + (float(n_docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
    avg_dl = max(float(doc_lengths.mean()) if n_docs > 0 else 1.0, 1.0)

    # Channel 0: Sublinear Word TF-IDF Cosine (L2 row-normalized).
    tfidf_data = (1.0 + np.log(tf_mat.data)) * idf_tfidf[tf_mat.indices]
    d_tfidf = sparse.csr_matrix((tfidf_data, tf_mat.indices.copy(), tf_mat.indptr.copy()), shape=tf_mat.shape)
    row_norms = np.sqrt(np.asarray(d_tfidf.multiply(d_tfidf).sum(axis=1)).ravel()).astype(np.float32)
    d_tfidf = sparse.diags(np.where(row_norms > 0.0, 1.0 / row_norms, 0.0)) @ d_tfidf

    # Channel 2: Exact Okapi BM25 (k1=1.5, b=0.75) pre-weighted CSR matrix.
    k1, b_bm25 = 1.5, 0.75
    row_ids = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(tf_mat.indptr))
    dl_norm = k1 * (1.0 - b_bm25 + b_bm25 * (doc_lengths[row_ids] / avg_dl))
    bm25_data = idf_bm25[tf_mat.indices] * (tf_mat.data * (k1 + 1.0)) / (tf_mat.data + dl_norm)
    d_bm25 = sparse.csr_matrix((bm25_data.astype(np.float32), tf_mat.indices.copy(), tf_mat.indptr.copy()), shape=tf_mat.shape)

    # Channel 3: Exact Token-Set Jaccard (binary CSR + doc cardinalities).
    d_bin = sparse.csr_matrix(
        (np.ones_like(tf_mat.data, dtype=np.float32), tf_mat.indices.copy(), tf_mat.indptr.copy()),
        shape=tf_mat.shape,
    )
    doc_card = np.diff(d_bin.indptr).astype(np.float32)

    # Channel 1: Fuzzy Character 3-gram Cosine via vocab->trigram projection.
    tri_vocab: dict[str, int] = {}
    w2c_rows: list[int] = []
    w2c_cols: list[int] = []
    for wid, word in enumerate(kept_words):
        padded = f"_{word}_"
        seen_tris = set()
        for pos in range(len(padded) - 2):
            tri = padded[pos : pos + 3]
            if tri in seen_tris:
                continue
            seen_tris.add(tri)
            tid = tri_vocab.get(tri)
            if tid is None:
                tid = len(tri_vocab)
                tri_vocab[tri] = tid
            w2c_rows.append(wid)
            w2c_cols.append(tid)
    n_tris = max(1, len(tri_vocab))
    w2c = sparse.csr_matrix(
        (np.ones(len(w2c_rows), dtype=np.float32), (np.asarray(w2c_rows, dtype=np.int32), np.asarray(w2c_cols, dtype=np.int32))),
        shape=(n_vocab, n_tris),
        dtype=np.float32,
    )
    d_fuzzy = (d_tfidf @ w2c).tocsr()
    f_norms = np.sqrt(np.asarray(d_fuzzy.multiply(d_fuzzy).sum(axis=1)).ravel()).astype(np.float32)
    d_fuzzy = sparse.diags(np.where(f_norms > 0.0, 1.0 / f_norms, 0.0)) @ d_fuzzy

    say(
        f"RRF Index | Loaded {n_docs:,} docs · built 4 sparse channels "
        f"({n_vocab:,} terms, {n_tris:,} char-3grams) in {time.perf_counter() - t_idx:.2f}s"
    )

    # --- Generate short realistic keyword + light-fuzzy queries from intact docs ---
    # Sampling 4-6 content keywords (with mild stem/typo perturbation on 1-2 words
    # on ~60% of queries) creates hard near-neighbor competition across 150k docs
    # while letting all 4 channels (TF-IDF, Fuzzy, BM25, Jaccard) contribute.
    rng = np.random.default_rng(20261125)
    total_needed = train_queries + test_queries
    perm = rng.permutation(n_docs)
    selected_doc_ids: list[int] = []
    selected_queries: list[str] = []

    for doc_idx_raw in perm:
        doc_idx = int(doc_idx_raw)
        if doc_lengths[doc_idx] < 12:
            continue
        row_start, row_end = tf_mat.indptr[doc_idx], tf_mat.indptr[doc_idx + 1]
        col_ids = tf_mat.indices[row_start:row_end]
        candidates = [
            (kept_words[int(cid)], float(idf_tfidf[int(cid)]))
            for cid in col_ids
            if len(kept_words[int(cid)]) >= 4 and kept_words[int(cid)] not in _STOPWORDS
        ]
        if len(candidates) < 5:
            continue
        # Sample 4 to 6 keywords with IDF-weighted probabilities (neither purely rarest nor stopwords).
        q_len = int(rng.integers(4, min(7, len(candidates) + 1)))
        weights = np.array([w_idf ** 1.25 for _, w_idf in candidates], dtype=np.float64)
        weights /= weights.sum()
        chosen_idx = rng.choice(len(candidates), size=q_len, replace=False, p=weights)
        q_words = [candidates[int(ci)][0] for ci in chosen_idx]
        # Perturb 1-2 words on ~60% of queries so Fuzzy Char-3g shines alongside exact lexical channels.
        if rng.random() < 0.60:
            n_pert = 2 if (q_len >= 5 and rng.random() < 0.40) else 1
            for pi in rng.choice(q_len, size=n_pert, replace=False):
                q_words[int(pi)] = _perturb_query_term(q_words[int(pi)], rng)
        selected_doc_ids.append(doc_idx)
        selected_queries.append(" ".join(q_words))
        if len(selected_doc_ids) >= total_needed:
            break

    del texts

    if len(selected_doc_ids) < 10:
        raise ValueError(
            f"Could only construct {len(selected_doc_ids)} queries from {n_docs} records "
            "(documents need at least 12 words and 5 non-stopword terms)."
        )

    n_train_q = min(train_queries, max(4, (len(selected_doc_ids) * 2) // 3))
    n_test_q = len(selected_doc_ids) - n_train_q

    # --- Build query matrices & retrieve top-K per channel ---
    t_ret = time.perf_counter()
    n_q_total = len(selected_queries)
    qw_indptr = [0]
    qw_indices: list[int] = []
    qw_tf: list[float] = []
    qc_indptr = [0]
    qc_indices: list[int] = []
    qc_tf: list[float] = []
    q_card = np.zeros(n_q_total, dtype=np.float32)

    for qi, q_text in enumerate(selected_queries):
        q_tokens = _WORD_RE.findall(q_text.lower())
        w_counts = Counter(q_tokens)
        matched_unique = 0
        for tok, cnt in w_counts.items():
            wid = vocab.get(tok)
            if wid is not None:
                qw_indices.append(wid)
                qw_tf.append(float(cnt))
                matched_unique += 1
        q_card[qi] = float(max(matched_unique, 1))
        qw_indptr.append(len(qw_indices))

        tri_counts: Counter[int] = Counter()
        for tok in q_tokens:
            padded = f"_{tok}_"
            for pos in range(len(padded) - 2):
                tid = tri_vocab.get(padded[pos : pos + 3])
                if tid is not None:
                    tri_counts[tid] += 1
        for tid, cnt in tri_counts.items():
            qc_indices.append(tid)
            qc_tf.append(float(cnt))
        qc_indptr.append(len(qc_indices))

    q_raw = sparse.csr_matrix(
        (np.asarray(qw_tf, dtype=np.float32), np.asarray(qw_indices, dtype=np.int32), np.asarray(qw_indptr, dtype=np.int64)),
        shape=(n_q_total, n_vocab),
        dtype=np.float32,
    )
    q_bin = sparse.csr_matrix(
        (np.ones_like(q_raw.data, dtype=np.float32), q_raw.indices.copy(), q_raw.indptr.copy()),
        shape=q_raw.shape,
    )
    q_tfidf_data = (1.0 + np.log(q_raw.data)) * idf_tfidf[q_raw.indices]
    q_tfidf = sparse.csr_matrix((q_tfidf_data, q_raw.indices.copy(), q_raw.indptr.copy()), shape=q_raw.shape)
    qn = np.sqrt(np.asarray(q_tfidf.multiply(q_tfidf).sum(axis=1)).ravel()).astype(np.float32)
    q_tfidf = sparse.diags(np.where(qn > 0.0, 1.0 / qn, 0.0)) @ q_tfidf

    q_fuzzy = sparse.csr_matrix(
        (np.asarray(qc_tf, dtype=np.float32), np.asarray(qc_indices, dtype=np.int32), np.asarray(qc_indptr, dtype=np.int64)),
        shape=(n_q_total, n_tris),
        dtype=np.float32,
    )
    if q_fuzzy.nnz > 0:
        q_fuzzy.data = 1.0 + np.log(q_fuzzy.data)
    qfn = np.sqrt(np.asarray(q_fuzzy.multiply(q_fuzzy).sum(axis=1)).ravel()).astype(np.float32)
    q_fuzzy = sparse.diags(np.where(qfn > 0.0, 1.0 / qfn, 0.0)) @ q_fuzzy

    k_eff = min(top_k, n_docs)
    q_chunk = 32
    per_query_candidates: list[tuple[np.ndarray, np.ndarray, int]] = []

    def _top_k_indices(score_row: np.ndarray, k: int) -> np.ndarray:
        nonzero = np.flatnonzero(score_row > 0.0)
        if len(nonzero) == 0:
            return np.empty(0, dtype=np.int32)
        if len(nonzero) <= k:
            order = np.argsort(-score_row[nonzero], kind="mergesort")
            return nonzero[order].astype(np.int32)
        sub_scores = score_row[nonzero]
        part = np.argpartition(-sub_scores, k - 1)[:k]
        top_local = part[np.argsort(-sub_scores[part], kind="mergesort")]
        return nonzero[top_local].astype(np.int32)

    for start_q in range(0, n_q_total, q_chunk):
        end_q = min(start_q + q_chunk, n_q_total)
        s_tfidf = (q_tfidf[start_q:end_q] @ d_tfidf.T).toarray()
        s_fuzzy = (q_fuzzy[start_q:end_q] @ d_fuzzy.T).toarray()
        s_bm25 = (q_bin[start_q:end_q] @ d_bm25.T).toarray()
        inter = (q_bin[start_q:end_q] @ d_bin.T).toarray()
        denom = q_card[start_q:end_q, None] + doc_card[None, :] - inter
        s_jacc = np.where(inter > 0.0, inter / np.maximum(denom, 1.0), 0.0)

        for local_i in range(end_q - start_q):
            qi = start_q + local_i
            true_doc = selected_doc_ids[qi]
            chan_tops = (
                _top_k_indices(s_tfidf[local_i], k_eff),
                _top_k_indices(s_fuzzy[local_i], k_eff),
                _top_k_indices(s_bm25[local_i], k_eff),
                _top_k_indices(s_jacc[local_i], k_eff),
            )
            rank_maps: list[dict[int, int]] = []
            union_docs: dict[int, None] = {}
            for arr in chan_tops:
                rmap: dict[int, int] = {}
                for rank_idx, doc_id in enumerate(arr.tolist(), start=1):
                    rmap[doc_id] = rank_idx
                    union_docs[doc_id] = None
                rank_maps.append(rmap)

            cand_docs = list(union_docs.keys())
            if not cand_docs:
                per_query_candidates.append((np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.float64), -1))
                continue
            ranks_arr = np.zeros((len(cand_docs), 4), dtype=np.int32)
            labels_arr = np.zeros(len(cand_docs), dtype=np.float64)
            pos_local = -1
            for row_i, doc_id in enumerate(cand_docs):
                for ch_i in range(4):
                    ranks_arr[row_i, ch_i] = rank_maps[ch_i].get(doc_id, 0)
                if doc_id == true_doc:
                    labels_arr[row_i] = 1.0
                    pos_local = row_i
            per_query_candidates.append((_ranks_to_rrf_signals(ranks_arr), labels_arr, pos_local))

    train_x_parts: list[np.ndarray] = []
    train_y_parts: list[np.ndarray] = []
    train_hits = 0
    for sigs, labs, pos_local in per_query_candidates[:n_train_q]:
        if pos_local >= 0:
            train_hits += 1
            train_x_parts.append(sigs)
            train_y_parts.append(labs)

    if not train_x_parts:
        raise ValueError(
            "None of the training queries recovered their source document in any of the 4 channels. "
            "Check the JSONL text quality or increase --rrf-top-k."
        )

    train_x = np.concatenate(train_x_parts, axis=0)
    train_y = np.concatenate(train_y_parts, axis=0)

    test_x_parts: list[np.ndarray] = []
    test_y_parts: list[np.ndarray] = []
    test_slices: list[tuple[int, int, int]] = []
    cursor = 0
    test_hits = 0
    for sigs, labs, pos_local in per_query_candidates[n_train_q:]:
        if pos_local >= 0:
            test_hits += 1
        n_c = len(labs)
        test_x_parts.append(sigs)
        test_y_parts.append(labs)
        test_slices.append((cursor, cursor + n_c, pos_local))
        cursor += n_c

    test_x = np.concatenate(test_x_parts, axis=0) if test_x_parts else np.zeros((0, 4), dtype=np.float64)
    test_y = np.concatenate(test_y_parts, axis=0) if test_y_parts else np.zeros(0, dtype=np.float64)

    def _score_baseline(weight_vec: np.ndarray) -> dict[str, float]:
        pos_ranks = np.full(len(test_slices), np.inf, dtype=np.float64)
        for qi, (s0, s1, pos_local) in enumerate(test_slices):
            if pos_local < 0 or s1 <= s0:
                continue
            sc = test_x[s0:s1] @ weight_vec
            pos_sc = sc[pos_local]
            gt = int(np.count_nonzero(sc > pos_sc))
            eq = int(np.count_nonzero(sc == pos_sc)) - 1
            pos_ranks[qi] = 1.0 + gt + 0.5 * eq
        return _compute_ltr_metrics_from_ranks(pos_ranks)

    baselines: dict[str, dict[str, float]] = {}
    for ch_i, ch_name in enumerate(RRF_CHANNEL_NAMES):
        w = np.zeros(4, dtype=np.float64)
        w[ch_i] = 1.0
        baselines[ch_name] = _score_baseline(w)
    baselines["Uniform RRF (equal)"] = _score_baseline(np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64))
    baselines["Fixed RRF (0.45/0.20/0.20/0.15)"] = _score_baseline(np.array([0.45, 0.20, 0.20, 0.15], dtype=np.float64))

    pool_recall = test_hits / max(1, n_test_q)
    say(
        f"RRF Index | Retrieved {len(train_y):,} train rows ({train_hits}/{n_train_q} hits) & "
        f"{len(test_y):,} test rows ({test_hits}/{n_test_q} pool recall = {pool_recall:.2%}) "
        f"in {time.perf_counter() - t_ret:.2f}s"
    )
    for bname, bmetrics in baselines.items():
        say(
            f"RRF Baseline | {bname:32s} | MRR {bmetrics['mrr']:.4f} | "
            f"R@1 {bmetrics['recall_at_1']:.2%} | R@5 {bmetrics['recall_at_5']:.2%} | "
            f"R@10 {bmetrics['recall_at_10']:.2%} | nDCG@10 {bmetrics['ndcg_at_10']:.4f}"
        )

    metadata = {
        "dataset_path": str(path.resolve()),
        "corpus_documents": n_docs,
        "vocabulary_size": n_vocab,
        "char_trigrams": n_tris,
        "channels": list(RRF_CHANNEL_NAMES),
        "rrf_formula": "61 / (60 + rank) if rank > 0 else 0.0",
        "top_k_per_channel": k_eff,
        "train_queries": n_train_q,
        "train_query_hits": train_hits,
        "train_rows": int(len(train_y)),
        "train_positives": int(train_y.sum()),
        "test_queries": n_test_q,
        "test_query_hits": test_hits,
        "test_rows": int(len(test_y)),
        "pool_recall": pool_recall,
        "baselines": baselines,
        "index_seconds": round(time.perf_counter() - t0, 4),
    }

    return TaskDataset(
        task="rrf-ltr",
        input_dim=4,
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        is_ltr=True,
        balanced_minibatch=True,
        test_query_slices=tuple(test_slices),
        metadata=metadata,
    )


def prepare_dataset(
    task: str,
    *,
    dataset_path: str = "",
    train_points: int = 3072,
    test_points: int = 10000,
    rrf_train_queries: int = 192,
    rrf_test_queries: int = 96,
    rrf_top_k: int = 50,
    rrf_max_docs: int = 0,
    announce: Callable[[str], None] | None = None,
) -> TaskDataset:
    """Build or load the dataset once up front before training begins."""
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

    if task == "rrf-toy":
        ranks = np.asarray(RRF_TOY_RANKS, dtype=np.int32)
        x = _ranks_to_rrf_signals(ranks)
        y = np.asarray(RRF_TOY_TARGETS, dtype=np.float64)
        return TaskDataset(
            task=task,
            input_dim=4,
            train_x=x,
            train_y=y,
            test_x=x,
            test_y=y,
            metadata={
                "definition": "8-row RRF merge/keep table from RFF-Tanh.py",
                "channels": list(RRF_TOY_CHANNEL_NAMES),
                "train_rows": 8,
                "test_rows": 8,
            },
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
        return _build_rrf_ltr_dataset(
            dataset_path=dataset_path,
            train_queries=rrf_train_queries,
            test_queries=rrf_test_queries,
            top_k=rrf_top_k,
            max_docs=rrf_max_docs,
            announce=announce,
        )

    raise ValueError(f"Unknown task: {task!r}")


# =============================================================================
# DETERMINISTIC PARAMETER INITIALIZERS & MINIBATCH SCHEDULER
# =============================================================================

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
            n_pos = max(1, batch_size // 4)
            n_neg = max(1, batch_size - n_pos)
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
) -> tuple[Any, str, bool]:
    """Run any fixed-shape batch object (pairs or standalone family) with CUDA Graph replay."""
    batch = make_batch_fn()
    completed = 0
    mode = "cpu_batched" if device == "cpu" else "cuda_eager"
    graph = None

    if device != "cpu" and graph_enabled and steps > 2 and not cancel.is_set():
        try:
            graph = _capture_cuda_step_graph(torch, batch)
        except (AttributeError, RuntimeError) as exc:
            if _is_cuda_oom(exc):
                raise
            announce(f"CUDA graph unavailable, falling back to eager batching: {str(exc).splitlines()[0]}")
            batch = make_batch_fn()
            graph = None
        else:
            completed = 2
            mode = "cuda_graph"

    step_fn = graph.replay if graph is not None else batch.step
    while completed < steps and not cancel.is_set():
        end = min(completed + CUDA_CHECK_INTERVAL, steps)
        for step_idx in range(completed, end):
            batch.load_minibatch(step_idx)
            step_fn()
        completed = end
        if batch.active_count() == 0:
            break

    cancelled = cancel.is_set() and completed < steps
    return batch, mode, cancelled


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

        for start in range(0, n_test, eval_batch_size):
            end = min(start + eval_batch_size, n_test)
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

        out_dict: dict[str, np.ndarray] = {
            "code": eval_code.cpu().numpy(),
            "loss": (loss_sum / max(1, n_test)).cpu().numpy(),
            "accuracy": (correct_sum / max(1, n_test)).cpu().numpy(),
        }

        if dataset.is_ltr and dataset.test_query_slices:
            n_q = len(dataset.test_query_slices)
            rr_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
            r1_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
            r5_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
            r10_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)
            ndcg10_sum = torch.zeros(n_fits, device=device, dtype=torch.float64)

            for s0, s1, pos_local in dataset.test_query_slices:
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

                healthy = eval_code.eq(_BATCH_HEALTHY)
                pos_score = scores[:, pos_local : pos_local + 1]
                gt = (scores > pos_score).sum(dim=1).to(torch.float64)
                eq = ((scores == pos_score).sum(dim=1) - 1).clamp_min(0).to(torch.float64)
                rank = 1.0 + gt + 0.5 * eq

                rr_sum += torch.where(healthy, 1.0 / rank, 0.0)
                r1_sum += torch.where(healthy & (rank <= 1.0), 1.0, 0.0)
                r5_sum += torch.where(healthy & (rank <= 5.0), 1.0, 0.0)
                r10_sum += torch.where(healthy & (rank <= 10.0), 1.0, 0.0)
                ndcg10_sum += torch.where(healthy & (rank <= 10.0), 1.0 / torch.log2(rank + 1.0), 0.0)

            out_dict["code"] = eval_code.cpu().numpy()
            out_dict["mrr"] = (rr_sum / n_q).cpu().numpy()
            out_dict["recall_at_1"] = (r1_sum / n_q).cpu().numpy()
            out_dict["recall_at_5"] = (r5_sum / n_q).cpu().numpy()
            out_dict["recall_at_10"] = (r10_sum / n_q).cpu().numpy()
            out_dict["ndcg_at_10"] = (ndcg10_sum / n_q).cpu().numpy()

    return out_dict


def _decode_failure_code(code: int, name1: str = "Part 1", name2: str = "Part 2") -> tuple[str, str | None, str | None]:
    """Translate internal numeric failure code into (status, stage, error)."""
    if code == _BATCH_HEALTHY:
        return "ok", None, None
    if code == _BATCH_DOMAIN1:
        return "domain", "part1", f"Domain violation in {name1}"
    if code == _BATCH_DOMAIN2:
        return "domain", "part2", f"Domain violation in {name2}"
    mapping = {
        _BATCH_PROJECTION: ("projection", "Non-finite projection z or phase u"),
        _BATCH_NONFINITE1: ("part1", f"{name1} returned a non-finite value"),
        _BATCH_NONFINITE2: ("part2", f"{name2} returned a non-finite value"),
        _BATCH_LOSS: ("loss", "Non-finite logits or BCE loss"),
        _BATCH_GRADIENT: ("gradient", "Non-finite parameter gradient"),
    }
    stage, error = mapping.get(code, ("runtime", f"Failure code {code}"))
    return "nonfinite", stage, error


# =============================================================================
# VECTORIZED BATCHED WIGGLE PAIR ENGINE
# =============================================================================

class _ActivationGroups:
    def __init__(self, torch, activations, seeds: int, device):
        groups: dict[ActivationSpec, list[int]] = {}
        for index, activation in enumerate(activations):
            groups.setdefault(activation, []).extend(range(index * seeds, (index + 1) * seeds))
        self.activations = tuple(groups)
        self.sizes = tuple(map(len, groups.values()))
        order = [row for rows in groups.values() for row in rows]
        inverse = [0] * len(order)
        for index, row in enumerate(order):
            inverse[row] = index
        self.order = torch.tensor(order, device=device, dtype=torch.int64)
        self.inverse = torch.tensor(inverse, device=device, dtype=torch.int64)

    def evaluate(self, torch, inputs):
        chunks = inputs.index_select(0, self.order).split(self.sizes, dim=0)
        outputs = []
        masks = []
        for activation, values in zip(self.activations, chunks):
            masks.append(activation.valid_mask(torch, values))
            outputs.append(activation.evaluate(torch, values))
        return (
            torch.cat(outputs).index_select(0, self.inverse),
            torch.cat(masks).index_select(0, self.inverse),
        )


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
        starting_points = torch.stack(
            [initial_pair_parameters(torch, seed, initialization, self.input_dim) for seed in self.seed_ids]
        )
        params = starting_points.repeat((len(self.pairs), 1)).to(**options)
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
            count = self.completed.clamp_min(1).to(torch.float64)[:, None]
            step_size = (-self.learning_rate / (1.0 - 0.9 ** count)).to(self.params.dtype)
            correction = (1.0 - 0.999 ** count).sqrt().to(self.params.dtype)
            denominator = (self.exp_avg_sq.sqrt() / correction).add_(1e-8)
            estimate = self.params.addcdiv(step_size * self.exp_avg, denominator)
            self.params.copy_(torch.where(rows, estimate, self.params))

    def active_count(self) -> int:
        return int((self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)).sum().item())

    def export_cpu_state(self) -> dict[str, Any]:
        return {
            "params": self.params.detach().cpu(),
            "status": self.status.detach().cpu(),
            "completed": self.completed.detach().cpu(),
        }


# =============================================================================
# VECTORIZED MULTI-MODEL STANDALONE FAMILY ENGINES (ALL MODELS × ALL SEEDS)
# =============================================================================

def _seed_randn_rows(torch, seed_ids: tuple[int, ...], shape_per_seed: tuple[int, ...], std: float = 1.0, mean: float = 0.0, salt: int = 0):
    rows = []
    for s in seed_ids:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261116 + s * 1009 + salt)
        rows.append(torch.randn(shape_per_seed, generator=gen, dtype=torch.float64) * std + mean)
    return torch.stack(rows, dim=0)


def _seed_uniform_rows(torch, seed_ids: tuple[int, ...], shape_per_seed: tuple[int, ...], bound: float, salt: int = 0):
    rows = []
    for s in seed_ids:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261116 + s * 1009 + salt)
        rows.append((torch.rand(shape_per_seed, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * bound)
    return torch.stack(rows, dim=0)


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
        self.is_rrf_prob = (family == "rrf" and task in ("rrf-ltr", "rrf-toy"))
        self.weight_decay = 0.01 if family == "rrf" else 0.0
        self.grad_clip = 1.0 if family == "simple_neuron" else 0.0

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
        self.exp_avg = [torch.zeros_like(p) for p in self.param_list]
        self.exp_avg_sq = [torch.zeros_like(p) for p in self.param_list]
        self.status = torch.zeros(self.n_fits, device=self.device, dtype=torch.int8)
        self.completed = torch.zeros(self.n_fits, device=self.device, dtype=torch.int64)

    def _tile_for_models(self, per_seed_cpu):
        # Copy identical per-seed starting values into every model in the family.
        reps = (self.n_models,) + (1,) * (per_seed_cpu.ndim - 1)
        return per_seed_cpu.repeat(reps).to(device=self.device, dtype=self.dtype)

    def _make_param(self, name: str, tensor) -> None:
        self.tensors[name] = tensor.detach().clone().requires_grad_(True)

    def _init_family(self) -> None:
        torch = self.torch
        fam = self.family
        d = self.input_dim
        m_cnt = self.n_models
        s_cnt = self.seeds

        if fam == "dz_single":
            self._make_param("w", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (d,), std=1.0, salt=1)))
            self._make_param("c", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=1.0, salt=2)))
            self._make_param("omega", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, mean=3.0, salt=3)))
            self._make_param("phi", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, salt=4)))
            self._make_param("beta", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.1, salt=5)))

            kind_map = {"linear": 0, "tanh": 1, "sin": 2, "sn": 3}
            kinds = [kind_map[sp.params["kind"]] for sp in self.specs]
            use_tanh = [sp.params["gate"] == "tanh" for sp in self.specs]
            coeffs = np.zeros((m_cnt, JACOBI_FOURIER_TERMS), dtype=np.float64)
            scales = np.ones(m_cnt, dtype=np.float64)
            for mi, sp in enumerate(self.specs):
                if sp.params["kind"] == "sn":
                    co, sc, _ = jacobi_fourier_series(sp.params["m"], JACOBI_FOURIER_TERMS)
                    coeffs[mi] = co
                    scales[mi] = 1.0 if sp.params["normalised"] else sc
            self.buffers["kind"] = torch.tensor(kinds, device=self.device, dtype=torch.int64).repeat_interleave(s_cnt).unsqueeze(1)
            self.buffers["use_tanh"] = torch.tensor(use_tanh, device=self.device, dtype=torch.bool).repeat_interleave(s_cnt).unsqueeze(1)
            self.buffers["coeff"] = torch.tensor(coeffs, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(1)
            self.buffers["scale"] = torch.tensor(scales, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt).unsqueeze(1)
            self.buffers["harmonics"] = torch.arange(1, 2 * JACOBI_FOURIER_TERMS, 2, device=self.device, dtype=self.dtype).view(1, 1, -1)

        elif fam == "dz_decoupled":
            self._make_param("w", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (3, d), std=0.9, salt=11)))
            self._make_param("c", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (3,), std=0.4, salt=12)))
            self._make_param("omega", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (3,), std=0.25, mean=2.8, salt=13)))
            base_phi = torch.tensor([-2.0 * math.pi / 3.0, 0.0, 2.0 * math.pi / 3.0], dtype=torch.float64)
            self._make_param("phi", self._tile_for_models(base_phi.unsqueeze(0) + _seed_randn_rows(torch, self.seed_ids, (3,), std=0.35, salt=14)))
            self._make_param("amp", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (3,), std=0.12, mean=0.85, salt=15)))
            self._make_param("beta", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.05, salt=16)))

            is_shared = [sp.params["mode"] == "shared" for sp in self.specs]
            masks = [[1.0, 0.0, 0.0] if sp.params["mode"] == "single" else [1.0, 1.0, 1.0] for sp in self.specs]
            coeffs = np.zeros((m_cnt, 3, JACOBI_FOURIER_TERMS), dtype=np.float64)
            scales = np.zeros((m_cnt, 3), dtype=np.float64)
            for mi, sp in enumerate(self.specs):
                for k, m_val in enumerate(sp.params["ms"]):
                    co, sc, _ = jacobi_fourier_series(m_val, JACOBI_FOURIER_TERMS)
                    coeffs[mi, k] = co
                    scales[mi, k] = 1.0 if sp.params["normalised"] else sc
            self.buffers["is_shared"] = torch.tensor(is_shared, device=self.device, dtype=torch.bool).repeat_interleave(s_cnt).view(-1, 1, 1)
            self.buffers["mask"] = torch.tensor(masks, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(-1)
            self.buffers["coeff"] = torch.tensor(coeffs, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(2)
            self.buffers["scales"] = torch.tensor(scales, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(-1)
            self.buffers["harmonics"] = torch.arange(1, 2 * JACOBI_FOURIER_TERMS, 2, device=self.device, dtype=self.dtype).view(1, 1, 1, -1)

        elif fam == "multi_phase":
            # Build per-model initializers respecting single/shared/2-branch/3-branch scales.
            w_parts, c_parts, om_parts, phi_parts, g_parts, r_parts, i_parts, b_parts = [], [], [], [], [], [], [], []
            mode_ids, offsets_list, br_masks = [], [], []
            w_base = _seed_randn_rows(torch, self.seed_ids, (3, d), std=1.0, salt=24)
            c_ind = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.3, mean=1.3, salt=25)
            om_ind = _seed_randn_rows(torch, self.seed_ids, (3,), std=0.25, mean=2.0, salt=26)
            phi_s = _seed_randn_rows(torch, self.seed_ids, (1,), std=0.7, salt=22)

            for sp in self.specs:
                mode = sp.params["mode"]
                br = int(sp.params["branches"])
                mode_ids.append(0 if mode == "single" else 1 if mode == "shared" else 2)
                offsets_list.append(list(sp.params["offsets"]))
                br_masks.append([1.0 if k < br else 0.0 for k in range(3)])
                w_parts.append(w_base)
                if mode in ("single", "shared"):
                    c_parts.append(torch.full((s_cnt, 3), 0.7, dtype=torch.float64))
                    om_parts.append(torch.full((s_cnt, 3), 1.9, dtype=torch.float64))
                else:
                    c_parts.append(c_ind)
                    om_parts.append(om_ind)
                phi_parts.append(phi_s)
                g_parts.append(torch.full((s_cnt, 1), 2.0, dtype=torch.float64))
                r_init = [1.7, -0.4, 0.8] if br == 3 else [1.7, -0.4, 0.0]
                i_init = [0.2, -0.3, 0.1] if br == 3 else [0.2, -0.3, 0.0]
                r_parts.append(torch.tensor(r_init, dtype=torch.float64).unsqueeze(0).expand(s_cnt, -1))
                i_parts.append(torch.tensor(i_init, dtype=torch.float64).unsqueeze(0).expand(s_cnt, -1))
                b_parts.append(torch.zeros((s_cnt, 1), dtype=torch.float64))

            self._make_param("w", torch.cat(w_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("c", torch.cat(c_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("omega", torch.cat(om_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("phi", torch.cat(phi_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("gain", torch.cat(g_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("real", torch.cat(r_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("imag", torch.cat(i_parts, dim=0).to(device=self.device, dtype=self.dtype))
            self._make_param("bias", torch.cat(b_parts, dim=0).to(device=self.device, dtype=self.dtype))

            self.buffers["mode_id"] = torch.tensor(mode_ids, device=self.device, dtype=torch.int64).repeat_interleave(s_cnt).unsqueeze(1)
            self.buffers["offsets"] = torch.tensor(offsets_list, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(-1)
            self.buffers["branch_mask"] = torch.tensor(br_masks, device=self.device, dtype=self.dtype).repeat_interleave(s_cnt, dim=0).unsqueeze(-1)

        elif fam == "simple_neuron":
            self._make_param("w", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (d,), std=2.0, salt=31)))
            self._make_param("b", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.5, salt=32)))
            self._make_param("omega", torch.full((self.n_fits, 1), 3.0, device=self.device, dtype=self.dtype))
            self._make_param("phi", torch.zeros((self.n_fits, 1), device=self.device, dtype=self.dtype))
            is_osc = [sp.params["kind"] == "oscillating" for sp in self.specs]
            self.buffers["is_osc"] = torch.tensor(is_osc, device=self.device, dtype=torch.bool).repeat_interleave(s_cnt).unsqueeze(1)

        elif fam == "rrf":
            is_curved = [bool(sp.params["curved"]) for sp in self.specs]
            self.buffers["is_curved"] = torch.tensor(is_curved, device=self.device, dtype=torch.bool).repeat_interleave(s_cnt).unsqueeze(1)
            if self.is_rrf_prob:
                base_logw = torch.tensor([0.45, 0.20, 0.20, 0.15][:d], dtype=torch.float64).log()
                jitter = _seed_randn_rows(torch, self.seed_ids, (d,), std=0.15, salt=171)
                log_a = _seed_randn_rows(torch, self.seed_ids, (1,), std=0.20, salt=172)
                for idx, sid in enumerate(self.seed_ids):
                    if sid == 0:
                        jitter[idx].zero_()
                        log_a[idx].zero_()
                self._make_param("weights", self._tile_for_models(base_logw.unsqueeze(0) + jitter))
                self._make_param("log_alpha", self._tile_for_models(log_a))
            else:
                self._make_param("w", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (d,), std=1.0, salt=173)))
                self._make_param("c", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.4, salt=174)))
                self._make_param("b", torch.zeros((self.n_fits, 1), device=self.device, dtype=self.dtype))
                self._make_param("log_alpha", self._tile_for_models(_seed_randn_rows(torch, self.seed_ids, (1,), std=0.20, salt=175)))
        else:
            raise ValueError(f"Unsupported homogeneous family: {fam}")

    def load_minibatch(self, step_idx: int) -> None:
        if self.schedule is None:
            return
        ids = self.schedule[step_idx]
        self.batch_x.copy_(self.train_x.index_select(0, ids))
        self.batch_y.copy_(self.train_y.index_select(0, ids))

    def forward_on(self, x_mat, y_vec=None):
        torch = self.torch
        fam = self.family
        t = self.tensors
        b = self.buffers

        if fam == "dz_single":
            z = (x_mat @ t["w"].T).T + t["c"]
            u = t["omega"] * z + t["phi"]
            sn_val = (torch.sin((u * b["scale"]).unsqueeze(-1) * b["harmonics"]) * b["coeff"]).sum(dim=-1)
            k = b["kind"]
            f = torch.where(k == 0, z, torch.where(k == 1, torch.tanh(u), torch.where(k == 2, torch.sin(u), sn_val)))
            gate = torch.where(b["use_tanh"], torch.tanh(z), torch.ones_like(z))
            out = 2.0 * (f * gate + t["beta"])

        elif fam == "dz_decoupled":
            z = torch.einsum("fki,ni->fkn", t["w"], x_mat) + t["c"].unsqueeze(-1)
            z = torch.where(b["is_shared"], z[:, 0:1, :].expand_as(z), z)
            angle = (t["omega"].unsqueeze(-1) * z + t["phi"].unsqueeze(-1)) * b["scales"]
            wave = (torch.sin(angle.unsqueeze(-1) * b["harmonics"]) * b["coeff"]).sum(dim=-1)
            act = (t["amp"].unsqueeze(-1) * wave * torch.tanh(z) * b["mask"]).sum(dim=1) + t["beta"]
            out = 2.0 * act

        elif fam == "multi_phase":
            z_all = torch.einsum("fki,ni->fkn", t["w"], x_mat) + t["c"].unsqueeze(-1)
            z0 = z_all[:, 0, :]
            out_single = t["gain"] * torch.sin(t["omega"][:, 0:1] * z0 + t["phi"]) * torch.tanh(z0) + t["bias"]
            theta_sh = z0.unsqueeze(1) * t["omega"][:, 0:1].unsqueeze(-1) + b["offsets"]
            out_shared = (torch.sin(theta_sh) * t["real"].unsqueeze(-1) + torch.cos(theta_sh) * t["imag"].unsqueeze(-1)).sum(dim=1) * torch.tanh(z0) + t["bias"]
            theta_in = z_all * t["omega"].unsqueeze(-1) + b["offsets"]
            out_indep = (b["branch_mask"] * torch.tanh(z_all) * (torch.sin(theta_in) * t["real"].unsqueeze(-1) + torch.cos(theta_in) * t["imag"].unsqueeze(-1))).sum(dim=1) + t["bias"]
            m = b["mode_id"]
            out = torch.where(m == 0, out_single, torch.where(m == 1, out_shared, out_indep))

        elif fam == "simple_neuron":
            z = (x_mat @ t["w"].T).T + t["b"]
            out = torch.where(b["is_osc"], 2.0 * torch.sin(t["omega"] * z + t["phi"]) * torch.tanh(z), z)

        elif fam == "rrf":
            alpha = t["log_alpha"].exp().clamp(min=1e-4, max=50.0)
            if self.is_rrf_prob:
                weights = torch.nn.functional.softmax(t["weights"], dim=-1)
                fused = (x_mat @ weights.T).T
                curved = torch.tanh(alpha * fused) / torch.tanh(alpha)
                out = torch.where(b["is_curved"], curved, fused.clamp(0.0, 1.0))
            else:
                z = (x_mat @ t["w"].T).T + t["c"]
                curved = 2.0 * (torch.tanh(alpha * z) / torch.tanh(alpha) + t["b"])
                out = torch.where(b["is_curved"], curved, 2.0 * (z + t["b"]))
        else:
            raise ValueError(fam)

        if y_vec is not None:
            target = y_vec.unsqueeze(0).expand_as(out)
            if self.is_rrf_prob:
                loss = torch.nn.functional.binary_cross_entropy(out.clamp(1e-7, 1.0 - 1e-7), target, reduction="none").mean(dim=1)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target, reduction="none").mean(dim=1)
            ok = torch.isfinite(out).all(1) & torch.isfinite(loss)
        else:
            loss = None
            ok = torch.isfinite(out).all(1)
        code = torch.where(ok, _BATCH_HEALTHY, _BATCH_LOSS)
        return out, loss, code

    def step(self) -> None:
        torch = self.torch
        with torch.enable_grad():
            active = self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)
            _, loss, code = self.forward_on(self.batch_x, self.batch_y)
            healthy = active & code.eq(_BATCH_HEALTHY)
            grads = torch.autograd.grad(loss, self.param_list, grad_outputs=healthy.to(self.dtype), allow_unused=True)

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

            for p, m1, m2, g in zip(self.param_list, self.exp_avg, self.exp_avg_sq, grads):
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
                p_dec = p * (1.0 - self.learning_rate * self.weight_decay) if self.weight_decay > 0.0 else p
                estimate = p_dec.addcdiv(step_size.view(bcast) * m1, denom)
                p.copy_(torch.where(mask, estimate, p))

    def active_count(self) -> int:
        return int((self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)).sum().item())

    def export_cpu_state(self) -> dict[str, Any]:
        return {
            "tensors": {k: self.tensors[k].detach().cpu() for k in self.param_keys},
            "status": self.status.detach().cpu(),
            "completed": self.completed.detach().cpu(),
        }

    def load_cpu_state(self, state: dict[str, Any]) -> None:
        with self.torch.no_grad():
            for k, v in state["tensors"].items():
                self.tensors[k].copy_(v.to(device=self.device, dtype=self.dtype))
            self.status.copy_(state["status"].to(device=self.device))
            self.completed.copy_(state["completed"].to(device=self.device))


class _BioArchModule:
    """Single vectorized bio-inspired architecture batched across S seeds."""

    def __init__(self, torch, spec: StandaloneSpec, seed_ids: tuple[int, ...], input_dim: int, device, dtype):
        self.torch = torch
        self.spec = spec
        self.seeds = len(seed_ids)
        self.device = device
        self.dtype = dtype
        self.tensors: dict[str, Any] = {}
        self.buffers: dict[str, Any] = {}

        def make_p(name: str, t):
            self.tensors[name] = t.to(device=device, dtype=dtype).detach().clone().requires_grad_(True)

        def init_lin(prefix: str, in_f: int, out_f: int, salt: int):
            bound = 1.0 / math.sqrt(max(1, in_f))
            make_p(f"{prefix}_w", _seed_uniform_rows(torch, seed_ids, (out_f, in_f), bound, salt))
            make_p(f"{prefix}_b", _seed_uniform_rows(torch, seed_ids, (out_f,), bound, salt + 1))

        def init_osc(prefix: str, feat: int, salt: int):
            make_p(f"{prefix}_omega", _seed_randn_rows(torch, seed_ids, (feat,), std=0.1, mean=1.0, salt=salt))
            make_p(f"{prefix}_phi", _seed_randn_rows(torch, seed_ids, (feat,), std=0.1, mean=0.0, salt=salt + 1))
            make_p(f"{prefix}_base", torch.zeros((self.seeds, feat), dtype=torch.float64))

        def init_dend(prefix: str, in_f: int, out_f: int, comps: int, salt: int):
            comp_size = in_f // comps if in_f % comps == 0 else (in_f // comps) + 1
            pad_size = comp_size * comps - in_f
            self.buffers[f"{prefix}_meta"] = (comps, comp_size, pad_size)
            bc = 1.0 / math.sqrt(max(1, comp_size))
            make_p(f"{prefix}_cw", _seed_uniform_rows(torch, seed_ids, (comps, out_f, comp_size), bc, salt))
            make_p(f"{prefix}_cb", _seed_uniform_rows(torch, seed_ids, (comps, out_f), bc, salt + 1))
            eye = torch.eye(comps, dtype=torch.float64).unsqueeze(0).expand(self.seeds, -1, -1)
            make_p(f"{prefix}_lat", eye * 0.5 + _seed_randn_rows(torch, seed_ids, (comps, comps), std=0.1, salt=salt + 2))
            init_lin(f"{prefix}_soma", out_f * comps * 2, out_f, salt + 3)
            init_osc(f"{prefix}_osc", out_f, salt + 5)

        def init_sparse(prefix: str, in_f: int, out_f: int, salt: int):
            init_lin(f"{prefix}_gate", in_f, in_f, salt)
            init_lin(f"{prefix}_tx", in_f, out_f, salt + 2)

        cfg = spec.params
        arch = cfg["arch"]
        if arch == "single_osc":
            init_lin("l0", input_dim, 1, 41)
            init_osc("o0", 1, 43)
        else:
            h = int(cfg["hidden"])
            if arch == "standard_mlp":
                init_lin("l0", input_dim, h, 51)
                init_lin("l1", h, h, 53)
                init_lin("out", h, 1, 55)
            elif arch == "osc_mlp":
                init_lin("l0", input_dim, h, 61)
                init_osc("o0", h, 63)
                init_lin("l1", h, h, 65)
                init_osc("o1", h, 67)
                init_lin("out", h, 1, 69)
            elif arch == "dendritic_mlp":
                c = int(cfg["compartments"])
                init_dend("d0", input_dim, h, c, 71)
                init_dend("d1", h, h, c, 81)
                init_lin("out", h, 1, 91)
            elif arch == "sparse_mlp":
                init_sparse("s0", input_dim, h, 101)
                init_sparse("s1", h, h, 106)
                init_lin("out", h, 1, 111)
            elif arch == "hybrid_mlp":
                c = int(cfg["compartments"])
                init_dend("d0", input_dim, h, c, 121)
                init_sparse("s0", h, h, 131)
                init_dend("d1", h, h, c, 141)
                init_sparse("s1", h, h, 151)
                init_lin("out", h, 1, 161)

        self.param_keys = tuple(sorted(self.tensors))
        self.param_list = [self.tensors[k] for k in self.param_keys]
        self.param_count = sum(p.numel() // self.seeds for p in self.param_list)

    def _lin(self, x, prefix: str):
        return self.torch.einsum("sni,soi->sno", x, self.tensors[f"{prefix}_w"]) + self.tensors[f"{prefix}_b"].unsqueeze(1)

    def _osc(self, x, prefix: str):
        om = self.tensors[f"{prefix}_omega"].unsqueeze(1)
        ph = self.tensors[f"{prefix}_phi"].unsqueeze(1)
        ba = self.tensors[f"{prefix}_base"].unsqueeze(1)
        return self.torch.sin(om * x + ph) * self.torch.tanh(x) + ba

    def _dend(self, x, prefix: str):
        torch = self.torch
        comps, comp_size, pad_size = self.buffers[f"{prefix}_meta"]
        if pad_size > 0:
            x = torch.nn.functional.pad(x, (0, pad_size))
        s, n, _ = x.shape
        x_c = x.reshape(s, n, comps, comp_size)
        comp_out = torch.tanh(torch.einsum("snci,scoi->snco", x_c, self.tensors[f"{prefix}_cw"]) + self.tensors[f"{prefix}_cb"].unsqueeze(1))
        lat_out = torch.einsum("snkd,skl->snld", comp_out, self.tensors[f"{prefix}_lat"])
        integrated = torch.cat((comp_out.reshape(s, n, -1), lat_out.reshape(s, n, -1)), dim=-1)
        return self._osc(self._lin(integrated, f"{prefix}_soma"), f"{prefix}_osc")

    def _sparse(self, x, prefix: str, th: float):
        torch = self.torch
        v = torch.sigmoid(self._lin(x, f"{prefix}_gate"))
        spike = torch.sigmoid((v - th) * 10.0)
        return torch.nn.functional.relu(self._lin(x * spike, f"{prefix}_tx"))

    def forward_on(self, x_mat, y_vec=None):
        torch = self.torch
        x = x_mat.unsqueeze(0).expand(self.seeds, -1, -1)
        cfg = self.spec.params
        arch = cfg["arch"]
        if arch == "single_osc":
            out = 2.0 * self._osc(self._lin(x, "l0"), "o0").squeeze(-1)
        elif arch == "standard_mlp":
            out = self._lin(torch.nn.functional.relu(self._lin(torch.nn.functional.relu(self._lin(x, "l0")), "l1")), "out").squeeze(-1)
        elif arch == "osc_mlp":
            out = self._lin(self._osc(self._lin(self._osc(self._lin(x, "l0"), "o0"), "l1"), "o1"), "out").squeeze(-1)
        elif arch == "dendritic_mlp":
            out = self._lin(self._dend(self._dend(x, "d0"), "d1"), "out").squeeze(-1)
        elif arch == "sparse_mlp":
            th = float(cfg["threshold"])
            out = self._lin(self._sparse(self._sparse(x, "s0", th), "s1", th), "out").squeeze(-1)
        elif arch == "hybrid_mlp":
            th = float(cfg["threshold"])
            out = self._lin(self._sparse(self._dend(self._sparse(self._dend(x, "d0"), "s0", th), "d1"), "s1", th), "out").squeeze(-1)
        else:
            raise ValueError(arch)

        if y_vec is not None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y_vec.unsqueeze(0).expand_as(out), reduction="none").mean(dim=1)
            ok = torch.isfinite(out).all(1) & torch.isfinite(loss)
        else:
            loss = None
            ok = torch.isfinite(out).all(1)
        code = torch.where(ok, _BATCH_HEALTHY, _BATCH_LOSS)
        return out, loss, code


class BatchedBioMLPBundle:
    """Fused multi-architecture Bio-Inspired bundle: trains ALL selected Bio MLPs
    × ALL seeds concurrently inside ONE single CUDA Graph replay.
    """

    def __init__(
        self,
        specs: tuple[StandaloneSpec, ...],
        seed_ids: tuple[int, ...],
        steps: int,
        learning_rate: float,
        input_dim: int,
        device: str,
        train_x,
        train_y,
        *,
        dtype: str = "float32",
        schedule=None,
    ):
        import torch

        self.torch = torch
        self.specs = tuple(specs)
        self.seed_ids = tuple(seed_ids)
        self.seeds = len(self.seed_ids)
        self.steps = steps
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)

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

        self.modules = [_BioArchModule(torch, sp, self.seed_ids, input_dim, self.device, self.dtype) for sp in self.specs]
        self.exp_avg = [[torch.zeros_like(p) for p in m.param_list] for m in self.modules]
        self.exp_avg_sq = [[torch.zeros_like(p) for p in m.param_list] for m in self.modules]
        self.status = [torch.zeros(self.seeds, device=self.device, dtype=torch.int8) for _ in self.modules]
        self.completed = [torch.zeros(self.seeds, device=self.device, dtype=torch.int64) for _ in self.modules]

    def load_minibatch(self, step_idx: int) -> None:
        if self.schedule is None:
            return
        ids = self.schedule[step_idx]
        self.batch_x.copy_(self.train_x.index_select(0, ids))
        self.batch_y.copy_(self.train_y.index_select(0, ids))

    def step(self) -> None:
        torch = self.torch
        for mi, mod in enumerate(self.modules):
            st = self.status[mi]
            comp = self.completed[mi]
            with torch.enable_grad():
                active = st.eq(_BATCH_HEALTHY) & comp.lt(self.steps)
                _, loss, code = mod.forward_on(self.batch_x, self.batch_y)
                healthy = active & code.eq(_BATCH_HEALTHY)
                grads = torch.autograd.grad(loss, mod.param_list, grad_outputs=healthy.to(self.dtype), allow_unused=True)

            with torch.no_grad():
                grad_ok = torch.ones(self.seeds, device=self.device, dtype=torch.bool)
                for g in grads:
                    if g is not None:
                        grad_ok &= torch.isfinite(g).reshape(self.seeds, -1).all(dim=1)
                code = torch.where(healthy & ~grad_ok, _BATCH_GRADIENT, code)
                st.copy_(torch.where(active, code, st))
                updated = active & code.eq(_BATCH_HEALTHY)
                comp.add_(updated)

                norm_sq = torch.zeros(self.seeds, device=self.device, dtype=torch.float64)
                for g in grads:
                    if g is not None:
                        bcast = (self.seeds,) + (1,) * (g.ndim - 1)
                        sg = torch.where(updated.view(bcast), g, 0.0)
                        norm_sq += sg.to(torch.float64).square().reshape(self.seeds, -1).sum(dim=1)
                clip_scale = (1.0 / (norm_sq.sqrt() + 1e-12)).clamp(max=1.0).to(self.dtype)

                count = comp.clamp_min(1).to(torch.float64)
                step_size = (-self.learning_rate / (1.0 - 0.9 ** count)).to(self.dtype)
                corr = (1.0 - 0.999 ** count).sqrt().to(self.dtype)

                for p, m1, m2, g in zip(mod.param_list, self.exp_avg[mi], self.exp_avg_sq[mi], grads):
                    if g is None:
                        continue
                    bcast = (self.seeds,) + (1,) * (p.ndim - 1)
                    mask = updated.view(bcast)
                    gc = torch.where(mask, g, 0.0) * clip_scale.view(bcast)
                    new_m1 = m1.lerp(gc, 1.0 - 0.9)
                    new_m2 = m2.mul(0.999).addcmul(gc, gc, value=1.0 - 0.999)
                    m1.copy_(torch.where(mask, new_m1, m1))
                    m2.copy_(torch.where(mask, new_m2, m2))
                    denom = (m2.sqrt() / corr.view(bcast)).add_(1e-8)
                    estimate = p.addcdiv(step_size.view(bcast) * m1, denom)
                    p.copy_(torch.where(mask, estimate, p))

    def active_count(self) -> int:
        total = 0
        for st, comp in zip(self.status, self.completed):
            total += int((st.eq(_BATCH_HEALTHY) & comp.lt(self.steps)).sum().item())
        return total

    def export_cpu_state(self) -> dict[str, Any]:
        return {
            "modules": [{k: m.tensors[k].detach().cpu() for k in m.param_keys} for m in self.modules],
            "param_counts": [m.param_count for m in self.modules],
            "status": [s.detach().cpu() for s in self.status],
            "completed": [c.detach().cpu() for c in self.completed],
        }

    def load_cpu_state(self, state: dict[str, Any]) -> None:
        with self.torch.no_grad():
            for mi, m in enumerate(self.modules):
                for k, v in state["modules"][mi].items():
                    m.tensors[k].copy_(v.to(device=self.device, dtype=self.dtype))
                self.status[mi].copy_(state["status"][mi].to(device=self.device))
                self.completed[mi].copy_(state["completed"][mi].to(device=self.device))


# =============================================================================
# SWEEP CONFIGURATION, OOM-SAFE BATCH DISPATCH, AND 3-PHASE ORCHESTRATION
# =============================================================================

@dataclass(frozen=True)
class SweepConfig:
    task: str = "four-point"
    part1: tuple[str, ...] = DEFAULT_PART1
    part2: tuple[str, ...] = DEFAULT_PART2
    standalone: tuple[str, ...] = DEFAULT_STANDALONE
    seeds: int = 3
    steps: int = 1500
    learning_rate: float = 0.03
    batch_size: int = 256
    device: str = "cpu"
    output_dir: str = str(SCRIPT_DIR / "wiggle_zoo_runs")
    dataset_path: str = ""
    selection_seed: int = 0
    dtype: str = "float32"
    initialization: str = "unit"
    cuda_batch_size: int = DEFAULT_CUDA_BATCH_SIZE
    cuda_graphs: bool = True
    train_points: int = 3072
    test_points: int = 10000
    rrf_train_queries: int = 192
    rrf_test_queries: int = 96
    rrf_top_k: int = 50
    rrf_max_docs: int = 0


def limit_selection(names: tuple[str, ...], limit: int, mode: str = "first", seed: int = 0) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(names))
    if limit < 0:
        raise ValueError("Function caps must be zero or greater.")
    if mode not in ("first", "random"):
        raise ValueError("Selection mode must be 'first' or 'random'.")
    if limit == 0 or limit >= len(names):
        return names
    if mode == "first":
        return names[:limit]
    indices = sorted(random.Random(seed).sample(range(len(names)), limit))
    return tuple(names[i] for i in indices)


def validate_config(config: SweepConfig) -> None:
    if config.task not in TASK_IDS:
        raise ValueError(f"Unknown task {config.task!r}. Choose from {', '.join(TASK_IDS)}.")
    for label, sel in (("Part 1", config.part1), ("Part 2", config.part2)):
        unknown = set(sel).difference(ACTIVATIONS)
        if unknown:
            raise ValueError(f"Unknown primitive activation in {label}: {', '.join(sorted(unknown))}.")
    unknown_st = set(config.standalone).difference(STANDALONE_MODELS)
    if unknown_st:
        raise ValueError(f"Unknown standalone activation: {', '.join(sorted(unknown_st))}.")
    if len(config.part1) * len(config.part2) + len(config.standalone) < 1:
        raise ValueError("Select at least one Part 1 × Part 2 pair or at least one Standalone activation.")
    if config.seeds < 1 or config.steps < 1 or config.batch_size < 1:
        raise ValueError("Seeds, steps, and batch size must be positive integers.")
    if config.cuda_batch_size < 1:
        raise ValueError("Pairs per CUDA batch must be a positive integer.")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0.0:
        raise ValueError("Learning rate must be finite and positive.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("Precision must be float32 or float64.")
    if config.initialization not in INITIALIZATION_PROFILES:
        raise ValueError("Invalid initialization profile.")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.device):
        raise ValueError("Device must be cpu, cuda, or cuda:INDEX.")
    if not str(config.output_dir).strip():
        raise ValueError("Output folder cannot be empty.")
    if config.task == "rrf-ltr":
        if not config.dataset_path or not Path(config.dataset_path).expanduser().is_file():
            raise ValueError(f"Task 'rrf-ltr' requires an existing JSONL dataset file (got: {config.dataset_path!r}).")


def load_torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"PyTorch could not load in this Python environment: {exc}") from exc
    return torch


def torch_version() -> str:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install PyTorch in the active Python environment.") from exc


def cuda_name(device: str) -> str:
    torch = load_torch()
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable in PyTorch {torch.__version__}. Use --device cpu or CUDA PyTorch.")
    index = torch.device(device).index
    if index is not None and index >= torch.cuda.device_count():
        raise RuntimeError(f"{device} is unavailable. PyTorch sees {torch.cuda.device_count()} CUDA device(s).")
    return torch.cuda.get_device_name(index)


def _is_trial_solved(trial: dict[str, Any], dataset: TaskDataset) -> bool:
    if trial["status"] != "ok":
        return False
    if dataset.task in ("four-point", "rrf-toy"):
        return trial["accuracy"] == 1.0
    if dataset.task in ("dense-xor", "checkerboard"):
        return (trial["accuracy"] or 0.0) >= 0.95
    if dataset.task == "rrf-ltr":
        baseline_mrr = dataset.metadata["baselines"]["Uniform RRF (equal)"]["mrr"]
        return (trial.get("mrr") or 0.0) > baseline_mrr
    return False


def summarize_entry(
    config: SweepConfig,
    dataset: TaskDataset,
    *,
    entry_id: int,
    entry_type: str,
    name: str,
    part1: str,
    part2: str,
    category: str,
    formula: str,
    parameter_count: int,
    trials: list[dict[str, Any]],
    seconds: float,
    execution: str,
) -> dict[str, Any]:
    statuses = Counter(t["status"] for t in trials)
    valid = [t for t in trials if t["status"] == "ok"]
    finished = len(trials) - statuses["cancelled"]
    if finished < config.seeds:
        status = "cancelled"
    elif len(valid) == config.seeds:
        status = "complete"
    elif valid:
        status = "mixed"
    else:
        status = "invalid"

    accs = [t["accuracy"] for t in valid if t["accuracy"] is not None]
    losses = [t["loss"] for t in valid if t["loss"] is not None]
    mrrs = [t["mrr"] for t in valid if t.get("mrr") is not None]
    r1s = [t["recall_at_1"] for t in valid if t.get("recall_at_1") is not None]
    r5s = [t["recall_at_5"] for t in valid if t.get("recall_at_5") is not None]
    r10s = [t["recall_at_10"] for t in valid if t.get("recall_at_10") is not None]
    ndcgs = [t["ndcg_at_10"] for t in valid if t.get("ndcg_at_10") is not None]

    return {
        "entry_id": entry_id,
        "entry_type": entry_type,
        "name": name,
        "part1": part1,
        "part2": part2,
        "category": category,
        "formula": formula,
        "task": config.task,
        "status": status,
        "parameter_count": parameter_count,
        "seeds_requested": config.seeds,
        "seeds_finished": finished,
        "valid": len(valid),
        "solved": sum(_is_trial_solved(t, dataset) for t in valid),
        "domain_failures": statuses["domain"],
        "nonfinite_failures": statuses["nonfinite"],
        "best_accuracy": clean_float(max(accs)) if accs else None,
        "mean_accuracy": clean_float(float(np.mean(accs))) if accs else None,
        "best_loss": clean_float(min(losses)) if losses else None,
        "mean_loss": clean_float(float(np.mean(losses))) if losses else None,
        "best_mrr": clean_float(max(mrrs)) if mrrs else None,
        "mean_mrr": clean_float(float(np.mean(mrrs))) if mrrs else None,
        "best_recall_at_1": clean_float(max(r1s)) if r1s else None,
        "best_recall_at_5": clean_float(max(r5s)) if r5s else None,
        "best_recall_at_10": clean_float(max(r10s)) if r10s else None,
        "mean_recall_at_10": clean_float(float(np.mean(r10s))) if r10s else None,
        "best_ndcg_at_10": clean_float(max(ndcgs)) if ndcgs else None,
        "mean_ndcg_at_10": clean_float(float(np.mean(ndcgs))) if ndcgs else None,
        "seconds": round(seconds, 6),
        "execution": execution,
        "trials": trials,
    }


def _train_pairs_with_oom_split(
    torch,
    config: SweepConfig,
    pair_chunk: list[tuple[int, str, str]],
    seed_ids: tuple[int, ...],
    train_x_dev,
    train_y_dev,
    schedule_dev,
    cancel: threading.Event,
    graph_enabled: bool,
    announce: Callable[[str], None],
) -> list[tuple[list[tuple[int, str, str]], tuple[int, ...], dict[str, Any], str, bool]]:
    pair_specs = tuple((ACTIVATIONS[p1], ACTIVATIONS[p2]) for _, p1, p2 in pair_chunk)
    try:
        batch, mode, cancelled = _run_step_loop_with_graph(
            torch,
            lambda: BatchedPairFit(
                pair_specs, seed_ids, config.steps, config.learning_rate, config.device,
                train_x_dev, train_y_dev, dtype=config.dtype, initialization=config.initialization, schedule=schedule_dev,
            ),
            config.steps, config.device, graph_enabled, cancel, announce,
        )
        return [(pair_chunk, seed_ids, batch.export_cpu_state(), mode, cancelled)]
    except RuntimeError as exc:
        if config.device == "cpu" or not _is_cuda_oom(exc):
            raise
        torch.cuda.empty_cache()
        if len(pair_chunk) > 1:
            mid = len(pair_chunk) // 2
            announce(f"CUDA OOM on {len(pair_chunk)} pairs × {len(seed_ids)} seeds — splitting into {mid} + {len(pair_chunk) - mid}")
            return (
                _train_pairs_with_oom_split(torch, config, pair_chunk[:mid], seed_ids, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
                + _train_pairs_with_oom_split(torch, config, pair_chunk[mid:], seed_ids, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
            )
        if len(seed_ids) > 1:
            mid = len(seed_ids) // 2
            announce(f"CUDA OOM on 1 pair × {len(seed_ids)} seeds — splitting seeds into {mid} + {len(seed_ids) - mid}")
            return (
                _train_pairs_with_oom_split(torch, config, pair_chunk, seed_ids[:mid], train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
                + _train_pairs_with_oom_split(torch, config, pair_chunk, seed_ids[mid:], train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
            )
        raise


def _train_standalone_family_with_oom_split(
    torch,
    config: SweepConfig,
    family: str,
    group_items: list[tuple[int, str]],
    seed_ids: tuple[int, ...],
    dataset: TaskDataset,
    train_x_dev,
    train_y_dev,
    schedule_dev,
    cancel: threading.Event,
    graph_enabled: bool,
    announce: Callable[[str], None],
) -> list[tuple[str, list[tuple[int, str]], tuple[int, ...], dict[str, Any], str, bool]]:
    """Train ALL models in a standalone family × ALL seeds simultaneously; split ONLY on CUDA OOM."""
    specs = tuple(STANDALONE_MODELS[name] for _, name in group_items)
    try:
        if family == "bio_mlp":
            batch, mode, cancelled = _run_step_loop_with_graph(
                torch,
                lambda: BatchedBioMLPBundle(
                    specs, seed_ids, config.steps, config.learning_rate, dataset.input_dim,
                    config.device, train_x_dev, train_y_dev, dtype=config.dtype, schedule=schedule_dev,
                ),
                config.steps, config.device, graph_enabled, cancel, announce,
            )
        else:
            batch, mode, cancelled = _run_step_loop_with_graph(
                torch,
                lambda: BatchedStandaloneFamilyFit(
                    family, specs, seed_ids, config.steps, config.learning_rate, dataset.input_dim,
                    dataset.task, config.device, train_x_dev, train_y_dev, dtype=config.dtype, schedule=schedule_dev,
                ),
                config.steps, config.device, graph_enabled, cancel, announce,
            )
        return [(family, group_items, seed_ids, batch.export_cpu_state(), mode, cancelled)]
    except RuntimeError as exc:
        if config.device == "cpu" or not _is_cuda_oom(exc):
            raise
        torch.cuda.empty_cache()
        if len(group_items) > 1:
            mid = len(group_items) // 2
            announce(f"CUDA OOM on standalone family '{family}' ({len(group_items)} models × {len(seed_ids)} seeds) — splitting models into {mid} + {len(group_items) - mid}")
            return (
                _train_standalone_family_with_oom_split(torch, config, family, group_items[:mid], seed_ids, dataset, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
                + _train_standalone_family_with_oom_split(torch, config, family, group_items[mid:], seed_ids, dataset, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
            )
        if len(seed_ids) > 1:
            mid = len(seed_ids) // 2
            announce(f"CUDA OOM on '{group_items[0][1]}' × {len(seed_ids)} seeds — splitting seeds into {mid} + {len(seed_ids) - mid}")
            return (
                _train_standalone_family_with_oom_split(torch, config, family, group_items, seed_ids[:mid], dataset, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
                + _train_standalone_family_with_oom_split(torch, config, family, group_items, seed_ids[mid:], dataset, train_x_dev, train_y_dev, schedule_dev, cancel, False, announce)
            )
        raise


# --- CPU Multiprocessing Workers ---

def _init_cpu_worker(stop_signal) -> None:
    global _CPU_STOP
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _CPU_STOP = stop_signal
    torch = load_torch()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _cpu_train_pair_worker(payload: tuple[Any, ...]):
    config, pair_chunk, seed_ids, train_x_np, train_y_np, schedule_np = payload
    torch = load_torch()
    t0 = time.perf_counter()
    dt = getattr(torch, config.dtype)
    tx = torch.tensor(train_x_np, device="cpu", dtype=dt)
    ty = torch.tensor(train_y_np, device="cpu", dtype=dt)
    sched = torch.tensor(schedule_np, device="cpu", dtype=torch.int64) if schedule_np is not None else None
    pair_specs = tuple((ACTIVATIONS[p1], ACTIVATIONS[p2]) for _, p1, p2 in pair_chunk)
    batch, _, cancelled = _run_step_loop_with_graph(
        torch,
        lambda: BatchedPairFit(
            pair_specs, seed_ids, config.steps, config.learning_rate, "cpu",
            tx, ty, dtype=config.dtype, initialization=config.initialization, schedule=sched,
        ),
        config.steps, "cpu", False, _CPU_STOP, lambda _: None,
    )
    return pair_chunk, batch.export_cpu_state(), time.perf_counter() - t0, cancelled


def _cpu_train_standalone_family_worker(payload: tuple[Any, ...]):
    config, family, group_items, seed_ids, input_dim, task, train_x_np, train_y_np, schedule_np = payload
    torch = load_torch()
    t0 = time.perf_counter()
    dt = getattr(torch, config.dtype)
    tx = torch.tensor(train_x_np, device="cpu", dtype=dt)
    ty = torch.tensor(train_y_np, device="cpu", dtype=dt)
    sched = torch.tensor(schedule_np, device="cpu", dtype=torch.int64) if schedule_np is not None else None
    specs = tuple(STANDALONE_MODELS[name] for _, name in group_items)
    if family == "bio_mlp":
        batch, _, cancelled = _run_step_loop_with_graph(
            torch,
            lambda: BatchedBioMLPBundle(specs, seed_ids, config.steps, config.learning_rate, input_dim, "cpu", tx, ty, dtype=config.dtype, schedule=sched),
            config.steps, "cpu", False, _CPU_STOP, lambda _: None,
        )
    else:
        batch, _, cancelled = _run_step_loop_with_graph(
            torch,
            lambda: BatchedStandaloneFamilyFit(family, specs, seed_ids, config.steps, config.learning_rate, input_dim, task, "cpu", tx, ty, dtype=config.dtype, schedule=sched),
            config.steps, "cpu", False, _CPU_STOP, lambda _: None,
        )
    return family, group_items, batch.export_cpu_state(), time.perf_counter() - t0, cancelled


def run_sweep(
    config: SweepConfig,
    emit: Callable[[dict[str, Any]], None],
    cancel: threading.Event,
) -> dict[str, Any]:
    """Execute a complete unified sweep in strict 3-phase order:

    Phase 1: Build dataset / corpus sparse index once up front.
    Phase 2: Train ALL selected pairs (N pairs × ALL seeds) and ALL standalone
             family groups (all models in family × ALL seeds) with CUDA Graphs.
    Phase 3: Score & rank ALL trained models on held-out data in minibatches
             (including all completed models if cancelled mid-Phase 2).
    """
    validate_config(config)
    version = torch_version()
    torch = load_torch()
    is_cpu = config.device == "cpu"
    device_name = "CPU" if is_cpu else cuda_name(config.device)
    if not is_cpu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    pair_items = [
        (idx, p1, p2)
        for idx, (p1, p2) in enumerate(itertools.product(config.part1, config.part2), start=1)
    ]
    standalone_items = [
        (len(pair_items) + idx, name)
        for idx, name in enumerate(config.standalone, start=1)
    ]
    # Group standalone models by family so every family trains simultaneously on GPU.
    standalone_groups: list[tuple[str, list[tuple[int, str]]]] = []
    by_family: dict[str, list[tuple[int, str]]] = {}
    for item in standalone_items:
        fam = STANDALONE_MODELS[item[1]].family
        by_family.setdefault(fam, []).append(item)
    for fam in STANDALONE_FAMILY_ORDER:
        if fam in by_family:
            standalone_groups.append((fam, by_family[fam]))

    total_entries = len(pair_items) + len(standalone_items)
    all_seed_ids = tuple(range(config.seeds))

    run_stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = Path(config.output_dir).expanduser().resolve() / f"wiggle_zoo_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    t_sweep_start = time.perf_counter()
    counts: dict[str, Any] = {
        "run_dir": str(run_dir),
        "started_at": timestamp(),
        "task": config.task,
        "total": total_entries,
        "total_pairs": len(pair_items),
        "total_standalone": len(standalone_items),
        "done": 0,
        "completed_entries": 0,
        "solved_entries": 0,
        "cancelled": False,
    }

    emit({
        "kind": "started",
        **counts,
        "device_name": device_name,
        "cuda_batch_size": None if is_cpu else config.cuda_batch_size,
    })

    with (
        (run_dir / "run.log").open("w", encoding="utf-8", buffering=1) as log_file,
        (run_dir / "trials.jsonl").open("w", encoding="utf-8", buffering=1) as trials_file,
        (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as csv_file,
    ):
        def write_log(message: str) -> None:
            log_file.write(f"{timestamp()} {message}\n")

        def announce(message: str) -> None:
            write_log(message)
            emit({"kind": "activity", "message": message})

        writer = csv.DictWriter(csv_file, CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        csv_file.flush()

        hw = hw_stats()
        announce(
            f"START task={config.task} | {len(pair_items):,} pairs + {len(standalone_items):,} standalone "
            f"({len(standalone_groups)} family batches) = {total_entries:,} entries | "
            f"{config.seeds:,} seeds | {config.steps:,} steps | {device_name}"
            + (f" | {hw}" if hw else "")
        )

        try:
            # =================================================================
            # PHASE 1: BUILD DATASET / CORPUS INDEX ONCE
            # =================================================================
            t_p1 = time.perf_counter()
            announce(f"Phase 1/3 | Preparing dataset for {TASK_LABELS[config.task]}...")
            dataset = prepare_dataset(
                config.task,
                dataset_path=config.dataset_path,
                train_points=config.train_points,
                test_points=config.test_points,
                rrf_train_queries=config.rrf_train_queries,
                rrf_test_queries=config.rrf_test_queries,
                rrf_top_k=config.rrf_top_k,
                rrf_max_docs=config.rrf_max_docs,
                announce=announce,
            )
            schedule_np = build_minibatch_schedule(dataset, config.steps, config.batch_size)
            phase1_sec = time.perf_counter() - t_p1

            solved_rule = (
                "accuracy == 1.0"
                if config.task in ("four-point", "rrf-toy")
                else "accuracy >= 0.95"
                if config.task in ("dense-xor", "checkerboard")
                else "mrr > Uniform RRF baseline MRR"
            )
            settings = {
                **asdict(config),
                "device_name": device_name,
                "python": platform.python_version(),
                "pytorch": version,
                "solved_criterion": solved_rule,
                "dataset": dataset.metadata,
                "pair_formula": "a = Part1(omega * z + phi) * Part2(z) + b, logit = 2 * a",
                "part1_catalogue": {n: {"category": ACTIVATIONS[n].category, "formula": ACTIVATIONS[n].formula, "domain": ACTIVATIONS[n].domain} for n in config.part1},
                "part2_catalogue": {n: {"category": ACTIVATIONS[n].category, "formula": ACTIVATIONS[n].formula, "domain": ACTIVATIONS[n].domain} for n in config.part2},
                "standalone_catalogue": {n: {"category": STANDALONE_MODELS[n].category, "family": STANDALONE_MODELS[n].family, "formula": STANDALONE_MODELS[n].formula} for n in config.standalone},
            }
            atomic_write_json(run_dir / "settings.json", settings)

            if cancel.is_set():
                raise KeyboardInterrupt

            # =================================================================
            # PHASE 2: TRAIN ALL SELECTED PAIRS AND STANDALONE FAMILY BATCHES
            # =================================================================
            t_p2 = time.perf_counter()
            announce(f"Phase 2/3 | Training all {total_entries:,} entries ({total_entries * config.seeds:,} total fits)...")
            dt = getattr(torch, config.dtype)
            dev = torch.device(config.device)

            trained_pair_batches: list[tuple[list[tuple[int, str, str]], tuple[int, ...], dict[str, Any], str, float, bool]] = []
            trained_standalone_batches: list[tuple[str, list[tuple[int, str]], tuple[int, ...], dict[str, Any], str, float, bool]] = []

            if is_cpu:
                ctx = mp.get_context("spawn")
                stop_sig = ctx.Event()
                with ProcessPoolExecutor(
                    max_workers=CPU_WORKERS,
                    mp_context=ctx,
                    initializer=_init_cpu_worker,
                    initargs=(stop_sig,),
                ) as pool:
                    pending: dict[Any, str] = {}
                    pair_iter = iter([[p] for p in pair_items])
                    st_iter = iter(standalone_groups)
                    trained_done = 0

                    while True:
                        if cancel.is_set():
                            stop_sig.set()
                        else:
                            while len(pending) < CPU_WORKERS * 2:
                                nxt_pair = next(pair_iter, None)
                                if nxt_pair is not None:
                                    fut = pool.submit(
                                        _cpu_train_pair_worker,
                                        (config, nxt_pair, all_seed_ids, dataset.train_x, dataset.train_y, schedule_np),
                                    )
                                    pending[fut] = "pair"
                                    continue
                                nxt_group = next(st_iter, None)
                                if nxt_group is not None:
                                    fam, g_items = nxt_group
                                    fut = pool.submit(
                                        _cpu_train_standalone_family_worker,
                                        (config, fam, g_items, all_seed_ids, dataset.input_dim, dataset.task, dataset.train_x, dataset.train_y, schedule_np),
                                    )
                                    pending[fut] = "standalone"
                                    continue
                                break
                        if not pending:
                            break
                        done_futs, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            kind = pending.pop(fut)
                            if kind == "pair":
                                pchunk, state, sec, was_canc = fut.result()
                                trained_pair_batches.append((pchunk, all_seed_ids, state, "cpu_batched", sec, was_canc))
                                trained_done += len(pchunk)
                            else:
                                fam, g_items, state, sec, was_canc = fut.result()
                                trained_standalone_batches.append((fam, g_items, all_seed_ids, state, "cpu_batched", sec, was_canc))
                                trained_done += len(g_items)
                            emit({"kind": "train_progress", "done": trained_done, "total": total_entries})
            else:
                with torch.cuda.device(dev):
                    train_x_dev = torch.tensor(dataset.train_x, device=dev, dtype=dt)
                    train_y_dev = torch.tensor(dataset.train_y, device=dev, dtype=dt)
                    schedule_dev = torch.tensor(schedule_np, device=dev, dtype=torch.int64) if schedule_np is not None else None
                    graph_ok = config.cuda_graphs
                    trained_done = 0

                    # 2A. Train all Part 1 × Part 2 pairs in full (cuda_batch_size pairs × ALL seeds) batches.
                    for start_i in range(0, len(pair_items), config.cuda_batch_size):
                        if cancel.is_set():
                            break
                        pchunk = pair_items[start_i : start_i + config.cuda_batch_size]
                        batch_fits = len(pchunk) * config.seeds
                        t_b = time.perf_counter()
                        announce(
                            f"Train pairs {pchunk[0][0]}–{pchunk[-1][0]} / {len(pair_items)} | "
                            f"{len(pchunk)} pairs × {config.seeds:,} seeds = {batch_fits:,} fits"
                        )
                        sub_results = _train_pairs_with_oom_split(
                            torch, config, pchunk, all_seed_ids, train_x_dev, train_y_dev, schedule_dev, cancel, graph_ok, announce
                        )
                        elapsed_b = time.perf_counter() - t_b
                        for sub_chunk, sub_seeds, state, mode, was_canc in sub_results:
                            if mode == "cuda_eager" and config.steps > 2:
                                graph_ok = False
                            trained_pair_batches.append((sub_chunk, sub_seeds, state, mode, elapsed_b, was_canc))
                        trained_done += len(pchunk)
                        emit({"kind": "train_progress", "done": trained_done, "total": total_entries})

                    # 2B. Train all Standalone activations batched by family (ALL models in family × ALL seeds, CUDA Graphed).
                    for g_idx, (fam, g_items) in enumerate(standalone_groups, start=1):
                        if cancel.is_set():
                            break
                        batch_fits = len(g_items) * config.seeds
                        t_b = time.perf_counter()
                        announce(
                            f"Train standalone batch {g_idx}/{len(standalone_groups)} [{fam}] | "
                            f"{len(g_items)} models × {config.seeds:,} seeds = {batch_fits:,} fits"
                        )
                        sub_results = _train_standalone_family_with_oom_split(
                            torch, config, fam, g_items, all_seed_ids, dataset, train_x_dev, train_y_dev, schedule_dev, cancel, config.cuda_graphs, announce
                        )
                        elapsed_b = time.perf_counter() - t_b
                        for sub_fam, sub_items, sub_seeds, state, mode, was_canc in sub_results:
                            trained_standalone_batches.append((sub_fam, sub_items, sub_seeds, state, mode, elapsed_b, was_canc))
                        trained_done += len(g_items)
                        emit({"kind": "train_progress", "done": trained_done, "total": total_entries})

                    del train_x_dev, train_y_dev, schedule_dev
                    torch.cuda.empty_cache()

            phase2_sec = time.perf_counter() - t_p2
            hw = hw_stats()
            if cancel.is_set():
                announce(
                    f"Phase 2/3 interrupted at {phase2_sec:.2f}s — scoring & saving all completed batches "
                    f"({len(trained_pair_batches)} pair batches, {len(trained_standalone_batches)} standalone batches)..."
                )
            else:
                announce(f"Phase 2/3 complete | Trained in {phase2_sec:.2f}s" + (f" | {hw}" if hw else ""))

            # =================================================================
            # PHASE 3: SCORE & RANK ALL TRAINED MODELS IN MINIBATCHES
            # =================================================================
            t_p3 = time.perf_counter()
            eval_batch_size = max(1, config.batch_size)
            announce(f"Phase 3/3 | Scoring & ranking trained models on held-out data (eval minibatch = {eval_batch_size})...")

            test_x_dev = torch.tensor(dataset.test_x, device=dev, dtype=dt)
            test_y_dev = torch.tensor(dataset.test_y, device=dev, dtype=dt)
            leaderboard_rows: list[dict[str, Any]] = []

            def record_entry(entry: dict[str, Any]) -> None:
                writer.writerow(entry)
                csv_file.flush()
                trials_file.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                counts["done"] += 1
                counts["completed_entries"] += int(entry["status"] != "cancelled")
                counts["solved_entries"] += int(entry["solved"] > 0)
                leaderboard_rows.append({
                    "entry_id": entry["entry_id"],
                    "entry_type": entry["entry_type"],
                    "name": entry["name"],
                    "best_mrr": entry["best_mrr"],
                    "best_recall_at_10": entry["best_recall_at_10"],
                    "best_accuracy": entry["best_accuracy"],
                    "best_loss": entry["best_loss"],
                    "solved": entry["solved"],
                    "seeds": entry["seeds_requested"],
                })
                metric_str = (
                    f"MRR {entry['best_mrr']:.4f} · R@10 {entry['best_recall_at_10']:.2%}"
                    if dataset.is_ltr and entry["best_mrr"] is not None
                    else f"acc {entry['best_accuracy']:.2%} · loss {entry['best_loss']:.5g}"
                    if entry["best_accuracy"] is not None and entry["best_loss"] is not None
                    else "no valid seeds"
                )
                write_log(
                    f"{entry['status'].upper()} {entry['entry_id']}/{total_entries} "
                    f"[{entry['entry_type']}] {entry['name']} | "
                    f"solved {entry['solved']}/{config.seeds} | {metric_str} | {entry['seconds']:.2f}s"
                )
                emit({
                    "kind": "entry",
                    "done": counts["done"],
                    "total": total_entries,
                    "entry_type": entry["entry_type"],
                    "name": entry["name"],
                    "status": entry["status"],
                    "solved": entry["solved"],
                    "seeds": config.seeds,
                    "best_accuracy": entry["best_accuracy"],
                    "best_loss": entry["best_loss"],
                    "best_mrr": entry["best_mrr"],
                    "best_recall_at_10": entry["best_recall_at_10"],
                })

            # 3A. Score all trained Part 1 × Part 2 pair batches.
            pair_trial_buckets: dict[int, list[dict[str, Any]]] = {}
            for pchunk, sub_seeds, state, mode, train_sec, was_canc in trained_pair_batches:
                pair_specs = tuple((ACTIVATIONS[p1], ACTIVATIONS[p2]) for _, p1, p2 in pchunk)
                eval_fit = BatchedPairFit(
                    pair_specs, sub_seeds, config.steps, config.learning_rate, config.device,
                    test_x_dev[:1], test_y_dev[:1], dtype=config.dtype, initialization=config.initialization, schedule=None,
                )
                with torch.no_grad():
                    eval_fit.params.copy_(state["params"].to(device=dev, dtype=dt))
                    eval_fit.status.copy_(state["status"].to(device=dev))
                    eval_fit.completed.copy_(state["completed"].to(device=dev))

                metrics = _evaluate_logits_minibatched(
                    torch, eval_fit.forward_on, len(pchunk) * len(sub_seeds), eval_fit.status,
                    dataset, test_x_dev, test_y_dev, eval_batch_size, dev, is_probability_output=False,
                )
                comp_np = state["completed"].numpy()
                tr_status_np = state["status"].numpy()

                for local_p, (eid, name1, name2) in enumerate(pchunk):
                    bucket = pair_trial_buckets.setdefault(eid, [])
                    base_idx = local_p * len(sub_seeds)
                    for local_s, sid in enumerate(sub_seeds):
                        row_i = base_idx + local_s
                        t_stat, stage, err = _decode_failure_code(int(metrics["code"][row_i]), name1, name2)
                        if int(tr_status_np[row_i]) == _BATCH_HEALTHY and was_canc:
                            t_stat, stage, err = "cancelled", "training", None
                        trial: dict[str, Any] = {
                            "seed": sid,
                            "steps": int(comp_np[row_i]),
                            "status": t_stat,
                            "stage": stage,
                            "error": err,
                            "accuracy": clean_float(metrics["accuracy"][row_i]) if t_stat == "ok" else None,
                            "loss": clean_float(metrics["loss"][row_i]) if t_stat == "ok" else None,
                        }
                        if dataset.is_ltr and t_stat == "ok":
                            trial["mrr"] = clean_float(metrics["mrr"][row_i])
                            trial["recall_at_1"] = clean_float(metrics["recall_at_1"][row_i])
                            trial["recall_at_5"] = clean_float(metrics["recall_at_5"][row_i])
                            trial["recall_at_10"] = clean_float(metrics["recall_at_10"][row_i])
                            trial["ndcg_at_10"] = clean_float(metrics["ndcg_at_10"][row_i])
                        bucket.append(trial)

                    if len(bucket) == config.seeds:
                        bucket.sort(key=lambda r: r["seed"])
                        sp1, sp2 = ACTIVATIONS[name1], ACTIVATIONS[name2]
                        record_entry(summarize_entry(
                            config, dataset, entry_id=eid, entry_type="pair",
                            name=f"{name1} × {name2}", part1=name1, part2=name2,
                            category=f"{sp1.category} × {sp2.category}",
                            formula=f"{sp1.formula}  ×  {sp2.formula}",
                            parameter_count=dataset.input_dim + 4,
                            trials=bucket, seconds=train_sec, execution=mode,
                        ))
                        del pair_trial_buckets[eid]

            # 3B. Score all trained Standalone family batches.
            st_trial_buckets: dict[int, list[dict[str, Any]]] = {}
            st_pcount_map: dict[int, int] = {}
            for fam, g_items, sub_seeds, state, mode, train_sec, was_canc in trained_standalone_batches:
                specs = tuple(STANDALONE_MODELS[name] for _, name in g_items)
                if fam == "bio_mlp":
                    bundle = BatchedBioMLPBundle(
                        specs, sub_seeds, config.steps, config.learning_rate, dataset.input_dim,
                        config.device, test_x_dev[:1], test_y_dev[:1], dtype=config.dtype, schedule=None,
                    )
                    bundle.load_cpu_state(state)
                    for mi, (eid, sname) in enumerate(g_items):
                        mod = bundle.modules[mi]
                        st_pcount_map[eid] = mod.param_count
                        metrics = _evaluate_logits_minibatched(
                            torch, mod.forward_on, len(sub_seeds), bundle.status[mi],
                            dataset, test_x_dev, test_y_dev, eval_batch_size, dev, is_probability_output=False,
                        )
                        comp_np = state["completed"][mi].numpy()
                        tr_status_np = state["status"][mi].numpy()
                        bucket = st_trial_buckets.setdefault(eid, [])
                        for local_s, sid in enumerate(sub_seeds):
                            t_stat, stage, err = _decode_failure_code(int(metrics["code"][local_s]), sname, sname)
                            if int(tr_status_np[local_s]) == _BATCH_HEALTHY and was_canc:
                                t_stat, stage, err = "cancelled", "training", None
                            trial = {
                                "seed": sid, "steps": int(comp_np[local_s]), "status": t_stat, "stage": stage, "error": err,
                                "accuracy": clean_float(metrics["accuracy"][local_s]) if t_stat == "ok" else None,
                                "loss": clean_float(metrics["loss"][local_s]) if t_stat == "ok" else None,
                            }
                            if dataset.is_ltr and t_stat == "ok":
                                trial["mrr"] = clean_float(metrics["mrr"][local_s])
                                trial["recall_at_1"] = clean_float(metrics["recall_at_1"][local_s])
                                trial["recall_at_5"] = clean_float(metrics["recall_at_5"][local_s])
                                trial["recall_at_10"] = clean_float(metrics["recall_at_10"][local_s])
                                trial["ndcg_at_10"] = clean_float(metrics["ndcg_at_10"][local_s])
                            bucket.append(trial)
                        if len(bucket) == config.seeds:
                            bucket.sort(key=lambda r: r["seed"])
                            sp = STANDALONE_MODELS[sname]
                            record_entry(summarize_entry(
                                config, dataset, entry_id=eid, entry_type="standalone",
                                name=sname, part1="", part2="", category=sp.category, formula=sp.formula,
                                parameter_count=st_pcount_map[eid], trials=bucket, seconds=train_sec, execution=mode,
                            ))
                            del st_trial_buckets[eid]
                else:
                    eval_fam = BatchedStandaloneFamilyFit(
                        fam, specs, sub_seeds, config.steps, config.learning_rate, dataset.input_dim,
                        dataset.task, config.device, test_x_dev[:1], test_y_dev[:1], dtype=config.dtype, schedule=None,
                    )
                    eval_fam.load_cpu_state(state)
                    metrics = _evaluate_logits_minibatched(
                        torch, eval_fam.forward_on, len(g_items) * len(sub_seeds), eval_fam.status,
                        dataset, test_x_dev, test_y_dev, eval_batch_size, dev, is_probability_output=eval_fam.is_rrf_prob,
                    )
                    comp_np = state["completed"].numpy()
                    tr_status_np = state["status"].numpy()
                    for mi, (eid, sname) in enumerate(g_items):
                        bucket = st_trial_buckets.setdefault(eid, [])
                        base_idx = mi * len(sub_seeds)
                        for local_s, sid in enumerate(sub_seeds):
                            row_i = base_idx + local_s
                            t_stat, stage, err = _decode_failure_code(int(metrics["code"][row_i]), sname, sname)
                            if int(tr_status_np[row_i]) == _BATCH_HEALTHY and was_canc:
                                t_stat, stage, err = "cancelled", "training", None
                            trial = {
                                "seed": sid, "steps": int(comp_np[row_i]), "status": t_stat, "stage": stage, "error": err,
                                "accuracy": clean_float(metrics["accuracy"][row_i]) if t_stat == "ok" else None,
                                "loss": clean_float(metrics["loss"][row_i]) if t_stat == "ok" else None,
                            }
                            if dataset.is_ltr and t_stat == "ok":
                                trial["mrr"] = clean_float(metrics["mrr"][row_i])
                                trial["recall_at_1"] = clean_float(metrics["recall_at_1"][row_i])
                                trial["recall_at_5"] = clean_float(metrics["recall_at_5"][row_i])
                                trial["recall_at_10"] = clean_float(metrics["recall_at_10"][row_i])
                                trial["ndcg_at_10"] = clean_float(metrics["ndcg_at_10"][row_i])
                            bucket.append(trial)
                        if len(bucket) == config.seeds:
                            bucket.sort(key=lambda r: r["seed"])
                            sp = STANDALONE_MODELS[sname]
                            record_entry(summarize_entry(
                                config, dataset, entry_id=eid, entry_type="standalone",
                                name=sname, part1="", part2="", category=sp.category, formula=sp.formula,
                                parameter_count=standalone_effective_param_count(sp, dataset.input_dim, dataset.task),
                                trials=bucket, seconds=train_sec, execution=mode,
                            ))
                            del st_trial_buckets[eid]

            phase3_sec = time.perf_counter() - t_p3
            counts["phase_seconds"] = {
                "index_and_data": round(phase1_sec, 4),
                "train_all": round(phase2_sec, 4),
                "score_and_rank": round(phase3_sec, 4),
                "total": round(time.perf_counter() - t_sweep_start, 4),
            }
            if dataset.is_ltr:
                leaderboard_rows.sort(key=lambda r: (r["best_mrr"] if r["best_mrr"] is not None else -1.0), reverse=True)
            else:
                leaderboard_rows.sort(
                    key=lambda r: (
                        r["best_accuracy"] if r["best_accuracy"] is not None else -1.0,
                        -(r["best_loss"] if r["best_loss"] is not None else float("inf")),
                    ),
                    reverse=True,
                )
            counts["top_10"] = leaderboard_rows[:10]
            if dataset.is_ltr:
                counts["rrf_baselines"] = dataset.metadata["baselines"]

            announce(
                f"Phase 3/3 complete | Scored in {phase3_sec:.2f}s | "
                f"Total wall time {counts['phase_seconds']['total']:.2f}s"
            )
            if counts["top_10"]:
                top = counts["top_10"][0]
                if dataset.is_ltr and top["best_mrr"] is not None:
                    announce(f"Top entry | {top['name']} ({top['entry_type']}) | MRR {top['best_mrr']:.4f} | R@10 {top['best_recall_at_10']:.2%}")
                elif top["best_accuracy"] is not None:
                    announce(f"Top entry | {top['name']} ({top['entry_type']}) | Acc {top['best_accuracy']:.2%} | Loss {top['best_loss']:.5g}")

        except KeyboardInterrupt:
            cancel.set()
        except Exception as exc:
            counts["error"] = f"{type(exc).__name__}: {exc}"
            write_log(f"ERROR {counts['error']}")
            raise
        finally:
            counts["finished_at"] = timestamp()
            counts["cancelled"] = cancel.is_set() and counts["completed_entries"] < total_entries
            final_tag = "ERROR" if "error" in counts else "CANCELLED" if counts["cancelled"] else "FINISH"
            write_log(
                f"{final_tag} {counts['completed_entries']}/{total_entries} entries finished | "
                f"{counts['solved_entries']} solved"
            )
            atomic_write_json(run_dir / "summary.json", counts)

    emit({"kind": "done", **counts})
    return counts


# =============================================================================
# DESKTOP INTERFACE (LAZY TKINTER IMPORT, DPI-AWARE, QUEUE-DRAINED)
# =============================================================================

def _enable_windows_dpi_awareness() -> None:
    if not sys.platform.startswith("win"):
        return
    try:
        from ctypes import windll
        windll.user32.SetProcessDpiAwarenessContext(-4)
    except Exception:
        try:
            from ctypes import windll
            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def launch_gui() -> int:
    """Launch the desktop GUI. Tkinter is imported strictly here for Linux headless safety."""
    import queue

    _enable_windows_dpi_awareness()

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        print(f"Tkinter is unavailable: {exc}", file=sys.stderr)
        return 1

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Could not start Tkinter: {exc}", file=sys.stderr)
        return 1

    root.title("Wiggle Activation Zoo — Unified Activation & LTR Runner")
    root.geometry("1260x860")
    root.minsize(960, 720)

    style = ttk.Style(root)
    if style.theme_use() == "default" and "clam" in style.theme_names():
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
    style.configure("Zoo.Title.TLabel", font=("Arial", 16, "bold"))
    style.configure("Zoo.Emphasis.TLabel", font=("Arial", 10, "bold"))
    style.configure("Zoo.Run.TButton", padding=(14, 5))

    events: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
    cancel_event = threading.Event()
    running = False
    closing = False
    run_dir: str | None = None

    all_prim_names = activation_names()
    prim_categories = ("All categories", *activation_categories())
    all_st_names = standalone_names()
    st_categories = ("All categories", *standalone_categories())

    selection_mode = tk.StringVar(value="first")
    selection_seed = tk.StringVar(value="0")
    summary_var = tk.StringVar()
    status_var = tk.StringVar(value="Ready")

    def read_int(var: tk.StringVar, label: str, minimum: int = 1) -> int:
        try:
            val = int(var.get().strip())
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer.") from exc
        if val < minimum:
            raise ValueError(f"{label} must be at least {minimum}.")
        return val

    class CataloguePicker:
        def __init__(self, parent, title: str, catalogue: tuple[str, ...], defaults: tuple[str, ...], categories: tuple[str, ...], lookup: dict[str, Any]):
            self.frame = ttk.LabelFrame(parent, text=title, padding=8)
            self.frame.columnconfigure(0, weight=1)
            self.frame.rowconfigure(1, weight=1)
            self.lookup = lookup
            self.defaults = tuple(n for n in defaults if n in lookup)
            self.catalogue = tuple(dict.fromkeys((*self.defaults, *catalogue)))
            self.selected = set(self.defaults)
            self.visible: list[str] = []
            self.categories = categories
            self.category = tk.StringVar(value=categories[0])
            self.search = tk.StringVar()
            self.cap = tk.StringVar(value="0")
            self.count_var = tk.StringVar()
            self.detail_var = tk.StringVar(value="Click an activation to view its formula.")

            top = ttk.Frame(self.frame)
            top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
            top.columnconfigure(2, weight=1)
            ttk.Combobox(top, textvariable=self.category, values=categories, state="readonly", width=18).grid(row=0, column=0, sticky="w")
            ttk.Label(top, text="Search").grid(row=0, column=1, padx=(6, 4))
            ttk.Entry(top, textvariable=self.search, width=8).grid(row=0, column=2, sticky="ew")

            list_wrap = ttk.Frame(self.frame)
            list_wrap.grid(row=1, column=0, sticky="nsew")
            list_wrap.columnconfigure(0, weight=1)
            list_wrap.rowconfigure(0, weight=1)
            self.listbox = tk.Listbox(
                list_wrap,
                selectmode=tk.MULTIPLE,
                exportselection=False,
                activestyle="underline",
                height=9,
                borderwidth=0,
                highlightthickness=1,
                selectbackground="#245e9b",
                selectforeground="#ffffff",
            )
            scroll = ttk.Scrollbar(list_wrap, orient="vertical", command=self.listbox.yview)
            self.listbox.configure(yscrollcommand=scroll.set)
            self.listbox.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            self.listbox.bind("<<ListboxSelect>>", self._on_select)
            self.listbox.bind("<ButtonRelease-1>", self._show_clicked)
            self.listbox.bind("<KeyRelease>", self._show_active)

            ttk.Label(self.frame, textvariable=self.detail_var, wraplength=340).grid(row=2, column=0, sticky="w", pady=(4, 3))

            btns = ttk.Frame(self.frame)
            btns.grid(row=3, column=0, sticky="ew")
            ttk.Button(btns, text="Defaults", command=self.reset).pack(side="left")
            ttk.Button(btns, text="Select visible", command=self.select_visible).pack(side="left", padx=4)
            ttk.Button(btns, text="Clear", command=self.clear).pack(side="left")

            foot = ttk.Frame(self.frame)
            foot.grid(row=4, column=0, sticky="ew", pady=(5, 0))
            ttk.Label(foot, textvariable=self.count_var).pack(side="left")
            ttk.Entry(foot, textvariable=self.cap, width=5).pack(side="right")
            ttk.Label(foot, text="Cap (0=all)").pack(side="right", padx=(4, 4))

            self.category.trace_add("write", self._refresh)
            self.search.trace_add("write", self._refresh)
            self._refresh()

        def _refresh(self, *_) -> None:
            cat = self.category.get()
            term = self.search.get().strip().casefold()
            self.visible = [
                name for name in self.catalogue
                if term in name.casefold() and (cat == self.categories[0] or self.lookup[name].category == cat)
            ]
            self.listbox.delete(0, tk.END)
            for row, name in enumerate(self.visible):
                self.listbox.insert(tk.END, name)
                if name in self.selected:
                    self.listbox.selection_set(row)
            self.count_var.set(f"{len(self.selected)} selected / {len(self.visible)} visible")

        def _on_select(self, _event) -> None:
            self.selected.difference_update(self.visible)
            self.selected.update(self.visible[row] for row in self.listbox.curselection())
            self.count_var.set(f"{len(self.selected)} selected / {len(self.visible)} visible")
            update_summary()

        def _show_clicked(self, event) -> None:
            if self.visible:
                self._show_formula(self.listbox.nearest(event.y))

        def _show_active(self, _event) -> None:
            if self.visible:
                self._show_formula(self.listbox.index(tk.ACTIVE))

        def _show_formula(self, row: int) -> None:
            spec = self.lookup[self.visible[row]]
            extra = f" · {spec.domain}" if hasattr(spec, "domain") else f" · {spec.category}"
            self.detail_var.set(f"{spec.name}: {spec.formula}{extra}")

        def reset(self) -> None:
            self.selected = set(self.defaults)
            self._refresh()
            update_summary()

        def select_visible(self) -> None:
            self.selected.update(self.visible)
            self._refresh()
            update_summary()

        def clear(self) -> None:
            self.selected.clear()
            self._refresh()
            update_summary()

        def names(self) -> tuple[str, ...]:
            return tuple(name for name in self.catalogue if name in self.selected)

        def get_cap(self) -> int:
            return read_int(self.cap, "Function cap", minimum=0)

        def selected_count(self) -> int:
            cap = self.get_cap()
            return min(cap, len(self.selected)) if cap else len(self.selected)

    container = ttk.Frame(root, padding=(14, 10))
    container.pack(fill="both", expand=True)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(2, weight=3)
    container.rowconfigure(6, weight=2)

    ttk.Label(container, text="Wiggle Activation Zoo", style="Zoo.Title.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(
        container,
        text="Mix-and-match pairs: Part 1(ωz + φ) × Part 2(z) + b   |   Standalone activations run batched by family on the same task & seeds",
    ).grid(row=1, column=0, sticky="w", pady=(2, 8))

    pickers = ttk.Frame(container)
    pickers.grid(row=2, column=0, sticky="nsew")
    pickers.columnconfigure((0, 1, 2), weight=1, uniform="pickers")
    pickers.rowconfigure(0, weight=1)

    part1_picker = CataloguePicker(pickers, "Part 1  ·  shape", all_prim_names, DEFAULT_PART1, prim_categories, ACTIVATIONS)
    part2_picker = CataloguePicker(pickers, "Part 2  ·  gate", all_prim_names, DEFAULT_PART2, prim_categories, ACTIVATIONS)
    standalone_picker = CataloguePicker(pickers, "Standalone activations", all_st_names, DEFAULT_STANDALONE, st_categories, STANDALONE_MODELS)

    part1_picker.frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
    part2_picker.frame.grid(row=0, column=1, sticky="nsew", padx=5)
    standalone_picker.frame.grid(row=0, column=2, sticky="nsew", padx=(5, 0))

    sel_row = ttk.Frame(container)
    sel_row.grid(row=3, column=0, sticky="ew", pady=(7, 5))
    ttk.Label(sel_row, text="Apply caps").pack(side="left")
    ttk.Combobox(sel_row, textvariable=selection_mode, values=("first", "random"), state="readonly", width=9).pack(side="left", padx=(5, 10))
    ttk.Label(sel_row, text="Selection seed").pack(side="left")
    ttk.Entry(sel_row, textvariable=selection_seed, width=8).pack(side="left", padx=5)
    ttk.Label(sel_row, textvariable=summary_var, style="Zoo.Emphasis.TLabel").pack(side="right")

    task_label_to_id = {v: k for k, v in TASK_LABELS.items()}
    task_var = tk.StringVar(value=TASK_LABELS["four-point"])
    seeds_var = tk.StringVar(value="3")
    steps_var = tk.StringVar(value="1500")
    lr_var = tk.StringVar(value="0.03")
    batch_size_var = tk.StringVar(value="256")
    dtype_var = tk.StringVar(value="float32")
    device_var = tk.StringVar(value="CPU (4 workers)")
    cuda_index_var = tk.StringVar(value="0")
    cuda_batch_var = tk.StringVar(value=str(DEFAULT_CUDA_BATCH_SIZE))
    init_var = tk.StringVar(value="unit")
    dataset_var = tk.StringVar(value=find_default_jsonl())
    rrf_tr_q_var = tk.StringVar(value="192")
    rrf_te_q_var = tk.StringVar(value="96")
    rrf_topk_var = tk.StringVar(value="50")
    output_var = tk.StringVar(value=str(SCRIPT_DIR / "wiggle_zoo_runs"))

    def update_summary(*_) -> None:
        try:
            c1 = part1_picker.selected_count()
            c2 = part2_picker.selected_count()
            cs = standalone_picker.selected_count()
            reps = read_int(seeds_var, "Seeds")
            pairs = c1 * c2
            total = pairs + cs
            summary_var.set(f"{c1} × {c2} = {pairs:,} pairs  +  {cs:,} standalone  =  {total:,} entries  ·  {total * reps:,} fits")
        except ValueError as exc:
            summary_var.set(str(exc))

    for var in (part1_picker.cap, part2_picker.cap, standalone_picker.cap, seeds_var):
        var.trace_add("write", update_summary)
    update_summary()

    settings = ttk.LabelFrame(container, text="Run settings", padding=8)
    settings.grid(row=4, column=0, sticky="ew")
    settings.columnconfigure(0, weight=1)

    row0 = ttk.Frame(settings)
    row0.grid(row=0, column=0, sticky="w")
    ttk.Label(row0, text="Task").pack(side="left", padx=(0, 4))
    ttk.Combobox(row0, textvariable=task_var, values=tuple(TASK_LABELS.values()), state="readonly", width=27).pack(side="left", padx=(0, 10))
    for lbl, var, width in (
        ("Seeds", seeds_var, 6),
        ("Steps", steps_var, 7),
        ("LR", lr_var, 8),
        ("Minibatch", batch_size_var, 6),
    ):
        ttk.Label(row0, text=lbl).pack(side="left", padx=(0, 4))
        ttk.Entry(row0, textvariable=var, width=width).pack(side="left", padx=(0, 10))
    ttk.Label(row0, text="Precision").pack(side="left", padx=(0, 4))
    ttk.Combobox(row0, textvariable=dtype_var, values=("float32", "float64"), state="readonly", width=8).pack(side="left")

    row1 = ttk.Frame(settings)
    row1.grid(row=1, column=0, sticky="w", pady=(5, 0))
    ttk.Label(row1, text="Device").pack(side="left", padx=(0, 4))
    ttk.Combobox(row1, textvariable=device_var, values=("CPU (4 workers)", "CUDA GPU (batched)"), state="readonly", width=20).pack(side="left", padx=(0, 10))
    ttk.Label(row1, text="GPU idx").pack(side="left", padx=(0, 4))
    gpu_idx_entry = ttk.Entry(row1, textvariable=cuda_index_var, width=4, state="disabled")
    gpu_idx_entry.pack(side="left", padx=(0, 10))
    cuda_batch_lbl = ttk.Label(row1, text="Pairs per CUDA batch", state="disabled")
    cuda_batch_lbl.pack(side="left", padx=(0, 4))
    cuda_batch_entry = ttk.Entry(row1, textvariable=cuda_batch_var, width=5, state="disabled")
    cuda_batch_entry.pack(side="left", padx=(0, 10))
    ttk.Label(row1, text="Init").pack(side="left", padx=(0, 4))
    ttk.Combobox(row1, textvariable=init_var, values=INITIALIZATION_PROFILES, state="readonly", width=14).pack(side="left", padx=(0, 10))
    ttk.Label(row1, text="RRF Q (train/test/K)").pack(side="left", padx=(0, 4))
    rrf_tr_entry = ttk.Entry(row1, textvariable=rrf_tr_q_var, width=5)
    rrf_te_entry = ttk.Entry(row1, textvariable=rrf_te_q_var, width=5)
    rrf_k_entry = ttk.Entry(row1, textvariable=rrf_topk_var, width=4)
    rrf_tr_entry.pack(side="left", padx=(0, 3))
    rrf_te_entry.pack(side="left", padx=(0, 3))
    rrf_k_entry.pack(side="left")

    row2 = ttk.Frame(settings)
    row2.grid(row=2, column=0, sticky="ew", pady=(5, 0))
    row2.columnconfigure(1, weight=1)
    ds_label = ttk.Label(row2, text="JSONL Dataset")
    ds_label.grid(row=0, column=0, padx=(0, 5))
    ds_entry = ttk.Entry(row2, textvariable=dataset_var)
    ds_entry.grid(row=0, column=1, sticky="ew")

    def browse_dataset() -> None:
        initial = Path(dataset_var.get()).expanduser()
        chosen = filedialog.askopenfilename(
            parent=root,
            initialdir=str(initial.parent if initial.parent.is_dir() else SCRIPT_DIR),
            filetypes=[("JSONL datasets", "*.jsonl"), ("All files", "*.*")],
        )
        if chosen:
            dataset_var.set(chosen)

    ds_btn = ttk.Button(row2, text="Browse", command=browse_dataset)
    ds_btn.grid(row=0, column=2, padx=(6, 0))

    row3 = ttk.Frame(settings)
    row3.grid(row=3, column=0, sticky="ew", pady=(5, 0))
    row3.columnconfigure(1, weight=1)
    ttk.Label(row3, text="Output folder").grid(row=0, column=0, padx=(0, 5))
    ttk.Entry(row3, textvariable=output_var).grid(row=0, column=1, sticky="ew")

    def browse_output() -> None:
        initial = Path(output_var.get()).expanduser()
        chosen = filedialog.askdirectory(parent=root, initialdir=str(initial if initial.is_dir() else SCRIPT_DIR))
        if chosen:
            output_var.set(chosen)

    ttk.Button(row3, text="Browse", command=browse_output).grid(row=0, column=2, padx=(6, 0))

    def sync_task_defaults(*_) -> None:
        tid = task_label_to_id[task_var.get()]
        d = TASK_DEFAULTS[tid]
        steps_var.set(str(d["steps"]))
        lr_var.set(str(d["lr"]))
        batch_size_var.set(str(d["batch_size"]))
        init_var.set(str(d["initialization"]))
        st = "normal" if tid == "rrf-ltr" else "disabled"
        for w in (ds_label, ds_entry, ds_btn, rrf_tr_entry, rrf_te_entry, rrf_k_entry):
            w.configure(state=st)

    def sync_cuda_widgets(*_) -> None:
        st = "normal" if device_var.get().startswith("CUDA") else "disabled"
        for w in (gpu_idx_entry, cuda_batch_lbl, cuda_batch_entry):
            w.configure(state=st)

    task_var.trace_add("write", sync_task_defaults)
    device_var.trace_add("write", sync_cuda_widgets)
    sync_task_defaults()
    sync_cuda_widgets()

    act = ttk.Frame(container)
    act.grid(row=5, column=0, sticky="ew", pady=(8, 5))
    act.columnconfigure(3, weight=1)

    log_wrap = ttk.Frame(container)
    log_wrap.grid(row=6, column=0, sticky="nsew")
    log_wrap.columnconfigure(0, weight=1)
    log_wrap.rowconfigure(0, weight=1)
    log_box = tk.Text(log_wrap, height=8, wrap="word", state="disabled", font="TkFixedFont")
    log_scroll = ttk.Scrollbar(log_wrap, orient="vertical", command=log_box.yview)
    log_box.configure(yscrollcommand=log_scroll.set)
    log_box.grid(row=0, column=0, sticky="nsew")
    log_scroll.grid(row=0, column=1, sticky="ns")
    ttk.Label(container, textvariable=status_var).grid(row=7, column=0, sticky="w", pady=(5, 0))

    def append_logs(lines: list[str]) -> None:
        if not lines:
            return
        follow = log_box.yview()[1] >= 0.999
        log_box.configure(state="normal")
        log_box.insert(tk.END, "".join(lines))
        total_lines = int(log_box.index("end-1c").split(".")[0])
        if total_lines > 2500:
            log_box.delete("1.0", f"{total_lines - 2000}.0")
        if follow:
            log_box.see(tk.END)
        log_box.configure(state="disabled")

    def log_now(msg: str) -> None:
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        append_logs([f"[{stamp}] {msg}\n"])

    def open_run_folder() -> None:
        if run_dir is None:
            return
        try:
            open_in_file_manager(run_dir)
        except OSError as exc:
            messagebox.showerror("Open run folder", str(exc), parent=root)

    def worker(cfg: SweepConfig) -> None:
        try:
            run_sweep(cfg, events.put, cancel_event)
        except Exception as exc:
            events.put({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})

    def start_run() -> None:
        nonlocal running, run_dir
        if running:
            return
        try:
            sel_seed = read_int(selection_seed, "Selection seed", minimum=0)
            p1 = limit_selection(part1_picker.names(), part1_picker.get_cap(), selection_mode.get(), sel_seed)
            p2 = limit_selection(part2_picker.names(), part2_picker.get_cap(), selection_mode.get(), sel_seed + 1)
            st = limit_selection(standalone_picker.names(), standalone_picker.get_cap(), selection_mode.get(), sel_seed + 2)
            tid = task_label_to_id[task_var.get()]
            if device_var.get().startswith("CUDA"):
                target_dev = f"cuda:{read_int(cuda_index_var, 'GPU index', minimum=0)}"
                cuda_bs = read_int(cuda_batch_var, "Pairs per CUDA batch")
            else:
                target_dev = "cpu"
                cuda_bs = DEFAULT_CUDA_BATCH_SIZE
            try:
                rate = float(lr_var.get().strip())
            except ValueError as exc:
                raise ValueError("Learning rate must be a number.") from exc
            cfg = SweepConfig(
                task=tid,
                part1=p1,
                part2=p2,
                standalone=st,
                seeds=read_int(seeds_var, "Seeds"),
                steps=read_int(steps_var, "Steps"),
                learning_rate=rate,
                batch_size=read_int(batch_size_var, "Minibatch"),
                device=target_dev,
                output_dir=output_var.get().strip(),
                dataset_path=dataset_var.get().strip(),
                selection_seed=sel_seed,
                dtype=dtype_var.get(),
                initialization=init_var.get(),
                cuda_batch_size=cuda_bs,
                rrf_train_queries=read_int(rrf_tr_q_var, "RRF train queries"),
                rrf_test_queries=read_int(rrf_te_q_var, "RRF test queries"),
                rrf_top_k=read_int(rrf_topk_var, "RRF Top-K"),
            )
            validate_config(cfg)
        except ValueError as exc:
            status_var.set(str(exc))
            log_now(f"[ERROR] {exc}")
            return

        run_dir = None
        cancel_event.clear()
        total = len(cfg.part1) * len(cfg.part2) + len(cfg.standalone)
        progress.configure(maximum=max(1, total), value=0)
        start_btn.configure(state="disabled")
        cancel_btn.configure(state="normal")
        open_btn.configure(state="disabled")
        status_var.set(f"Starting {total:,} entries on {device_var.get()}...")
        log_now(status_var.get())
        running = True
        threading.Thread(target=worker, args=(cfg,), name="wiggle-zoo-worker", daemon=True).start()

    def cancel_run() -> None:
        if running and not cancel_event.is_set():
            cancel_event.set()
            status_var.set("Cancelling — scoring & saving completed entries...")
            log_now(status_var.get())
            cancel_btn.configure(state="disabled")

    def finish_ui() -> None:
        nonlocal running
        running = False
        start_btn.configure(state="normal")
        cancel_btn.configure(state="disabled")
        if run_dir is not None:
            open_btn.configure(state="normal")

    def on_close() -> None:
        nonlocal closing
        if closing:
            return
        closing = True
        if running:
            cancel_run()
        else:
            root.destroy()

    def drain_events() -> None:
        nonlocal run_dir
        buffered_logs: list[str] = []
        deadline = time.perf_counter() + 0.015
        for _ in range(200):
            if time.perf_counter() >= deadline:
                break
            try:
                ev = events.get_nowait()
            except queue.Empty:
                break
            stamp = datetime.now().astimezone().strftime("%H:%M:%S")
            kind = ev["kind"]
            if kind == "started":
                run_dir = ev.get("run_dir")
                progress.configure(maximum=max(1, ev["total"]), value=0)
                if run_dir:
                    buffered_logs.append(f"[{stamp}] Run folder: {run_dir}\n")
                    open_btn.configure(state="normal")
            elif kind == "activity":
                buffered_logs.append(f"[{stamp}] {ev['message']}\n")
            elif kind == "train_progress":
                done, total = ev["done"], ev["total"]
                progress.configure(maximum=max(1, total), value=done)
                if not cancel_event.is_set():
                    status_var.set(f"Phase 2/3 Training: {done:,} / {total:,} entries")
            elif kind == "entry":
                done, total = ev["done"], ev["total"]
                progress.configure(maximum=max(1, total), value=done)
                if ev.get("best_mrr") is not None:
                    mtxt = f"MRR {ev['best_mrr']:.4f} · R@10 {ev['best_recall_at_10']:.2%}"
                elif ev.get("best_accuracy") is not None:
                    mtxt = f"acc {ev['best_accuracy']:.2%} · loss {ev['best_loss']:.5g}"
                else:
                    mtxt = "invalid"
                buffered_logs.append(
                    f"[{stamp}] {done}/{total} [{ev['entry_type']}] {ev['name']} · "
                    f"{ev['solved']}/{ev['seeds']} solved · {mtxt}\n"
                )
                if not cancel_event.is_set():
                    status_var.set(f"Phase 3/3 Scoring: {done:,} / {total:,} entries")
            elif kind == "done":
                run_dir = ev.get("run_dir") or run_dir
                tag = "Cancelled" if ev["cancelled"] else "Finished"
                status_var.set(
                    f"{tag} · {ev['completed_entries']:,} / {ev['total']:,} entries recorded · "
                    f"{ev['solved_entries']:,} with a solved seed"
                )
                buffered_logs.append(f"[{stamp}] {status_var.get()}\n")
                finish_ui()
            elif kind == "error":
                status_var.set("Run failed — see log for details.")
                buffered_logs.append(f"[{stamp}] [ERROR] {ev['message']}\n")
                finish_ui()

        if buffered_logs:
            append_logs(buffered_logs)
        if closing and not running:
            root.destroy()
            return
        root.after(70, drain_events)

    start_btn = ttk.Button(act, text="Start sweep", style="Zoo.Run.TButton", command=start_run)
    start_btn.grid(row=0, column=0, padx=(0, 5))
    cancel_btn = ttk.Button(act, text="Cancel", command=cancel_run, state="disabled")
    cancel_btn.grid(row=0, column=1, padx=(0, 5))
    open_btn = ttk.Button(act, text="Open run folder", command=open_run_folder, state="disabled")
    open_btn.grid(row=0, column=2, padx=(0, 8))
    progress = ttk.Progressbar(act, mode="determinate")
    progress.grid(row=0, column=3, sticky="ew")

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(70, drain_events)
    root.mainloop()
    return 0


# =============================================================================
# CLI INTERFACE & ENTRY POINT
# =============================================================================

def _resolve_cli_list(requested: list[str] | None, default_vals: tuple[str, ...], all_vals: tuple[str, ...]) -> tuple[str, ...]:
    if not requested:
        return default_vals
    if requested == ["none"]:
        return ()
    if requested == ["all"]:
        return all_vals
    return tuple(requested)


def run_cli(args: argparse.Namespace) -> int:
    defaults = TASK_DEFAULTS[args.task]
    p1_raw = _resolve_cli_list(args.part1, DEFAULT_PART1, activation_names())
    p2_raw = _resolve_cli_list(args.part2, DEFAULT_PART2, activation_names())
    st_raw = _resolve_cli_list(args.standalone, DEFAULT_STANDALONE, standalone_names())

    config = SweepConfig(
        task=args.task,
        part1=limit_selection(p1_raw, args.part1_count, args.select, args.selection_seed),
        part2=limit_selection(p2_raw, args.part2_count, args.select, args.selection_seed + 1),
        standalone=limit_selection(st_raw, args.standalone_count, args.select, args.selection_seed + 2),
        seeds=args.seeds,
        steps=args.steps if args.steps is not None else int(defaults["steps"]),
        learning_rate=args.lr if args.lr is not None else float(defaults["lr"]),
        batch_size=args.batch_size if args.batch_size is not None else int(defaults["batch_size"]),
        device=args.device,
        output_dir=args.output_dir,
        dataset_path=args.dataset or find_default_jsonl(),
        selection_seed=args.selection_seed,
        dtype=args.dtype,
        initialization=args.initialization if args.initialization is not None else str(defaults["initialization"]),
        cuda_batch_size=args.cuda_batch_size,
        cuda_graphs=not args.no_cuda_graphs,
        train_points=args.train_points,
        test_points=args.test_points,
        rrf_train_queries=args.rrf_train_queries,
        rrf_test_queries=args.rrf_test_queries,
        rrf_top_k=args.rrf_top_k,
        rrf_max_docs=args.rrf_max_docs,
    )

    def emit(msg: dict[str, Any]) -> None:
        kind = msg["kind"]
        if kind == "started":
            print(f"{timestamp()} [START] {msg['total']:,} entries on {msg['device_name']} -> {msg['run_dir']}", flush=True)
        elif kind == "activity":
            print(f"{timestamp()} [INFO] {msg['message']}", flush=True)
        elif kind == "entry":
            if msg.get("best_mrr") is not None:
                mtxt = f"MRR {msg['best_mrr']:.4f} | R@10 {msg['best_recall_at_10']:.2%}"
            elif msg.get("best_accuracy") is not None:
                mtxt = f"acc {msg['best_accuracy']:.2%} | loss {msg['best_loss']:.5g}"
            else:
                mtxt = "invalid"
            print(
                f"{timestamp()} [{msg['done']}/{msg['total']}] ({msg['entry_type']}) {msg['name']} | "
                f"solved {msg['solved']}/{msg['seeds']} | {mtxt}",
                flush=True,
            )
        elif kind == "done":
            tag = "CANCELLED" if msg["cancelled"] else "DONE"
            print(
                f"{timestamp()} [{tag}] {msg['completed_entries']}/{msg['total']} finished | "
                f"{msg['solved_entries']} solved | {msg['run_dir']}",
                flush=True,
            )

    result = run_sweep(config, emit, threading.Event())
    return 130 if result["cancelled"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Run the sweep in the terminal without GUI.")
    mode.add_argument("--list-functions", action="store_true", help="List all Part 1 / Part 2 primitive activations.")
    mode.add_argument("--list-standalone", action="store_true", help="List all standalone activations.")

    parser.add_argument("--task", choices=TASK_IDS, default="four-point", help="Task to run (default: four-point).")
    parser.add_argument("--dataset", default="", help="Path to JSONL corpus for rrf-ltr (auto-detects beside script).")
    parser.add_argument("--part1", action="append", metavar="NAME", help="Part 1 primitive(s), 'all', or 'none'.")
    parser.add_argument("--part2", action="append", metavar="NAME", help="Part 2 primitive(s), 'all', or 'none'.")
    parser.add_argument("--standalone", action="append", metavar="NAME", help="Standalone model(s), 'all', or 'none'.")
    parser.add_argument("--part1-count", type=int, default=0, help="Cap Part 1 count (0 = all).")
    parser.add_argument("--part2-count", type=int, default=0, help="Cap Part 2 count (0 = all).")
    parser.add_argument("--standalone-count", type=int, default=0, help="Cap Standalone count (0 = all).")
    parser.add_argument("--select", choices=("first", "random"), default="first", help="Cap selection mode.")
    parser.add_argument("--selection-seed", type=int, default=0, help="Seed for random cap selection.")
    parser.add_argument("--seeds", type=int, default=3, help="Random seeds per entry.")
    parser.add_argument("--steps", type=int, default=None, help="Adam steps per seed (default depends on task).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default depends on task).")
    parser.add_argument("--batch-size", type=int, default=None, help="Train & eval minibatch size.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:INDEX.")
    parser.add_argument("--cuda-batch-size", type=int, default=DEFAULT_CUDA_BATCH_SIZE, help="Pairs per CUDA batch (ALL seeds included; splits only on OOM).")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="Disable CUDA Graph replay.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--initialization", choices=INITIALIZATION_PROFILES, default=None)
    parser.add_argument("--train-points", type=int, default=3072, help="Train points for dense-xor / checkerboard.")
    parser.add_argument("--test-points", type=int, default=10000, help="Held-out points for dense-xor / checkerboard.")
    parser.add_argument("--rrf-train-queries", type=int, default=192, help="Training queries for rrf-ltr.")
    parser.add_argument("--rrf-test-queries", type=int, default=96, help="Held-out evaluation queries for rrf-ltr.")
    parser.add_argument("--rrf-top-k", type=int, default=50, help="Top-K candidates per channel for rrf-ltr.")
    parser.add_argument("--rrf-max-docs", type=int, default=0, help="Optional corpus cap for rrf-ltr (0 = all docs).")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "wiggle_zoo_runs"), help="Parent folder for run outputs.")

    args = parser.parse_args(argv)
    try:
        if args.list_functions:
            for spec in _ACTIVATION_SPECS:
                print(f"{spec.name:28s} {spec.category:24s} {spec.domain:16s} {spec.formula}")
            return 0
        if args.list_standalone:
            for spec in _STANDALONE_SPECS:
                print(f"{spec.name:36s} {spec.category:24s} {spec.formula}")
            return 0
        if args.headless:
            return run_cli(args)
        return launch_gui()
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Wiggle Activation Zoo: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
