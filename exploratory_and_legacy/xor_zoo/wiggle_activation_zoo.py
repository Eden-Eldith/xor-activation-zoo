#!/usr/bin/env python3
"""Wiggle Activation Zoo for single-neuron XOR.

Run with Python 3.10+ with Tkinter and PyTorch installed:
    python wiggle_activation_zoo.py

Choose the function set and optional count for each slot. A cap of zero
uses the entire selection. CPU runs four independent pairs at a time with
one PyTorch thread per worker. CUDA fits all seeds of up to 64 pairs together
by default and needs CUDA-enabled PyTorch. Each timestamped folder holds
settings.json, run.log, results.csv, trials.jsonl and summary.json.

Use --help or --list-functions for the terminal interface.
"""
from __future__ import annotations

# Primitive activation functions shared by the picker and the training code.
from dataclasses import dataclass
from math import pi
from typing import Any, Callable, Optional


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


def _zoo_signed_floor(torch, x, floor=1e-3):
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
    return 1 - 4 * ((x / (2 * pi) + 0.25).remainder(1) - 0.5).abs()


def _zoo_tan_domain(torch, x):
    # Compare against the nearest pole rounded to the input dtype.
    wide_x = x.to(torch.float64)
    pole_index = ((wide_x - pi / 2) / pi).round()
    pole = (pole_index * pi + pi / 2).to(x.dtype)
    return (x != pole) | (wide_x.abs() >= pi / torch.finfo(x.dtype).eps)


def _zoo_softplus(torch, x):
    # logaddexp evaluates the formula stably on both tails.
    return torch.logaddexp(torch.zeros_like(x), x)


def _zoo_bump(torch, x):
    inside = x.abs() < 1
    denominator = torch.where(inside, 1 - x.square(), torch.ones_like(x))
    return torch.where(inside, torch.exp(1 - denominator.reciprocal()), torch.zeros_like(x))


def _zoo_ricker(torch, x):
    # The far tail underflows even in float64. Bound the intermediate square.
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
    ActivationSpec("Sinc", "Trigonometric", "sin(x)/x, with sinc(0) = 1", lambda t, x: t.sinc(x / pi)),
    ActivationSpec("Chirp", "Trigonometric", "sin(x²)", lambda t, x: t.sin(x.square())),
    ActivationSpec("Triangle", "Trigonometric", "triangle(x), period 2π", _zoo_triangle),
    ActivationSpec("Sawtooth", "Trigonometric", "2·frac(x/(2π) + ½) − 1", lambda t, x: 2 * (x / (2 * pi) + 0.5).remainder(1) - 1),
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


def activation_names(category=None):
    return tuple(spec.name for spec in _ACTIVATION_SPECS if category is None or spec.category == category)


def activation_categories():
    return tuple(dict.fromkeys(spec.category for spec in _ACTIVATION_SPECS))


"""Fit a single Wiggle neuron on the four rows of the XOR truth table."""

from math import isfinite


XOR_INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
XOR_TARGETS = (0, 1, 1, 0)
INITIALIZATION_PROFILES = ("unit", "positive-wide", "signed")
INITIALIZATION_DESCRIPTIONS = {
    "unit": "Start both activation inputs inside (0, 1).",
    "positive-wide": "Start both activation inputs above 1.",
    "signed": "Start with a wider projection and Wiggle frequency for signed inputs.",
}
PARAMETER_NAMES = ("w1", "w2", "c", "omega", "phi", "b")


def initial_parameters(torch, seed, profile):
    # Use a private CPU generator so PyTorch seeds, process order, and device
    # selection cannot change the common starting point of an activation pair.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    draws = torch.rand(5, generator=generator, dtype=torch.float64, device="cpu")
    w1, w2 = (draws[:2] - 0.5) * 0.30
    c = 0.35 + 0.05 * draws[2]
    omega = 0.8 + 0.4 * draws[3]
    phi = 0.025 + 0.05 * draws[4]
    if profile == "positive-wide":
        c = c + 1.5
    elif profile == "signed":
        w1, w2 = 4 * w1, 4 * w2
        c = c - 0.375
        omega = 2.5 + draws[3]
        phi = 2 * draws[4] - 1
    return torch.stack((w1, w2, c, omega, phi, torch.zeros_like(c)))


def safe_values(tensor):
    return [number if isfinite(number) else None for number in tensor.detach().tolist()]


def describe_domain_failure(activation, part, mask):
    invalid = [f"{x1}{x2}" for (x1, x2), valid in zip(XOR_INPUTS, mask.tolist()) if not valid]
    return f"Part {part} {activation.name} ({activation.domain}) at XOR rows {', '.join(invalid)}"


def fit_pair(part1, part2, seed, steps, learning_rate, device, stop_event=None, *,
             dtype="float32", initialization="unit"):
    """Fit sigmoid(2a) with Adam and BCE, keeping both activation functions exact.

    This evaluates all four rows every step and uses the same parameter
    initialization for a seed across all other pairs using the same profile.
    A failed step keeps the failing parameter snapshot and reports its stage.
    `steps` in the result counts completed Adam updates.
    """
    import torch

    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    if initialization not in INITIALIZATION_PROFILES:
        raise ValueError(f"unknown initialization profile {initialization!r}")
    if steps < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps and learning rate must be positive")

    tensor_options = {"device": torch.device(device), "dtype": getattr(torch, dtype)}
    inputs = torch.tensor(XOR_INPUTS, **tensor_options)
    targets = torch.tensor(XOR_TARGETS, **tensor_options)
    params = torch.nn.Parameter(initial_parameters(torch, seed, initialization).to(**tensor_options))
    optimizer = torch.optim.Adam((params,), lr=learning_rate, foreach=False)
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits
    completed_steps = 0

    def result(status, *, stage=None, error=None, z=None, u=None, a=None, loss=None):
        return {
            "seed": seed, "steps": completed_steps, "learning_rate": learning_rate,
            "initialization": initialization, "dtype": dtype,
            "status": status, "stage": stage, "error": error,
            "parameters": dict(zip(PARAMETER_NAMES, safe_values(params))),
            "z": safe_values(z) if z is not None else None,
            "u": safe_values(u) if u is not None else None,
            "a": safe_values(a) if a is not None else None,
            "loss": loss.item() if loss is not None else None,
            "probabilities": None, "predictions": None, "accuracy": None,
        }

    def forward_pass():
        z = inputs @ params[:2] + params[2]
        u = params[3] * z + params[4]
        masks = torch.stack((torch.isfinite(z) & torch.isfinite(u),
                             part1.valid_mask(torch, u), part2.valid_mask(torch, z)))
        finite, valid1, valid2 = masks.all(dim=1).tolist()
        if not finite:
            return result("nonfinite", stage="projection", error="Non-finite z or phase u", z=z, u=u)
        if not valid1:
            return result("domain", stage="part1", error=describe_domain_failure(part1, 1, masks[1]), z=z, u=u)
        if not valid2:
            return result("domain", stage="part2", error=describe_domain_failure(part2, 2, masks[2]), z=z, u=u)

        carrier = part1.evaluate(torch, u)
        gate = part2.evaluate(torch, z)
        a = carrier * gate + params[5]
        logits = 2 * a
        loss = loss_fn(logits, targets)
        finite_carrier, finite_gate, finite_logits, finite_loss = torch.stack(
            (carrier.isfinite().all(), gate.isfinite().all(), logits.isfinite().all(), loss.isfinite())
        ).tolist()
        if not finite_carrier:
            return result("nonfinite", stage="part1", error=f"{part1.name} returned a non-finite value", z=z, u=u, a=a)
        if not finite_gate:
            return result("nonfinite", stage="part2", error=f"{part2.name} returned a non-finite value", z=z, u=u, a=a)
        if not finite_logits or not finite_loss:
            return result("nonfinite", stage="loss", error="Non-finite logits or BCE loss", z=z, u=u, a=a)
        return z, u, a, logits, loss

    for step in range(steps):
        if stop_event is not None and step % 25 == 0 and stop_event.is_set():
            return result("cancelled", stage="training")
        optimizer.zero_grad(set_to_none=True)
        forward = forward_pass()
        if isinstance(forward, dict):
            return forward
        z, u, a, _, loss = forward
        loss.backward()
        if not params.grad.isfinite().all().item():
            return result("nonfinite", stage="gradient", error="Non-finite parameter gradient", z=z, u=u, a=a)
        optimizer.step()
        completed_steps += 1

    if stop_event is not None and stop_event.is_set():
        return result("cancelled", stage="evaluation")
    with torch.no_grad():
        forward = forward_pass()
        if isinstance(forward, dict):
            return forward
        z, u, a, logits, loss = forward
        probabilities = logits.sigmoid()
        predictions = (logits >= 0).int()
        summary = result("ok", z=z, u=u, a=a, loss=loss)
        summary["probabilities"] = safe_values(probabilities)
        summary["predictions"] = predictions.tolist()
        summary["accuracy"] = (predictions == targets).float().mean().item()
        return summary


# Batched XOR fits. The training step keeps parameters and state on the device.

_BATCH_HEALTHY = 0
_BATCH_PROJECTION = 1
_BATCH_DOMAIN1 = 2
_BATCH_DOMAIN2 = 3
_BATCH_NONFINITE1 = 4
_BATCH_NONFINITE2 = 5
_BATCH_LOSS = 6
_BATCH_GRADIENT = 7


class _ActivationGroups:
    def __init__(self, torch, activations, seeds, device):
        groups = {}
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
        return (torch.cat(outputs).index_select(0, self.inverse),
                torch.cat(masks).index_select(0, self.inverse))


class BatchedFit:
    """Independent Adam fits in a fixed-shape tensor, grouped by activation in each slot."""

    def __init__(self, pair_activations, seeds, steps, learning_rate, device, *,
                 dtype="float32", initialization="unit"):
        import torch

        self.torch = torch
        self.pairs = tuple(pair_activations)
        self.seeds = seeds
        self.steps = steps
        self.learning_rate = learning_rate
        self.initialization = initialization
        self.dtype = dtype
        if not self.pairs or seeds < 1 or steps < 1:
            raise ValueError("A batch needs at least one pair, seed and training step")
        if not (0 < learning_rate < float("inf")):
            raise ValueError("Adam learning rate must be finite and positive")
        if dtype not in ("float32", "float64") or initialization not in INITIALIZATION_PROFILES:
            raise ValueError("Invalid dtype or initialization profile")

        device = torch.device(device)
        options = {"device": device, "dtype": getattr(torch, dtype)}
        starting_points = torch.stack(
            [initial_parameters(torch, seed, initialization) for seed in range(seeds)]
        )
        params = starting_points.repeat((len(self.pairs), 1)).to(**options)
        self.params = params.requires_grad_(True)
        self.exp_avg = torch.zeros_like(params)
        self.exp_avg_sq = torch.zeros_like(params)
        self.completed = torch.zeros(len(params), device=device, dtype=torch.int64)
        self.status = torch.zeros(len(params), device=device, dtype=torch.int8)
        self.inputs = torch.tensor(XOR_INPUTS, **options)
        self.targets = torch.tensor(XOR_TARGETS, **options).expand(len(params), -1)
        self.phase_groups = _ActivationGroups(torch, (pair[0] for pair in self.pairs), seeds, device)
        self.gate_groups = _ActivationGroups(torch, (pair[1] for pair in self.pairs), seeds, device)

    def _forward(self):
        torch = self.torch
        params = self.params
        z = (self.inputs @ params[:, :2].T).T + params[:, 2:3]
        u = params[:, 3:4] * z + params[:, 4:5]
        phase, domain1 = self.phase_groups.evaluate(torch, u)
        gate, domain2 = self.gate_groups.evaluate(torch, z)
        a = phase * gate + params[:, 5:6]
        logits = 2 * a
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        loss = bce(logits, self.targets, reduction="none").mean(dim=1)

        # The last matching condition gives the same failure precedence as the
        # single-pair evaluator, including phase before gate on domain errors.
        code = torch.where(torch.isfinite(logits).all(1) & torch.isfinite(loss),
                           _BATCH_HEALTHY, _BATCH_LOSS)
        code = torch.where(torch.isfinite(gate).all(1), code, _BATCH_NONFINITE2)
        code = torch.where(torch.isfinite(phase).all(1), code, _BATCH_NONFINITE1)
        code = torch.where(domain2.all(1), code, _BATCH_DOMAIN2)
        code = torch.where(domain1.all(1), code, _BATCH_DOMAIN1)
        code = torch.where((torch.isfinite(z) & torch.isfinite(u)).all(1), code, _BATCH_PROJECTION)
        return z, u, a, logits, loss, code, domain1, domain2

    def step(self):
        """Do one device-only step. All shapes and dispatch groups remain fixed."""
        torch = self.torch
        with torch.enable_grad():
            active = self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)
            _, _, _, _, loss, code, _, _ = self._forward()
            healthy = active & code.eq(_BATCH_HEALTHY)
            grad, = torch.autograd.grad(loss, self.params, grad_outputs=healthy.to(self.params.dtype))

        with torch.no_grad():
            code = torch.where(healthy & ~torch.isfinite(grad).all(1), _BATCH_GRADIENT, code)
            self.status.copy_(torch.where(active, code, self.status))
            updated = active & code.eq(_BATCH_HEALTHY)
            self.completed.add_(updated)
            rows = updated[:, None]
            grad = torch.where(rows, grad, 0.0)

            # Use standard Adam defaults and CPU-style double precision for
            # the bias corrections before converting them to parameter dtype.
            first_moment = self.exp_avg.lerp(grad, 1 - 0.9)
            second_moment = self.exp_avg_sq.mul(0.999).addcmul(grad, grad, value=1 - 0.999)
            self.exp_avg.copy_(torch.where(rows, first_moment, self.exp_avg))
            self.exp_avg_sq.copy_(torch.where(rows, second_moment, self.exp_avg_sq))
            count = self.completed.clamp_min(1).to(torch.float64)[:, None]
            step_size = (-self.learning_rate / (1 - 0.9 ** count)).to(self.params.dtype)
            correction = (1 - 0.999 ** count).sqrt().to(self.params.dtype)
            denominator = (self.exp_avg_sq.sqrt() / correction).add_(1e-8)
            estimate = self.params.addcdiv(step_size * self.exp_avg, denominator)
            self.params.copy_(torch.where(rows, estimate, self.params))

    def active_count(self):
        """Count seeds that still need steps, synchronizing the selected device."""
        return int((self.status.eq(_BATCH_HEALTHY) & self.completed.lt(self.steps)).sum().item())

    def results(self, cancelled=False):
        """Build trial records in input pair order. Move finished state to CPU once."""
        torch = self.torch
        with torch.no_grad():
            z, u, a, logits, loss, final_code, mask1, mask2 = self._forward()
            codes = torch.where(self.status.eq(_BATCH_HEALTHY), final_code, self.status)
            counts = self.completed[:, None]
            predictions = logits.ge(0)
            accuracy = predictions.eq(self.targets).float().mean(1)
            columns = (counts, self.status[:, None], codes[:, None], self.params, z, u, a,
                       loss[:, None], logits.sigmoid(), predictions, accuracy[:, None], mask1, mask2)
            final_rows = torch.cat(tuple(field.to(torch.float64) for field in columns), dim=1).cpu().tolist()

        grouped = []
        for pair_index, pair in enumerate(self.pairs):
            start = pair_index * self.seeds
            grouped.append([
                self._trial(pair, seed, final_rows[start + seed], cancelled)
                for seed in range(self.seeds)
            ])
        return grouped

    def _trial(self, pair, seed, row, cancelled):
        steps, training_code, code = map(int, row[:3])
        values, z, u, a = row[3:9], row[9:13], row[13:17], row[17:21]
        loss, probabilities = row[21], row[22:26]
        predictions, accuracy = row[26:30], row[30]
        mask1, mask2 = row[31:35], row[35:39]
        def clean(numbers):
            return [number if isfinite(number) else None for number in numbers]

        trial = {
            "seed": seed, "steps": steps,
            "learning_rate": self.learning_rate, "initialization": self.initialization,
            "dtype": self.dtype, "parameters": dict(zip(PARAMETER_NAMES, clean(values))),
            "status": "ok", "stage": None, "error": None,
            "z": None, "u": None, "a": None, "loss": None,
            "probabilities": None, "predictions": None, "accuracy": None,
        }
        if training_code == _BATCH_HEALTHY:
            if cancelled:
                trial.update(status="cancelled", stage="training" if steps < self.steps else "evaluation")
                return trial
            if steps < self.steps:
                raise RuntimeError("Training has unfinished seeds. Run more steps or mark the batch cancelled.")

        trial.update(z=clean(z), u=clean(u))
        if code == _BATCH_HEALTHY:
            trial.update(a=clean(a), loss=loss, probabilities=probabilities,
                         predictions=[int(x) for x in predictions], accuracy=accuracy)
        elif code in (_BATCH_DOMAIN1, _BATCH_DOMAIN2):
            index = code - _BATCH_DOMAIN1
            mask = mask1 if index == 0 else mask2
            activation = pair[index]
            invalid = [f"{x1}{x2}" for (x1, x2), valid in zip(XOR_INPUTS, mask) if not valid]
            error = f"Part {index + 1} {activation.name} ({activation.domain}) at XOR rows {', '.join(invalid)}"
            trial.update(status="domain", stage=f"part{index + 1}", error=error)
        else:
            problems = {
                _BATCH_PROJECTION: ("projection", "Non-finite z or phase u"),
                _BATCH_NONFINITE1: ("part1", f"{pair[0].name} returned a non-finite value"),
                _BATCH_NONFINITE2: ("part2", f"{pair[1].name} returned a non-finite value"),
                _BATCH_LOSS: ("loss", "Non-finite logits or BCE loss"),
                _BATCH_GRADIENT: ("gradient", "Non-finite parameter gradient"),
            }
            stage, error = problems[code]
            trial.update(status="nonfinite", stage=stage, error=error)
            if code != _BATCH_PROJECTION:
                trial["a"] = clean(a)
        return trial


def launch_gui() -> int:
    """Launch the desktop interface without importing Tkinter for headless runs."""
    import os
    import queue
    import subprocess
    import sys
    import threading
    from datetime import datetime
    from pathlib import Path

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

    root.title("Wiggle Activation Zoo")
    root.geometry("1040x800")
    root.minsize(760, 665)

    style = ttk.Style(root)
    if style.theme_use() == "default" and "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("Zoo.Title.TLabel", font=("Arial", 17, "bold"))
    style.configure("Zoo.Emphasis.TLabel", font=("Arial", 10, "bold"))
    style.configure("Zoo.Run.TButton", padding=(14, 5))

    events = queue.Queue()
    cancel_event = threading.Event()
    running = False
    closing = False
    run_dir = None

    selection_mode = tk.StringVar(value="first")
    selection_seed = tk.StringVar(value="0")
    summary = tk.StringVar()
    status = tk.StringVar(value="Ready")
    all_names = tuple(activation_names())
    categories = ("All categories", *activation_categories())

    class FunctionPicker:
        def __init__(self, parent, label, defaults):
            self.frame = ttk.LabelFrame(parent, text=label, padding=10)
            self.frame.columnconfigure(0, weight=1)
            self.frame.rowconfigure(1, weight=1)
            self.defaults = tuple(name for name in defaults if name in ACTIVATIONS)
            self.catalogue = tuple(dict.fromkeys((*self.defaults, *all_names)))
            self.selected = set(self.defaults)
            self.visible = []
            self.category = tk.StringVar(value=categories[0])
            self.search = tk.StringVar()
            self.cap = tk.StringVar(value="0")
            self.count = tk.StringVar()
            self.detail = tk.StringVar(value="Click a function to view its equation.")

            filters = ttk.Frame(self.frame)
            filters.grid(row=0, column=0, sticky="ew", pady=(0, 7))
            filters.columnconfigure(2, weight=1)
            ttk.Combobox(
                filters, textvariable=self.category, values=categories, state="readonly", width=16
            ).grid(row=0, column=0, sticky="w")
            ttk.Label(filters, text="Search").grid(row=0, column=1, padx=(8, 5))
            ttk.Entry(filters, textvariable=self.search, width=8).grid(row=0, column=2, sticky="ew")

            list_frame = ttk.Frame(self.frame)
            list_frame.grid(row=1, column=0, sticky="nsew")
            list_frame.columnconfigure(0, weight=1)
            list_frame.rowconfigure(0, weight=1)
            self.listbox = tk.Listbox(
                list_frame,
                selectmode=tk.MULTIPLE,
                exportselection=False,
                activestyle="underline",
                height=8,
                borderwidth=0,
                highlightthickness=1,
                selectbackground="#245e9b",
                selectforeground="#ffffff",
            )
            scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.listbox.yview)
            self.listbox.configure(yscrollcommand=scroll.set)
            self.listbox.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            self.listbox.bind("<<ListboxSelect>>", self._selection_changed)
            self.listbox.bind("<ButtonRelease-1>", self._show_clicked)
            self.listbox.bind("<KeyRelease>", self._show_active)

            ttk.Label(self.frame, textvariable=self.detail, wraplength=360).grid(
                row=2, column=0, sticky="w", pady=(5, 3)
            )

            controls = ttk.Frame(self.frame)
            controls.grid(row=3, column=0, sticky="ew")
            ttk.Button(controls, text="Restore defaults", command=self.reset).pack(side="left")
            ttk.Button(controls, text="Select visible", command=self.select_visible).pack(
                side="left", padx=4
            )
            ttk.Button(controls, text="Clear", command=self.clear).pack(side="left")

            totals = ttk.Frame(self.frame)
            totals.grid(row=4, column=0, sticky="ew", pady=(6, 0))
            ttk.Label(totals, textvariable=self.count).pack(side="left")
            ttk.Entry(totals, textvariable=self.cap, width=5).pack(side="right")
            ttk.Label(totals, text="Cap (0 = all)").pack(side="right", padx=(4, 5))

            self.category.trace_add("write", self._refresh)
            self.search.trace_add("write", self._refresh)
            self._refresh()

        def _refresh(self, *_):
            category = self.category.get()
            term = self.search.get().strip().casefold()
            self.visible = [
                name for name in self.catalogue
                if term in name.casefold()
                and (category == categories[0] or ACTIVATIONS[name].category == category)
            ]
            self.listbox.delete(0, tk.END)
            for row, name in enumerate(self.visible):
                self.listbox.insert(tk.END, name)
                if name in self.selected:
                    self.listbox.selection_set(row)
            self.count.set(f"{len(self.selected)} selected  /  {len(self.visible)} visible")

        def _selection_changed(self, _event):
            self.selected.difference_update(self.visible)
            self.selected.update(self.visible[row] for row in self.listbox.curselection())
            self.count.set(f"{len(self.selected)} selected  /  {len(self.visible)} visible")
            update_summary()

        def _show_clicked(self, event):
            if self.visible:
                self._show_equation(self.listbox.nearest(event.y))

        def _show_active(self, _event):
            if self.visible:
                self._show_equation(self.listbox.index(tk.ACTIVE))

        def _show_equation(self, row):
            spec = ACTIVATIONS[self.visible[row]]
            self.detail.set(f"{spec.name}(x) = {spec.formula} · {spec.domain}")

        def reset(self):
            self.selected = set(self.defaults)
            self._refresh()
            update_summary()

        def select_visible(self):
            self.selected.update(self.visible)
            self._refresh()
            update_summary()

        def clear(self):
            self.selected.clear()
            self._refresh()
            update_summary()

        def names(self):
            return tuple(name for name in self.catalogue if name in self.selected)

        def selected_count(self):
            cap = self.get_cap()
            return min(cap, len(self.selected)) if cap else len(self.selected)

        def get_cap(self):
            return read_int(self.cap, "Function cap", minimum=0)

    def read_int(variable, label, minimum=1):
        try:
            value = int(variable.get())
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer.") from exc
        if value < minimum:
            raise ValueError(f"{label} must be at least {minimum}.")
        return value

    def update_summary(*_):
        try:
            count1 = part1.selected_count()
            count2 = part2.selected_count()
            repeats = read_int(seeds, "Seeds per pair")
            pairs = count1 * count2
            summary.set(f"{count1} × {count2} = {pairs:,} pairs   ·   {pairs * repeats:,} fits")
        except ValueError as exc:
            summary.set(str(exc))

    container = ttk.Frame(root, padding=(15, 12))
    container.pack(fill="both", expand=True)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(2, weight=3)
    container.rowconfigure(6, weight=2)
    ttk.Label(container, text="Wiggle Activation Zoo", style="Zoo.Title.TLabel").grid(
        row=0, column=0, sticky="w"
    )
    ttk.Label(
        container, text="Part 1 (ωz + φ)  ×  Part 2 (z)  +  learned baseline b"
    ).grid(row=1, column=0, sticky="w", pady=(2, 10))

    pickers = ttk.Frame(container)
    pickers.grid(row=2, column=0, sticky="nsew")
    pickers.columnconfigure((0, 1), weight=1, uniform="pickers")
    pickers.rowconfigure(0, weight=1)
    part1 = FunctionPicker(pickers, "Part 1   ·   shape", DEFAULT_PART1)
    part2 = FunctionPicker(pickers, "Part 2   ·   gate", DEFAULT_PART2)
    part1.frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
    part2.frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

    selection = ttk.Frame(container)
    selection.grid(row=3, column=0, sticky="ew", pady=(8, 6))
    ttk.Label(selection, text="Apply caps").pack(side="left")
    ttk.Combobox(
        selection, textvariable=selection_mode, values=("first", "random"), state="readonly", width=9
    ).pack(side="left", padx=(5, 12))
    ttk.Label(selection, text="Selection seed").pack(side="left")
    ttk.Entry(selection, textvariable=selection_seed, width=9).pack(side="left", padx=5)
    ttk.Label(selection, textvariable=summary, style="Zoo.Emphasis.TLabel").pack(side="right")

    seeds = tk.StringVar(value="3")
    steps = tk.StringVar(value="1500")
    learning_rate = tk.StringVar(value="0.03")
    device = tk.StringVar(value="CPU (4 workers)")
    cuda_index = tk.StringVar(value="0")
    cuda_batch_size = tk.StringVar(value=str(DEFAULT_CUDA_BATCH_SIZE))
    dtype = tk.StringVar(value="float32")
    initialization = tk.StringVar(value="unit")
    output_dir = tk.StringVar(value=str(Path.cwd() / "wiggle_zoo_runs"))
    for variable in (part1.cap, part2.cap, seeds):
        variable.trace_add("write", update_summary)
    update_summary()

    settings = ttk.LabelFrame(container, text="Run settings", padding=8)
    settings.grid(row=4, column=0, sticky="ew")
    settings.columnconfigure(0, weight=1)

    training = ttk.Frame(settings)
    training.grid(row=0, column=0, sticky="w")
    for label, var, width in (
        ("Seeds per pair", seeds, 5),
        ("Steps per seed", steps, 8),
        ("Learning rate", learning_rate, 9),
    ):
        ttk.Label(training, text=label).pack(side="left", padx=(0, 4))
        ttk.Entry(training, textvariable=var, width=width).pack(side="left", padx=(0, 11))
    ttk.Label(training, text="Precision").pack(side="left", padx=(0, 4))
    ttk.Combobox(
        training, textvariable=dtype, values=("float32", "float64"), state="readonly", width=8
    ).pack(side="left")

    hardware = ttk.Frame(settings)
    hardware.grid(row=1, column=0, sticky="w", pady=(5, 0))
    ttk.Label(hardware, text="Device").pack(side="left", padx=(0, 4))
    ttk.Combobox(
        hardware,
        textvariable=device,
        values=("CPU (4 workers)", "CUDA GPU (batched)"),
        state="readonly",
        width=21,
    ).pack(side="left", padx=(0, 11))
    ttk.Label(hardware, text="GPU index").pack(side="left", padx=(0, 4))
    index_entry = ttk.Entry(hardware, textvariable=cuda_index, width=4, state="disabled")
    index_entry.pack(side="left", padx=(0, 11))
    batch_label = ttk.Label(hardware, text="Pairs per CUDA batch", state="disabled")
    batch_label.pack(side="left", padx=(0, 4))
    batch_entry = ttk.Entry(hardware, textvariable=cuda_batch_size, width=5, state="disabled")
    batch_entry.pack(side="left", padx=(0, 11))
    ttk.Label(hardware, text="Initialization").pack(side="left", padx=(0, 4))
    ttk.Combobox(
        hardware,
        textvariable=initialization,
        values=INITIALIZATION_PROFILES,
        state="readonly",
        width=15,
    ).pack(side="left")

    init_description = tk.StringVar()

    def describe_initialization(*_):
        init_description.set(INITIALIZATION_DESCRIPTIONS[initialization.get()])

    initialization.trace_add("write", describe_initialization)
    describe_initialization()
    ttk.Label(settings, textvariable=init_description).grid(
        row=2, column=0, sticky="w", pady=(3, 0)
    )

    def toggle_cuda_settings(*_):
        state = "normal" if device.get().startswith("CUDA") else "disabled"
        for widget in (index_entry, batch_label, batch_entry):
            widget.configure(state=state)

    device.trace_add("write", toggle_cuda_settings)

    output = ttk.Frame(settings)
    output.grid(row=3, column=0, sticky="ew", pady=(5, 0))
    output.columnconfigure(1, weight=1)
    ttk.Label(output, text="Output folder").grid(row=0, column=0, padx=(0, 5))
    ttk.Entry(output, textvariable=output_dir).grid(row=0, column=1, sticky="ew")

    def browse_folder():
        initial = Path(output_dir.get()).expanduser()
        chosen = filedialog.askdirectory(parent=root, initialdir=initial if initial.is_dir() else Path.cwd())
        if chosen:
            output_dir.set(chosen)

    ttk.Button(output, text="Browse", command=browse_folder).grid(row=0, column=2, padx=(6, 0))

    activity = ttk.Frame(container)
    activity.grid(row=5, column=0, sticky="ew", pady=(8, 5))
    activity.columnconfigure(3, weight=1)

    trace = ttk.Frame(container)
    trace.grid(row=6, column=0, sticky="nsew")
    trace.columnconfigure(0, weight=1)
    trace.rowconfigure(0, weight=1)
    log = tk.Text(trace, height=7, wrap="word", state="disabled", font="TkFixedFont")
    log_scroll = ttk.Scrollbar(trace, orient="vertical", command=log.yview)
    log.configure(yscrollcommand=log_scroll.set)
    log.grid(row=0, column=0, sticky="nsew")
    log_scroll.grid(row=0, column=1, sticky="ns")
    ttk.Label(container, textvariable=status).grid(row=7, column=0, sticky="w", pady=(5, 0))

    def log_line(message):
        follow = log.yview()[1] >= 0.999
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        log.configure(state="normal")
        log.insert(tk.END, f"[{stamp}] {message}\n")
        if int(log.index("end-1c").split(".")[0]) > 1000:
            log.delete("1.0", "101.0")
        if follow:
            log.see(tk.END)
        log.configure(state="disabled")

    def open_run_folder():
        if run_dir is None:
            return
        try:
            if sys.platform == "win32":
                os.startfile(run_dir)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", run_dir])
            else:
                subprocess.Popen(["xdg-open", run_dir])
        except OSError as exc:
            messagebox.showerror("Open run folder", str(exc), parent=root)

    def worker(config):
        try:
            run_sweep(config, events.put, cancel_event)
        except Exception as exc:
            events.put({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})

    def start():
        nonlocal running, run_dir
        try:
            seed = read_int(selection_seed, "Selection seed", minimum=0)
            first = limit_selection(part1.names(), part1.get_cap(), selection_mode.get(), seed)
            second = limit_selection(part2.names(), part2.get_cap(), selection_mode.get(), seed + 1)
            if not first or not second:
                raise ValueError("Select at least one function for each part.")
            folder = output_dir.get().strip()
            if not folder:
                raise ValueError("Enter an output folder.")
            if device.get().startswith("CUDA"):
                index = read_int(cuda_index, "GPU index", minimum=0)
                target = f"cuda:{index}"
                batch_pairs = read_int(cuda_batch_size, "Pairs per CUDA batch")
            else:
                target = "cpu"
                batch_pairs = DEFAULT_CUDA_BATCH_SIZE
            try:
                rate = float(learning_rate.get())
            except ValueError as exc:
                raise ValueError("Learning rate must be a number.") from exc
            if not 0.0 < rate < float("inf"):
                raise ValueError("Learning rate must be positive and finite.")
            config = SweepConfig(
                part1=first,
                part2=second,
                seeds=read_int(seeds, "Seeds per pair"),
                steps=read_int(steps, "Steps per seed"),
                learning_rate=rate,
                device=target,
                output_dir=folder,
                selection_seed=seed,
                dtype=dtype.get(),
                initialization=initialization.get(),
                cuda_batch_size=batch_pairs,
            )
        except ValueError as exc:
            status.set(str(exc))
            return

        run_dir = None
        cancel_event.clear()
        progress.configure(maximum=len(first) * len(second), value=0)
        start_button.configure(state="disabled")
        cancel_button.configure(state="normal")
        open_button.configure(state="disabled")
        status.set(f"Starting {len(first) * len(second):,} pairs on {device.get()}")
        log_line(status.get())
        running = True
        controller = threading.Thread(target=worker, args=(config,), name="wiggle-zoo-controller")
        try:
            controller.start()
        except RuntimeError as exc:
            events.put({"kind": "error", "message": str(exc)})

    def cancel():
        if running and not cancel_event.is_set():
            cancel_event.set()
            status.set("Cancelling. Saving completed results.")
            log_line(status.get())
            cancel_button.configure(state="disabled")

    def close():
        nonlocal closing
        if running:
            closing = True
            cancel()
        else:
            root.destroy()

    def finish_run():
        nonlocal running
        running = False
        start_button.configure(state="normal")
        cancel_button.configure(state="disabled")
        if run_dir is not None:
            open_button.configure(state="normal")

    def poll_events():
        nonlocal run_dir
        for _ in range(200):
            try:
                event = events.get_nowait()
            except queue.Empty:
                break
            kind = event["kind"]
            if kind == "started":
                run_dir = event.get("run_dir", event.get("output_dir"))
                progress.configure(maximum=event["total"])
                device_name = event.get("device_name")
                if device_name:
                    batch_size = event.get("cuda_batch_size")
                    batch_text = f" · up to {batch_size:,} pairs per batch" if batch_size else ""
                    log_line(f"Running on {device_name}{batch_text}")
                if run_dir:
                    log_line(f"Run folder  {run_dir}")
                    open_button.configure(state="normal")
            elif kind == "pair":
                done, total = event["done"], event["total"]
                progress.configure(maximum=total, value=done)
                loss = event.get("loss")
                loss_text = f" · loss {loss:.5g}" if isinstance(loss, (float, int)) else ""
                failure_text = ""
                for key, label in (("domain_failures", "domain"), ("nonfinite_failures", "nonfinite")):
                    if event.get(key):
                        failure_text += f" · {event[key]} {label}"
                log_line(
                    f"{done}/{total}  {event['part1']} × {event['part2']} · "
                    f"{event['solved']}/{event['seeds']} solved · "
                    f"{event['status']}{loss_text}{failure_text}"
                )
                if not cancel_event.is_set():
                    status.set(f"{done:,} / {total:,} pairs finished")
            elif kind == "done":
                run_dir = event.get("run_dir") or run_dir
                outcome = "Cancelled" if event["cancelled"] else "Finished"
                status.set(
                    f"{outcome} · {event['done']:,} / {event['total']:,} pairs recorded"
                    f" · {event.get('solved_pairs', 0):,} with a successful seed"
                )
                log_line(status.get())
                finish_run()
            elif kind == "error":
                status.set("Run failed. See the log for details.")
                log_line(event["message"])
                finish_run()
            elif kind == "activity" and "message" in event:
                log_line(event["message"])
        if closing and not running:
            root.destroy()
        else:
            root.after(70, poll_events)

    start_button = ttk.Button(activity, text="Start sweep", style="Zoo.Run.TButton", command=start)
    start_button.grid(row=0, column=0, padx=(0, 5))
    cancel_button = ttk.Button(activity, text="Cancel", command=cancel, state="disabled")
    cancel_button.grid(row=0, column=1, padx=(0, 5))
    open_button = ttk.Button(activity, text="Open run folder", command=open_run_folder, state="disabled")
    open_button.grid(row=0, column=2, padx=(0, 8))
    progress = ttk.Progressbar(activity, mode="determinate")
    progress.grid(row=0, column=3, sticky="ew")

    root.protocol("WM_DELETE_WINDOW", close)
    root.after(70, poll_events)
    root.mainloop()
    return 0


# Sweep orchestration and output files.
import argparse
import csv
import importlib.metadata
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import random
import re
import signal
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


CPU_WORKERS = 4
DEFAULT_CUDA_BATCH_SIZE = 64
CUDA_CHECK_INTERVAL = 25
DEFAULT_PART1 = ("Sin", "Cos", "Cosh", "Sinh")
DEFAULT_PART2 = ("Tanh", "Artanh", "Coth", "Sigmoid", "Hard sigmoid", "Sinh × cosh")
CSV_COLUMNS = (
    "pair_id", "part1", "part2", "part1_formula", "part2_formula", "status",
    "seeds_requested", "seeds_finished", "valid", "solved", "domain_failures",
    "nonfinite_failures", "best_accuracy", "best_loss", "seconds", "worker_pid",
    "cuda_batch", "cuda_batch_pairs", "cuda_execution",
)
_CPU_STOP = None


@dataclass(frozen=True)
class SweepConfig:
    part1: tuple[str, ...]
    part2: tuple[str, ...]
    seeds: int = 3
    steps: int = 1500
    learning_rate: float = 0.03
    device: str = "cpu"
    output_dir: str = "wiggle_zoo_runs"
    selection_seed: int = 0
    dtype: str = "float32"
    initialization: str = "unit"
    cuda_batch_size: int = DEFAULT_CUDA_BATCH_SIZE
    cuda_graphs: bool = True


def limit_selection(names, limit, mode="first", seed=0):
    names = tuple(dict.fromkeys(names))
    if limit < 0:
        raise ValueError("Function caps must be zero or greater.")
    if mode not in ("first", "random"):
        raise ValueError("Selection mode must be first or random.")
    if limit == 0 or limit >= len(names):
        return names
    if mode == "first":
        return names[:limit]
    indices = sorted(random.Random(seed).sample(range(len(names)), limit))
    return tuple(names[i] for i in indices)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def validate_config(config):
    for name, selection in (("Part 1", config.part1), ("Part 2", config.part2)):
        if not selection:
            raise ValueError(f"Select at least one function for {name}.")
        unknown = set(selection).difference(ACTIVATIONS)
        if unknown:
            raise ValueError(f"Unknown activation in {name}: {', '.join(sorted(unknown))}. Use --list-functions.")
        if len(set(selection)) != len(selection):
            raise ValueError(f"{name} contains a duplicate function.")
    if config.seeds < 1 or config.steps < 1:
        raise ValueError("Seeds and steps must be positive integers.")
    if config.cuda_batch_size < 1:
        raise ValueError("CUDA pairs per batch must be a positive integer.")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("Adam learning rate must be finite and positive.")
    if config.dtype not in ("float32", "float64"):
        raise ValueError("Precision must be float32 or float64.")
    if config.initialization not in INITIALIZATION_PROFILES:
        raise ValueError("Choose one of the listed initializations.")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.device):
        raise ValueError("Device must be cpu, cuda, or cuda:INDEX.")
    if not str(config.output_dir).strip():
        raise ValueError("Choose an output folder.")


def torch_version():
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("Install PyTorch in the Python environment used to launch this app.") from error


def load_torch():
    try:
        import torch
    except (ImportError, OSError) as error:
        raise RuntimeError(f"PyTorch could not load in this Python environment: {error}") from error
    return torch


def cuda_name(device):
    torch = load_torch()
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable in PyTorch {torch.__version__}. "
            "Choose CPU or run the app with a CUDA-enabled PyTorch installation."
        )
    index = torch.device(device).index
    if index is not None and index >= torch.cuda.device_count():
        raise RuntimeError(f"{device} is unavailable. PyTorch sees {torch.cuda.device_count()} CUDA device(s).")
    return torch.cuda.get_device_name(index)


def init_cpu_worker(stop_signal):
    global _CPU_STOP
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _CPU_STOP = stop_signal
    torch = load_torch()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_cpu_pair(config, pair):
    return run_pair(config, pair, _CPU_STOP)


def run_pair(config, pair, stop_signal):
    _, name1, name2 = pair
    first, second = ACTIVATIONS[name1], ACTIVATIONS[name2]
    entered = timestamp()
    started = time.perf_counter()
    trials = []
    for seed in range(config.seeds):
        if stop_signal.is_set():
            break
        trial = fit_pair(first, second, seed, config.steps, config.learning_rate, config.device,
                         stop_signal, dtype=config.dtype, initialization=config.initialization)
        trials.append(trial)
        if trial["status"] == "cancelled":
            break
    return summarize_pair(config, pair, trials, entered, timestamp(), time.perf_counter() - started)


def summarize_pair(config, pair, trials, entered, finished_at, seconds):
    pair_id, name1, name2 = pair
    first, second = ACTIVATIONS[name1], ACTIVATIONS[name2]
    statuses = Counter(trial["status"] for trial in trials)
    valid = [trial for trial in trials if trial["status"] == "ok"]
    losses = [trial["loss"] for trial in valid if trial["loss"] is not None]
    finished = len(trials) - statuses["cancelled"]
    if finished < config.seeds:
        status = "cancelled"
    elif len(valid) == config.seeds:
        status = "complete"
    elif valid:
        status = "mixed"
    else:
        status = "invalid"
    return {
        "started_at": entered,
        "finished_at": finished_at,
        "pair_id": pair_id,
        "part1": name1,
        "part2": name2,
        "part1_formula": first.formula,
        "part2_formula": second.formula,
        "status": status,
        "seeds_requested": config.seeds,
        "seeds_finished": finished,
        "valid": len(valid),
        "solved": sum(trial["accuracy"] == 1.0 for trial in valid),
        "domain_failures": statuses["domain"],
        "nonfinite_failures": statuses["nonfinite"],
        "best_accuracy": max((trial["accuracy"] for trial in valid), default=None),
        "best_loss": min(losses, default=None),
        "seconds": round(seconds, 6),
        "worker_pid": os.getpid(),
        "trials": trials,
    }


def cpu_results(config, pairs, cancel):
    # Spawn keeps Tk and PyTorch state out of child processes, including on Windows.
    context = mp.get_context("spawn")
    stop_signal = context.Event()
    with ProcessPoolExecutor(max_workers=CPU_WORKERS, mp_context=context,
                             initializer=init_cpu_worker, initargs=(stop_signal,)) as pool:
        pending = {}
        try:
            while True:
                if cancel.is_set():
                    stop_signal.set()
                else:
                    for pair in itertools.islice(pairs, CPU_WORKERS - len(pending)):
                        pending[pool.submit(run_cpu_pair, config, pair)] = pair
                if not pending:
                    break
                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in done:
                    pair_id, first, second = pending.pop(future)
                    try:
                        yield future.result()
                    except Exception as error:
                        raise RuntimeError(f"CPU worker failed on pair {pair_id} ({first} × {second}): {error}") from error
        finally:
            stop_signal.set()


def capture_cuda_step(torch, batch):
    # PyTorch recommends warming up on a side stream before capturing a graph.
    main_stream = torch.cuda.current_stream()
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(main_stream)
    with torch.cuda.stream(warm_stream):
        batch.step()
        batch.step()
    main_stream.wait_stream(warm_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warm_stream):
        batch.step()
    main_stream.wait_stream(warm_stream)
    return graph


def fit_cuda_batch(torch, config, pairs_of_specs, cancel, graph_enabled, announce):
    def initialize():
        return BatchedFit(pairs_of_specs, config.seeds, config.steps, config.learning_rate,
                          config.device, dtype=config.dtype, initialization=config.initialization)

    batch = initialize()
    step = batch.step
    completed = 0
    mode = "eager"
    graph = None
    if graph_enabled and config.steps > 2 and not cancel.is_set():
        try:
            graph = capture_cuda_step(torch, batch)
        except (AttributeError, RuntimeError) as error:
            # A failed capture may follow completed warm-up steps. Reinitialize
            # so the eager attempt receives the full configured step budget.
            announce(f"CUDA graph unavailable. Using eager batching. {str(error).splitlines()[0]}")
            batch = initialize()
            step = batch.step
        else:
            completed = 2
            step = graph.replay
            mode = "graph"

    announce(f"CUDA execution | {'graph replay' if graph is not None else 'eager batching'}")
    next_report = max(CUDA_CHECK_INTERVAL, config.steps // 4)
    while completed < config.steps and not cancel.is_set():
        end = min(completed + CUDA_CHECK_INTERVAL, config.steps)
        for _ in range(completed, end):
            step()
        completed = end
        active = batch.active_count()  # One synchronization for the whole batch.
        if not active:
            break
        if completed >= next_report and completed < config.steps:
            announce(f"CUDA step {completed:,}/{config.steps:,} | {active:,} active fits")
            next_report += max(CUDA_CHECK_INTERVAL, config.steps // 4)
    return batch.results(cancelled=cancel.is_set() and completed < config.steps), mode


def cuda_results(config, pairs, cancel, announce):
    torch = load_torch()
    graph_enabled = config.cuda_graphs
    for batch_index, chunk in enumerate(iter(lambda: tuple(itertools.islice(pairs, config.cuda_batch_size)), ()), 1):
        if cancel.is_set():
            break
        announce(f"CUDA batch {batch_index} | pairs {chunk[0][0]}–{chunk[-1][0]} | {len(chunk) * config.seeds} fits")
        entered, start = timestamp(), time.perf_counter()
        pairs_of_specs = [(ACTIVATIONS[first], ACTIVATIONS[second]) for _, first, second in chunk]
        with torch.cuda.device(config.device):
            trials, execution = fit_cuda_batch(torch, config, pairs_of_specs, cancel, graph_enabled, announce)
        if execution == "eager" and config.steps > 2:
            graph_enabled = False
        finished_at, elapsed = timestamp(), time.perf_counter() - start
        for pair, pair_trials in zip(chunk, trials, strict=True):
            result = summarize_pair(config, pair, pair_trials, entered, finished_at, elapsed)
            result.update(cuda_batch=batch_index, cuda_batch_pairs=len(chunk), cuda_execution=execution)
            yield result


def file_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_sweep(config, emit, cancel):
    """Run a complete Cartesian product and publish progress through event dictionaries."""
    validate_config(config)
    version = torch_version()
    cpu = config.device == "cpu"
    device_name = "CPU" if cpu else cuda_name(config.device)
    workers = CPU_WORKERS if cpu else 1
    total = len(config.part1) * len(config.part2)
    run_stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = Path(config.output_dir).expanduser().resolve() / f"wiggle_zoo_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    counts = {
        "run_dir": str(run_dir), "started_at": timestamp(), "total": total, "done": 0,
        "completed_pairs": 0, "solved_pairs": 0, "cancelled": False,
    }
    settings = {
        **asdict(config),
        "workers": workers,
        "threads_per_cpu_worker": 1 if cpu else None,
        "execution": "cpu_process_pool" if cpu else "cuda_batched",
        "seconds_scope": "pair" if cpu else "CUDA batch (shared by its pairs)",
        "device_name": device_name,
        "python": platform.python_version(),
        "pytorch": version,
        "activation": "a = Part1(omega*z + phi) * Part2(z) + b",
        "preactivation": "z = w1*x1 + w2*x2 + c",
        "optimizer": "Adam",
        "loss": "binary cross-entropy on logits = 2*a",
        "inputs": XOR_INPUTS,
        "targets": XOR_TARGETS,
        "catalogue": {
            name: {"category": ACTIVATIONS[name].category, "domain": ACTIVATIONS[name].domain,
                   "formula": ACTIVATIONS[name].formula}
            for name in dict.fromkeys(config.part1 + config.part2)
        },
    }
    file_json(run_dir / "settings.json", settings)
    emit({"kind": "started", **counts, "workers": workers, "device_name": device_name,
          "cuda_batch_size": None if cpu else config.cuda_batch_size})

    pairs = ((index, first, second) for index, (first, second) in
             enumerate(itertools.product(config.part1, config.part2), start=1))
    with ((run_dir / "run.log").open("w", encoding="utf-8", buffering=1) as log_file,
          (run_dir / "trials.jsonl").open("w", encoding="utf-8", buffering=1) as trials_file,
          (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as csv_file):
        def write_log(message):
            log_file.write(f"{timestamp()} {message}\n")

        def announce(message):
            write_log(message)
            emit({"kind": "activity", "message": message})

        results = cpu_results(config, pairs, cancel) if cpu else cuda_results(config, pairs, cancel, announce)
        writer = csv.DictWriter(csv_file, CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        csv_file.flush()
        scheduler = f"{workers} CPU workers" if cpu else f"up to {config.cuda_batch_size} pairs per CUDA batch"
        write_log(f"START {total} pairs | {config.seeds} seeds | {config.steps} steps | {device_name} | {scheduler}")
        try:
            for result in results:
                writer.writerow(result)
                csv_file.flush()
                trials_file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                counts["done"] += 1
                counts["completed_pairs"] += result["status"] != "cancelled"
                counts["solved_pairs"] += result["solved"] > 0
                label = f"{result['part1']} × {result['part2']}"
                write_log(f"{result['status'].upper()} {result['pair_id']}/{total} {label} | "
                          f"solved {result['solved']}/{config.seeds} | valid {result['valid']} | "
                          f"domain {result['domain_failures']} | nonfinite {result['nonfinite_failures']} | "
                          f"{result['seconds']:.2f}s{' batch time' if not cpu else ''}")
                emit({"kind": "pair", "done": counts["done"], "total": total,
                      "part1": result["part1"], "part2": result["part2"], "loss": result["best_loss"],
                      "solved": result["solved"], "seeds": config.seeds, "valid": result["valid"],
                      "pair_id": result["pair_id"], "status": result["status"],
                      "domain_failures": result["domain_failures"], "nonfinite_failures": result["nonfinite_failures"],
                      "timestamp": result["finished_at"]})
        except KeyboardInterrupt:
            cancel.set()
        except Exception as error:
            counts["error"] = str(error)
            write_log(f"ERROR {error}")
            raise
        finally:
            results.close()
            counts["finished_at"] = timestamp()
            counts["cancelled"] = cancel.is_set() and counts["completed_pairs"] < total
            status = "ERROR" if "error" in counts else "CANCELLED" if counts["cancelled"] else "FINISH"
            write_log(f"{status} {counts['completed_pairs']}/{total} pairs finished | {counts['solved_pairs']} pairs solved")
            file_json(run_dir / "summary.json", counts)
    emit({"kind": "done", **counts})
    return counts


def run_cli(args):
    names = activation_names()
    first = tuple(args.part1) if args.part1 else tuple(name for name in DEFAULT_PART1 if name in ACTIVATIONS)
    second = tuple(args.part2) if args.part2 else tuple(name for name in DEFAULT_PART2 if name in ACTIVATIONS)
    first = names if first == ("all",) else first
    second = names if second == ("all",) else second
    config = SweepConfig(
        part1=limit_selection(first, args.part1_count, args.select, args.selection_seed),
        part2=limit_selection(second, args.part2_count, args.select, args.selection_seed + 1),
        seeds=args.seeds, steps=args.steps, learning_rate=args.lr, device=args.device,
        output_dir=args.output_dir, selection_seed=args.selection_seed,
        dtype=args.dtype, initialization=args.initialization,
        cuda_batch_size=args.cuda_batch_size, cuda_graphs=not args.no_cuda_graphs,
    )

    def report(message):
        if message["kind"] == "started":
            device_info = message['device_name']
            if message['cuda_batch_size'] is not None:
                device_info += f" (up to {message['cuda_batch_size']} pairs per batch)"
            print(f"{timestamp()} Starting {message['total']} pairs on {device_info}.")
            print(message["run_dir"], flush=True)
        elif message["kind"] == "activity":
            print(f"{timestamp()} {message['message']}", flush=True)
        elif message["kind"] == "pair":
            print(f"{timestamp()} [{message['done']}/{message['total']}] "
                  f"{message['part1']} × {message['part2']} | {message['status']} | "
                  f"XOR solved {message['solved']}/{message['seeds']}", flush=True)
        elif message["kind"] == "done":
            label = "Cancelled" if message["cancelled"] else "Finished"
            print(f"{timestamp()} {label}: {message['completed_pairs']}/{message['total']} pairs finished. "
                  f"{message['solved_pairs']} pairs solved XOR.", flush=True)

    result = run_sweep(config, report, threading.Event())
    return 130 if result["cancelled"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Wiggle Activation Zoo. Launch without arguments for the Tkinter app.",
        epilog="Example: python wiggle_activation_zoo.py --headless --part1 Cosh --part2 Tanh --device cuda",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="run the sweep in the terminal")
    mode.add_argument("--list-functions", action="store_true", help="show catalogue names, categories and domains")
    parser.add_argument("--part1", action="append", metavar="NAME", help="repeat for more Part 1 functions, or use all")
    parser.add_argument("--part2", action="append", metavar="NAME", help="repeat for more Part 2 functions, or use all")
    parser.add_argument("--part1-count", type=int, default=0, help="limit Part 1 selection (0 uses every selected function)")
    parser.add_argument("--part2-count", type=int, default=0, help="limit Part 2 selection (0 uses every selected function)")
    parser.add_argument("--select", choices=("first", "random"), default="first", help="how to apply each function cap")
    parser.add_argument("--selection-seed", type=int, default=0, help="seed for capped random selection")
    parser.add_argument("--seeds", type=int, default=3, help="number of runs per pair")
    parser.add_argument("--steps", type=int, default=1500, help="maximum Adam steps per seed")
    parser.add_argument("--lr", type=float, default=0.03, help="Adam learning rate")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:INDEX")
    parser.add_argument("--cuda-batch-size", type=int, default=DEFAULT_CUDA_BATCH_SIZE,
                        help="maximum pairs trained together on CUDA (default: %(default)s)")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="use eager CUDA batches")
    parser.add_argument("--output-dir", default="wiggle_zoo_runs", help="parent folder for timestamped run folders")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--initialization", choices=INITIALIZATION_PROFILES, default="unit")
    args = parser.parse_args(argv)
    try:
        if args.list_functions:
            for spec in ACTIVATIONS.values():
                print(f"{spec.name:26} {spec.category:25} {spec.domain}")
            return 0
        if args.headless:
            return run_cli(args)
        return launch_gui()
    except Exception as error:
        print(f"Wiggle Activation Zoo: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
