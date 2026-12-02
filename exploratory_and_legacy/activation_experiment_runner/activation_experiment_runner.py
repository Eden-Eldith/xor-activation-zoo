#!/usr/bin/env python3
"""Replay the single-neuron XOR experiments from the DeepSeek Insight Review export.

Examples:
    python activation_experiment_runner.py
    python activation_experiment_runner.py --device cuda:0 --experiment cosh-product
    python activation_experiment_runner.py --list

The trainable experiments use PyTorch. The artanh searches use NumPy and SciPy
on the CPU. The hand calculations use the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable


INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
TARGETS = (0, 1, 1, 0)
ARTANH_SAVED_PARAMETERS = (0.5221664, -0.34746348, 11.7819141, -8.63475764, -19.90877883)


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    cells: str
    history: str
    run: Callable
    training: Training | None = None
    completed: bool = True


@dataclass(frozen=True)
class Training:
    initialize: Callable
    forward: Callable
    seeds: int
    steps: int
    lr: float
    loss: str = "mse"
    stop_loss: float | None = None
    grad_clip: float | None = None
    dtype: str = "float32"
    strict_threshold: bool = False
    restore_best: bool = False
    domain_limit: float | None = None
    check_gradients: bool = False
    stop_on_correct: bool = False
    anchor_counts: tuple[int, ...] = ()
    diagnostic_seed: int | None = None
    flat_projection: bool = False


class TimestampFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds")


def prepare_log(directory):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S-%f%z")
    path = directory / f"activation_experiments_{stamp}.log"
    logger = logging.getLogger("activation_experiments")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = TimestampFormatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="x", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger, path.resolve()


def log_data(log, label, data):
    log.info("%s %s", label, json.dumps(data, allow_nan=False))


def sigmoid_scalar(x):
    if x < 0:
        exp_x = math.exp(x)
        return exp_x / (1 + exp_x)
    return 1 / (1 + math.exp(-x))


def analytic_cases(experiment, args, log, torch):
    is_coth = experiment.name == "coth-analytic"
    offsets = (-3,) if is_coth else (-3, -4)
    for c in offsets:
        omega, phi, baseline = 2, -2 * (c + 1), 2
        log_data(log, "parameters", {"w1": 1, "w2": 1, "c": c, "omega": omega, "phi": phi, "b": baseline})
        for (x1, x2), target in zip(INPUTS, TARGETS):
            z = x1 + x2 + c
            q = omega * z + phi
            gain = math.cosh(q)
            gate = math.cosh(z) / math.sinh(z) if is_coth else math.tanh(z)
            activation = gain * gate + baseline
            probability = sigmoid_scalar(2 * activation)
            log_data(log, "row", dict(input=[x1, x2], z=z, q=q, gain=gain, gate=gate,
                                     activation=activation, probability=probability,
                                     prediction=int(probability >= 0.5), target=target))


def artanh_search(experiment, args, log, torch):
    import numpy as np
    import scipy
    from scipy.optimize import differential_evolution

    long_run = experiment.name == "artanh-search-reset"
    sums = np.array([0.0, 1.0, 1.0, 2.0])
    targets = np.array(TARGETS)
    bounds = [(-0.9, 0.9), (-0.95, 0.95), (-12, 12), (-12, 12), (-20, 20)]

    def sigmoid(logits):
        return 1 / (1 + np.exp(-np.clip(logits, -100, 100)))

    def loss(parameters):
        w, c, omega, phi, baseline = parameters
        z = w * sums + c
        if np.any(np.abs(z) >= (0.999999 if long_run else 0.999)):
            floor = 0.999 if long_run else 0.998
            return (100 if long_run else 1000) + 1000 * np.sum(np.maximum(np.abs(z) - floor, 0) ** 2)
        activation = np.cosh(np.clip(omega * z + phi, -20, 20)) * np.arctanh(z) + baseline
        probs = sigmoid(2 * activation)
        eps = 1e-12
        return -np.mean(targets * np.log(probs + eps) + (1 - targets) * np.log(1 - probs + eps))

    def report(label, parameters):
        w, c, omega, phi, baseline = parameters
        z = w * sums + c
        q = omega * z + phi
        data = dict(w=float(w), c=float(c), omega=float(omega), phi=float(phi), b=float(baseline),
                    objective=float(loss(parameters)), z=z.tolist(), q=q.tolist())
        if np.all(np.abs(z) < 1):
            activation = np.cosh(q) * np.arctanh(z) + baseline
            probabilities = sigmoid(2 * activation)
            data.update(activation=activation.tolist(), probabilities=probabilities.tolist(),
                        accuracy=float(np.mean((probabilities >= 0.5) == targets)))
        log_data(log, label, data)

    seed, popsize, maxiter = (1, 20, 2000) if long_run else (2, 15, 120)
    if args.max_search_iterations is not None:
        maxiter = min(maxiter, args.max_search_iterations)
    log_data(log, "optimizer", dict(name="differential_evolution", device="cpu", seed=seed,
                                    popsize=popsize, maxiter=maxiter, tol=1e-10, polish=True,
                                    numpy=np.__version__, scipy=scipy.__version__))
    if not long_run:
        report("archived_parameter_check", ARTANH_SAVED_PARAMETERS)
    result = differential_evolution(loss, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
                                    tol=1e-10, polish=True)
    log_data(log, "optimizer_result", dict(iterations=result.nit, evaluations=result.nfev,
                                          converged=bool(result.success), message=str(result.message)))
    report("search_result", result.x)


def initialize_slice(torch, mode):
    if mode == "sinh-cosh":
        return {
            "w1": torch.randn(1), "w2": torch.randn(1), "c": torch.randn(1) * 0.5,
            "omega": torch.randn(1) * 0.5 + 1, "phi": torch.randn(1) * 0.5, "b": torch.zeros(1),
        }
    scale, bias_scale = (0.5, 0.2) if mode == "controlled" else (2, 0.5)
    params = {
        "w1": torch.randn(1) * scale, "w2": torch.randn(1) * scale,
        "c": torch.randn(1) * bias_scale, "omega": torch.tensor([3.0]),
        "phi": torch.tensor([0.0]),
    }
    if mode != "hard-output":
        params["b"] = torch.zeros(1)
    return params


def initialize_vector(torch, mode):
    if mode in {"artanh", "artanh-long"}:
        w_scale, c_scale, frequency_scale = (0.12, 0.03, 0.05) if mode == "artanh" else (0.15, 0.05, 0.1)
        return {
            "w": torch.randn(2) * w_scale, "c": torch.tensor(-0.2) + torch.randn(()) * c_scale,
            "omega": torch.tensor(1.0) + torch.randn(()) * frequency_scale,
            "phi": torch.randn(()) * frequency_scale, "b": torch.tensor(0.0),
        }
    w_scale, c_center, c_scale, freq_scale, phi_scale = {
        "cosh-tanh": (1, -2, 0.2, 0.1, 0.1),
        "cosh-product": (0.5, 0, 0.2, 0.2, 0.2),
        "coth-long": (1, 0, 0.5, 0.1, 0.1),
        "coth": (0.7, -1, 0.7, 0.2, 0.2),
    }[mode]
    w = torch.randn(2) * w_scale
    c = torch.randn(1) * c_scale + c_center
    if mode == "cosh-product":
        omega = torch.randn(1) * freq_scale + 1.0
        phi = torch.randn(1) * phi_scale
    else:
        omega = torch.tensor([1.0]) + freq_scale * torch.randn(1)
        phi = phi_scale * torch.randn(1)
    return dict(w=w, c=c, omega=omega, phi=phi, b=torch.zeros(1))


def initialize_idw(torch, anchor_count, seed, learned_scale, own_generator=False):
    generator = torch.Generator(device="cpu").manual_seed(seed) if own_generator else None
    w = torch.randn(2, generator=generator) * 0.5
    c = torch.randn(1, generator=generator) * 0.2
    if learned_scale:
        mu = torch.linspace(-1, 1, anchor_count) + 0.2 * torch.randn(anchor_count, generator=generator)
    else:
        mu = torch.empty(anchor_count).uniform_(-1, 1)
    v = torch.randn(anchor_count, generator=generator) * 0.5
    softplus_inverse_two = math.log(math.exp(2.0) - 1)
    params = dict(w=w, c=c, mu=mu, v=v, p_raw=torch.tensor(softplus_inverse_two), b=torch.tensor(0.0))
    if learned_scale:
        params["scale_raw"] = torch.tensor(softplus_inverse_two)
    return params


def project(inputs, p, flat=False):
    if "w1" in p:
        return p["w1"] * inputs[:, 0:1] + p["w2"] * inputs[:, 1:2] + p["c"]
    weights = p["w"] if flat else p["w"][:, None]
    return inputs @ weights + p["c"]


def hyperbolic(torch, z, p, gate_name, q_limit=None, logit_limit=None, coth_eps=None):
    q = p["omega"] * z + p["phi"]
    if q_limit is not None:
        q = q.clamp(-q_limit, q_limit)
    if gate_name == "tanh":
        gate = z.tanh()
    elif gate_name == "product":
        gate = z.sinh() * z.cosh()
    elif gate_name == "coth":
        tanh_z = z.tanh()
        sign = (tanh_z + 1e-12).sign() if coth_eps == 1e-4 else torch.where(tanh_z >= 0, 1.0, -1.0)
        gate = 1.0 / torch.where(tanh_z.abs() < coth_eps, sign * coth_eps, tanh_z)
    elif gate_name == "artanh":
        gate = z.atanh()
    else:
        raise ValueError(f"Unknown hyperbolic gate {gate_name}")

    if gate_name == "product":
        # Match the notebook's left-to-right floating-point multiplication.
        activation = q.cosh() * z.sinh() * z.cosh() + p["b"]
    else:
        activation = q.cosh() * gate + p["b"]
    logits = 2 * activation
    if logit_limit is not None:
        logits = logits.clamp(-logit_limit, logit_limit)
    return logits, logits.sigmoid(), dict(z=z, q=q, gate=gate, activation=activation)


def sinh_cosh(torch, z, p):
    q = p["omega"] * z + p["phi"]
    gate = z.cosh()
    activation = q.sinh() * gate + p["b"]
    logits = 2 * activation
    return logits, logits.sigmoid(), dict(z=z, q=q, gate=gate, activation=activation)


def wiggle(torch, z, p, output_hard=False, controlled=False):
    oscillation = (p["omega"] * z + p["phi"]).sin()
    if output_hard:
        gate = z.tanh()
        activation = oscillation * gate
        logits = 2 * activation
        output = (0.2 * logits + 0.5).clamp(0, 1)
    else:
        gate = (0.2 * z + 0.5).clamp(0, 1)
        activation = oscillation * gate + p["b"]
        logits = 2 * activation
        output = logits.sigmoid()
    details = dict(z=z, gate=gate, activation=activation)
    if controlled:
        details["penalty"] = (z.abs() - 2.3).relu().square().mean()
    return logits, output, details


def idw(torch, z, params, reciprocal=False, vector_values=False):
    softplus = torch.nn.functional.softplus
    p = softplus(params["p_raw"]) + 1e-3
    d = ((z - params["mu"][None, :]) ** 2 + 1e-6).sqrt()
    q = 1.0 / d.pow(p) if reciprocal else d.pow(-p)
    values = params["v"] if vector_values else params["v"][None, :]
    activation = (q * values).sum(1, keepdim=True) / q.sum(1, keepdim=True) + params["b"]
    scale = softplus(params["scale_raw"]) if "scale_raw" in params else 2.0
    logits = scale * activation
    return logits, logits.sigmoid(), dict(z=z, activation=activation, p=p, scale=scale)


def scalar_or_list(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        items = value.flatten().tolist()
        if value.ndim > 1 and value.shape[-1] > 1:
            return [[clean_number(item) for item in row] for row in value.tolist()]
        return clean_number(items[0]) if len(items) == 1 else [clean_number(item) for item in items]
    return clean_number(value)


def clean_number(value):
    return value if math.isfinite(value) else str(value)


def fit(torch, spec, inputs, targets, seed, steps, anchor_count):
    torch.manual_seed(seed)
    initial = spec.initialize(torch, seed, anchor_count)
    params = {name: torch.nn.Parameter(value.to(inputs.device)) for name, value in initial.items()}
    optimizer = torch.optim.Adam(params.values(), lr=spec.lr)
    functional = torch.nn.functional
    predict = (lambda p: p > 0.5) if spec.strict_threshold else (lambda p: p >= 0.5)
    if spec.flat_projection:
        targets = targets[:, 0]

    def objective(logits, probs, details):
        if spec.loss == "bce_logits":
            return functional.binary_cross_entropy_with_logits(logits, targets)
        if spec.loss == "bce":
            return functional.binary_cross_entropy(probs, targets)
        mse = functional.mse_loss(probs, targets)
        return mse + details["penalty"] if "penalty" in details else mse

    best_loss, best_step, checkpoint = math.inf, None, None
    last_train_loss = None
    reason = "step_limit"
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        z = project(inputs, params, flat=spec.flat_projection)
        if spec.domain_limit is not None and (z.abs() >= spec.domain_limit).any().item():
            reason = "training_domain_guard"
            break
        logits, probabilities, details = spec.forward(torch, z, params)
        if spec.loss == "bce" and not torch.isfinite(probabilities).all().item():
            reason = "nonfinite_prediction"
            break
        loss = objective(logits, probabilities, details)
        last_train_loss = loss.item()
        if not math.isfinite(last_train_loss):
            reason = "nonfinite_loss"
            break
        loss.backward()
        if spec.check_gradients and any(not torch.isfinite(p.grad).all().item() for p in params.values()):
            reason = "nonfinite_gradient"
            break
        if spec.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params.values(), spec.grad_clip)
        optimizer.step()
        if last_train_loss < best_loss:
            best_loss, best_step = last_train_loss, step
            if spec.restore_best:
                checkpoint = {k: v.detach().clone() for k, v in params.items()}
        if spec.stop_loss is not None and last_train_loss < spec.stop_loss:
            if not spec.stop_on_correct or (predict(probabilities) == targets.bool()).all().item():
                reason = "loss_target"
                break

    with torch.no_grad():
        if checkpoint is not None:
            for name, value in checkpoint.items():
                params[name].copy_(value)
        z = project(inputs, params, flat=spec.flat_projection)
        row = dict(seed=seed, steps=step, stop=reason, best_step=best_step,
                   last_train_loss=None if last_train_loss is None else clean_number(last_train_loss),
                   best_train_loss=None if best_step is None else best_loss)
        if spec.domain_limit is not None and (
            reason == "training_domain_guard" or (z.abs() >= 1).any().item()
        ):
            row.update(stop="training_domain_guard" if reason == "training_domain_guard" else "final_domain_guard",
                       z=scalar_or_list(z))
            return row
        logits, probabilities, details = spec.forward(torch, z, params)
        row.update({key: scalar_or_list(value) for key, value in details.items()})
        row["parameters"] = {name: scalar_or_list(value) for name, value in params.items()}
        row["logits"] = scalar_or_list(logits)
        row["probabilities"] = scalar_or_list(probabilities)
        if torch.isfinite(probabilities).all().item():
            predicted = predict(probabilities)
            row["predictions"] = predicted.int().flatten().tolist()
            row["accuracy"] = (predicted == targets.bool()).float().mean().item()
            row["loss"] = scalar_or_list(objective(logits, probabilities, details))
            if "penalty" in details:
                row["mse"] = scalar_or_list(functional.mse_loss(probabilities, targets))
        return row


def run_training(experiment, args, log, torch):
    spec = experiment.training
    torch.set_default_dtype(getattr(torch, spec.dtype))
    device = torch.device(args.device)
    inputs = torch.tensor(INPUTS, dtype=torch.get_default_dtype(), device=device)
    targets = torch.tensor(TARGETS, dtype=torch.get_default_dtype(), device=device)[:, None]
    max_seeds = min(spec.seeds, args.max_seeds or spec.seeds)
    max_steps = min(spec.steps, args.max_steps or spec.steps)
    log_data(log, "training", dict(device=str(device), initialization_device="cpu", dtype=spec.dtype, seeds=max_seeds,
                                   steps=max_steps, lr=spec.lr, loss=spec.loss, stop_loss=spec.stop_loss,
                                   grad_clip=spec.grad_clip, threshold=">0.5" if spec.strict_threshold else ">=0.5",
                                   domain_limit=spec.domain_limit, restore_best=spec.restore_best))
    for anchor_count in spec.anchor_counts or (None,):
        rows = []
        for seed in range(max_seeds):
            row = fit(torch, spec, inputs, targets, seed, max_steps, anchor_count)
            if anchor_count is not None:
                row["anchors"] = anchor_count
            log_data(log, "seed_result", row)
            rows.append(row)
        losses = [row["loss"] for row in rows if isinstance(row.get("loss"), (int, float))]
        log_data(log, "summary", dict(anchors=anchor_count, solved=sum(row.get("accuracy") == 1.0 for row in rows),
                                      seeds=len(rows), median_loss=statistics.median(losses) if losses else None))
    if spec.diagnostic_seed is not None:
        row = fit(torch, spec, inputs, targets, spec.diagnostic_seed, max_steps, None)
        log_data(log, "seed_parameter_replay", row)


def slice_init(mode):
    return lambda torch, seed, count: initialize_slice(torch, mode)


def vector_init(mode):
    return lambda torch, seed, count: initialize_vector(torch, mode)


def idw_init(learned_scale, own_generator=False):
    return lambda torch, seed, count: initialize_idw(torch, count or 3, seed, learned_scale, own_generator)


def hyperbolic_forward(gate, **options):
    return lambda torch, z, params: hyperbolic(torch, z, params, gate, **options)


COSH_PRODUCT = hyperbolic_forward("product")
ARTANH = hyperbolic_forward("artanh")
COTH_RESET = hyperbolic_forward("coth", logit_limit=50, coth_eps=1e-4)
COTH_LONG = hyperbolic_forward("coth", q_limit=8, logit_limit=50, coth_eps=1e-3)
COTH_QUICK = hyperbolic_forward("coth", q_limit=7, logit_limit=40, coth_eps=1e-3)


def hard_output(torch, z, p):
    return wiggle(torch, z, p, output_hard=True)


def controlled_gate(torch, z, p):
    return wiggle(torch, z, p, controlled=True)


def idw_reciprocal(torch, z, p):
    return idw(torch, z, p, reciprocal=True)


def idw_fixed_scale(torch, z, p):
    return idw(torch, z, p, vector_values=True)


EXPERIMENTS = (
    Experiment("cosh-tanh-long", "Cosh × tanh, initial Adam sweep", "f84df35e", "interrupted",
               run_training, Training(slice_init("cosh-tanh"), hyperbolic_forward("tanh", logit_limit=60),
                                      20, 10000, 0.01, stop_loss=1e-6, grad_clip=10,
                                      strict_threshold=True, restore_best=True), False),
    Experiment("cosh-tanh-analytic", "Cosh × tanh, hand-set parameters (two offsets)",
               "1810e215, df639b44", "completed", analytic_cases),
    Experiment("cosh-tanh", "Cosh × tanh, clipped Adam run", "6aa63bdc", "completed, 4/5 originally",
               run_training, Training(vector_init("cosh-tanh"), hyperbolic_forward("tanh", q_limit=8, logit_limit=30),
                                      5, 2500, 0.02, stop_loss=1e-5, grad_clip=5, strict_threshold=True)),
    Experiment("sinh-cosh-draft", "Sinh phase × cosh gate, early branch", "f404a5b9", "no archived output",
               run_training, Training(slice_init("sinh-cosh"), sinh_cosh, 20, 20000, 0.01,
                                      stop_loss=1e-5, grad_clip=1), False),
    Experiment("cosh-product-long", "Cosh × (sinh × cosh), initial float64 sweep", "e16806fe", "interrupted",
               run_training, Training(vector_init("cosh-product"), COSH_PRODUCT, 50, 20000, 0.01, "bce",
                                      stop_loss=1e-5, grad_clip=10, dtype="float64",
                                      strict_threshold=True, restore_best=True), False),
    Experiment("cosh-product", "Cosh × (sinh × cosh), float32 run and learned-parameter inspection",
               "1e066b6a, 90a02f1f", "completed, 8/10 originally",
               run_training, Training(vector_init("cosh-product"), COSH_PRODUCT, 10, 5000, 0.01, "bce",
                                      stop_loss=1e-4, grad_clip=5, strict_threshold=True, restore_best=True)),
    Experiment("coth-reset", "Cosh × coth, first reciprocal floor", "3a188588", "execution reset",
               run_training, Training(vector_init("coth-long"), COTH_RESET, 20, 10000, 0.01, "bce_logits",
                                      stop_loss=0.01, grad_clip=10, stop_on_correct=True, restore_best=True,
                                      flat_projection=True), False),
    Experiment("coth-long", "Cosh × coth, clipped phase sweep", "f1d5ddba", "interrupted",
               run_training, Training(vector_init("coth-long"), COTH_LONG, 20, 5000, 0.01, "bce_logits",
                                      grad_clip=5, restore_best=True, flat_projection=True), False),
    Experiment("coth-analytic", "Cosh × coth, hand-set parameters", "343815a1", "completed", analytic_cases),
    Experiment("coth", "Cosh × coth, quick clipped Adam run", "c00f85f8", "completed, 1/5 originally",
               run_training, Training(vector_init("coth"), COTH_QUICK, 5, 2000, 0.01, "bce_logits",
                                      grad_clip=5, flat_projection=True)),
    Experiment("artanh-search-reset", "Cosh × artanh, initial symmetric SciPy search",
               "34fa27c5", "execution reset", artanh_search, completed=False),
    Experiment("artanh-search", "Cosh × artanh, symmetric SciPy search and saved-vector check",
               "fd6451eb, bede3e4b", "completed, optimizer call reconstructed to match archived result", artanh_search),
    Experiment("artanh-long", "Cosh × artanh, initial long Adam sweep", "f6111fbd", "interrupted",
               run_training, Training(vector_init("artanh-long"), ARTANH, 20, 20000, 0.001, "bce_logits",
                                      domain_limit=0.999999, check_gradients=True, flat_projection=True), False),
    Experiment("artanh", "Cosh × artanh, Adam run and seed 0 parameter capture", "2061ad1e, 7a25ec70",
               "completed, 3/5 originally",
               run_training, Training(vector_init("artanh"), ARTANH, 5, 5000, 0.002, "bce_logits",
                                      domain_limit=0.999, diagnostic_seed=0, flat_projection=True)),
    Experiment("hard-sigmoid-output-long", "Wiggle with hard-sigmoid readout, initial Adam sweep",
               "23ddeafd", "interrupted",
               run_training, Training(slice_init("hard-output"), hard_output, 20, 6000, 0.1), False),
    Experiment("hard-sigmoid-output", "Wiggle with hard-sigmoid readout, shorter Adam run", "723562d3",
               "completed, 10/10 originally; reconstructed body matches all ten printed rows",
               run_training, Training(slice_init("hard-output"), hard_output, 10, 2500, 0.05)),
    Experiment("hard-sigmoid-gate", "Wiggle with hard-sigmoid gate and gate/parameter inspection",
               "83416569, 0a726fa2, d5bf6297", "completed, 10/10 originally",
               run_training, Training(slice_init("wiggle"), wiggle, 10, 5000, 0.05, stop_loss=1e-6)),
    Experiment("hard-sigmoid-controlled-long", "Hard-sigmoid gate with linear-region penalty, initial sweep",
               "60d366e1", "interrupted",
               run_training, Training(slice_init("controlled"), controlled_gate, 10, 8000, 0.03), False),
    Experiment("hard-sigmoid-controlled", "Hard-sigmoid gate with linear-region penalty", "a16022e9",
               "completed, 3/3 originally",
               run_training, Training(slice_init("controlled"), controlled_gate, 3, 2500, 0.03)),
    Experiment("idw-learned-scale-reset", "Three-anchor inverse-distance weighting, initial sweep",
               "1f1dd476", "execution reset",
               run_training, Training(idw_init(True, own_generator=True), idw_reciprocal, 20, 10000, 0.03,
                                      "bce_logits", stop_loss=1e-5, grad_clip=10, dtype="float64"), False),
    Experiment("idw-learned-scale", "Three-anchor inverse-distance weighting, learned output scale",
               "34b817e7", "completed, 10/10 originally",
               run_training, Training(idw_init(True), idw, 10, 6000, 0.02, "bce_logits",
                                      stop_loss=1e-5, grad_clip=10, dtype="float64")),
    Experiment("idw-anchor-sweep", "One to four inverse-distance anchors, fixed output scale",
               "2acb8112", "interrupted",
               run_training, Training(idw_init(False), idw, 20, 12000, 0.02, "bce_logits",
                                      stop_loss=1e-4, grad_clip=10, dtype="float64", anchor_counts=(1, 2, 3, 4)), False),
    Experiment("idw-fixed-scale", "Three-anchor inverse-distance weighting, fixed output scale",
               "ffb0f958", "completed, 5/5 originally",
               run_training, Training(idw_init(False), idw_fixed_scale, 5, 5000, 0.03, "bce_logits",
                                      stop_loss=1e-4, grad_clip=10, dtype="float64", strict_threshold=True)),
)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    registry = {experiment.name: experiment for experiment in EXPERIMENTS}
    parser.add_argument("--list", action="store_true", help="list experiment IDs and archive status")
    parser.add_argument("--experiment", action="append", metavar="NAME",
                        help="run a listed experiment (repeat this option to select more)")
    parser.add_argument("--include-attempts", action="store_true",
                        help="add interrupted, reset, and unconfirmed cells when running the default suite")
    parser.add_argument("--device", default="cpu", metavar="cpu|cuda[:INDEX]",
                        help="device for PyTorch experiments (default: cpu)")
    parser.add_argument("--threads", type=positive_int, default=1,
                        help="PyTorch CPU threads (default: 1)")
    parser.add_argument("--max-seeds", type=positive_int, help="cap the seed count per training configuration")
    parser.add_argument("--max-steps", type=positive_int, help="cap Adam steps per seed")
    parser.add_argument("--max-search-iterations", type=positive_int, help="cap SciPy search iterations")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"),
                        help="log destination (default: ./logs)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cpu|cuda(?::\d+)?", args.device):
        parser.error("--device must be cpu, cuda, or cuda:INDEX")
    if args.experiment:
        unknown = [name for name in args.experiment if name not in registry]
        if unknown:
            parser.error(f"unknown experiment {', '.join(unknown)}. Use --list to see available names.")
        selected = [registry[name] for name in dict.fromkeys(args.experiment)]
    else:
        selected = [experiment for experiment in EXPERIMENTS if experiment.completed or args.include_attempts]
    return args, selected


def main(argv=None):
    args, selected = parse_args(argv)
    if args.list:
        for experiment in EXPERIMENTS:
            print(f"{experiment.name:32} {experiment.description} ({experiment.history})")
        return 0

    logger, path = prepare_log(args.log_dir)
    logger.info("Log file %s", path)
    logger.info("Python %s on %s | requested device %s", platform.python_version(), platform.system(), args.device)
    log_data(logger, "xor", dict(inputs=INPUTS, targets=TARGETS))
    torch = None
    try:
        if any(experiment.training is not None for experiment in selected):
            try:
                import torch
            except ImportError:
                logger.error("PyTorch is required for training. Install torch in this Python environment.")
                return 2
            torch.set_num_threads(args.threads)
            if args.device.startswith("cuda"):
                index = torch.device(args.device).index
                if not torch.cuda.is_available() or (index is not None and index >= torch.cuda.device_count()):
                    logger.error("Requested device %s is unavailable in PyTorch %s.", args.device, torch.__version__)
                    return 2
                logger.info("CUDA device %s", torch.cuda.get_device_name(index))
            logger.info("PyTorch %s | CPU threads %d", torch.__version__, args.threads)
        failures = 0
        elapsed_start = time.perf_counter()
        for experiment in selected:
            start = time.perf_counter()
            logger.info("BEGIN %s | source cells %s | archive %s", experiment.name, experiment.cells, experiment.history)
            try:
                experiment.run(experiment, args, logger, torch)
            except Exception as error:
                failures += 1
                logger.error("FAILED %s after %.3fs | %s: %s", experiment.name, time.perf_counter() - start,
                             type(error).__name__, error)
            else:
                logger.info("END %s | %.3fs", experiment.name, time.perf_counter() - start)
        logger.info("Finished %d/%d experiments | %.3fs", len(selected) - failures, len(selected),
                    time.perf_counter() - elapsed_start)
        return int(failures > 0)
    except KeyboardInterrupt:
        logger.warning("Run interrupted. The log contains results from seeds already finished.")
        return 130
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    sys.exit(main())
