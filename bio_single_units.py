"""Scalar bio-inspired units for the activation benchmark.

The compartment, lateral mixing and soft spike equations come from
bio_inspired_neurons2.py, and the full BioMLP chain
(DendriticCompartmentLayer -> SparseEventLayer -> c_proj) comes from
WiggleGPT v1.1 / WiggleGPT-V1-OLD model_bio.py. The batch axis holds
independently fitted seeds.
"""
from __future__ import annotations

import math

COMPARTMENTS = 4
EVENT_THRESHOLD = 0.5
BIOMLP_THRESHOLD = 0.3
BIOMLP_SHARPNESS = 5.0
ARCHITECTURES = ("oscillating", "dendritic", "sparse", "hybrid", "biomlp_scalar", "biomlp_4ch")


def parameter_count(arch: str, input_dim: int) -> int:
    """Count scalar parameters with gradients enabled for a single seed."""
    if input_dim < 1:
        raise ValueError("input_dim must be positive")
    gate = input_dim * (input_dim + 1)
    compartment_size = math.ceil(input_dim / COMPARTMENTS)
    # Slots for fixed-zero padded inputs remain in the original affine maps.
    local = COMPARTMENTS * (compartment_size + 1)
    lateral = COMPARTMENTS**2
    soma = 2 * COMPARTMENTS + 1
    oscillation = 3  # frequency, phase and additive baseline
    dendritic = local + lateral + soma + oscillation

    def _biomlp_count(width: int) -> int:
        # DendriticCompartmentLayer (local compartments + lateral + soma -> width + osc)
        # -> SparseEventLayer (gate + transform + osc at width)
        # -> c_proj (width -> 1)
        soma_stage = width * (2 * COMPARTMENTS + 1) + oscillation * width
        sparse_stage = 2 * width * (width + 1) + oscillation * width
        c_proj = width + 1
        return local + lateral + soma_stage + sparse_stage + c_proj

    return {
        "oscillating": input_dim + 1 + oscillation,
        "dendritic": dendritic,
        "sparse": gate + input_dim + 1,
        "hybrid": gate + dendritic,
        "biomlp_scalar": _biomlp_count(1),
        "biomlp_4ch": _biomlp_count(COMPARTMENTS),
    }[arch]


def _pair_initializer(torch, seed, profile, input_dim):
    """The original Wiggle scalar projection initializer."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    draws = torch.rand(input_dim + 3, generator=generator, dtype=torch.float64, device="cpu")
    weights = (draws[:input_dim] - 0.5) * 0.30
    offset = 0.35 + 0.05 * draws[input_dim]
    omega = 0.8 + 0.4 * draws[input_dim + 1]
    phi = 0.025 + 0.05 * draws[input_dim + 2]
    if profile == "positive-wide":
        offset = offset + 1.5
    elif profile == "signed":
        weights = 4.0 * weights
        offset = offset - 0.375
        omega = 2.5 + draws[input_dim + 1]
        phi = 2.0 * draws[input_dim + 2] - 1.0
    elif profile != "unit":
        raise ValueError(f"Unknown initialisation profile: {profile}")
    return torch.cat((weights, torch.stack((offset, omega, phi, torch.zeros_like(offset)))))


class BioSingleUnit:
    """One scalar-output layer per seed, without a stacked readout."""

    def __init__(
        self, torch, arch, input_dim, seed_ids, device, dtype, initialization,
        *, pair_initializer=_pair_initializer,
    ):
        self.torch = torch
        self.arch = arch
        self.parameter_count = parameter_count(arch, input_dim)
        self.compartment_size = math.ceil(input_dim / COMPARTMENTS)
        self.pad_size = COMPARTMENTS * self.compartment_size - input_dim
        self.has_compartments = arch in ("dendritic", "hybrid", "biomlp_scalar", "biomlp_4ch")
        self.has_event_gate = arch in ("sparse", "hybrid")
        self.is_biomlp = arch in ("biomlp_scalar", "biomlp_4ch")
        self.biomlp_width = COMPARTMENTS if arch == "biomlp_4ch" else 1
        readout_dim = 2 * COMPARTMENTS if self.has_compartments else input_dim
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.params = {}

        def make_param(name, values):
            self.params[name] = values.to(device=device, dtype=dtype).detach().contiguous().requires_grad_(True)

        def draws(draw, shape, salt):
            rows = []
            for seed in seed_ids:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(20261116 + seed * 1009 + salt)
                rows.append(draw(shape, generator=generator, dtype=torch.float64, device="cpu"))
            return torch.stack(rows)

        if self.is_biomlp:
            # Full BioMLP (WiggleGPT v1.1 / V1-OLD model_bio.py):
            # DendriticCompartmentLayer(oscillating soma)
            # -> SparseEventLayer(own gate + own Linear transform + own OscillatingActivation)
            # -> c_proj scalar readout
            h = self.biomlp_width
            comp_bound = 1.0 / math.sqrt(self.compartment_size)
            cw = (2.0 * draws(torch.rand, (COMPARTMENTS, self.compartment_size), 71) - 1.0) * comp_bound
            cb = (2.0 * draws(torch.rand, (COMPARTMENTS,), 72) - 1.0) * comp_bound
            make_param("compartment_weight", cw)
            make_param("compartment_bias", cb)
            lateral = draws(torch.randn, (COMPARTMENTS, COMPARTMENTS), 73)
            identity = torch.eye(COMPARTMENTS, dtype=torch.float64, device="cpu")
            make_param("lateral", 0.5 * identity + 0.1 * lateral)

            soma_bound = 1.0 / math.sqrt(2 * COMPARTMENTS)
            sw = (2.0 * draws(torch.rand, (h, 2 * COMPARTMENTS), 81) - 1.0) * soma_bound
            sb = (2.0 * draws(torch.rand, (h,), 82) - 1.0) * soma_bound
            make_param("soma_weight", sw)
            make_param("soma_bias", sb)
            make_param("soma_omega", 1.0 + 0.1 * draws(torch.randn, (h,), 83))
            make_param("soma_phi", 0.1 * draws(torch.randn, (h,), 84))
            make_param("soma_baseline", torch.zeros((len(seed_ids), h), dtype=torch.float64))

            sp_bound = 1.0 / math.sqrt(h)
            gw = (2.0 * draws(torch.rand, (h, h), 101) - 1.0) * sp_bound
            gb = (2.0 * draws(torch.rand, (h,), 102) - 1.0) * sp_bound
            make_param("gate_weight", gw)
            make_param("gate_bias", gb)

            tw = (2.0 * draws(torch.rand, (h, h), 111) - 1.0) * sp_bound
            tb = (2.0 * draws(torch.rand, (h,), 112) - 1.0) * sp_bound
            make_param("transform_weight", tw)
            make_param("transform_bias", tb)
            make_param("sparse_omega", 1.0 + 0.1 * draws(torch.randn, (h,), 113))
            make_param("sparse_phi", 0.1 * draws(torch.randn, (h,), 114))
            make_param("sparse_baseline", torch.zeros((len(seed_ids), h), dtype=torch.float64))

            pw = (2.0 * draws(torch.rand, (h,), 121) - 1.0) * sp_bound
            pb = (2.0 * draws(torch.rand, (1,), 122) - 1.0) * sp_bound
            make_param("proj_weight", pw)
            make_param("proj_bias", pb)
            return

        # Native bio_inspired_neurons2.py initialisation: standard nn.Linear
        # U(-1/sqrt(in), +1/sqrt(in)) readout + OscillatingActivation
        # omega ~ N(1.0, 0.1), phi ~ N(0.0, 0.1), baseline = 0.
        readout_bound = 1.0 / math.sqrt(readout_dim)
        rw = (2.0 * draws(torch.rand, (readout_dim,), 81) - 1.0) * readout_bound
        rb = (2.0 * draws(torch.rand, (1,), 82) - 1.0) * readout_bound
        make_param("readout_weight", rw)
        make_param("readout_bias", rb)
        if arch != "sparse":
            make_param("omega", 1.0 + 0.1 * draws(torch.randn, (1,), 83))
            make_param("phi", 0.1 * draws(torch.randn, (1,), 84))
            make_param("baseline", torch.zeros((len(seed_ids), 1), dtype=torch.float64))

        if self.has_compartments:
            bound = 1.0 / math.sqrt(self.compartment_size)
            weights = draws(torch.rand, (COMPARTMENTS, self.compartment_size), 71)
            bias = draws(torch.rand, (COMPARTMENTS,), 72)
            make_param("compartment_weight", (2.0 * weights - 1.0) * bound)
            make_param("compartment_bias", (2.0 * bias - 1.0) * bound)
            lateral = draws(torch.randn, (COMPARTMENTS, COMPARTMENTS), 73)
            identity = torch.eye(COMPARTMENTS, dtype=torch.float64, device="cpu")
            make_param("lateral", 0.5 * identity + 0.1 * lateral)

        if self.has_event_gate:
            bound = 1.0 / math.sqrt(input_dim)
            weights = draws(torch.rand, (input_dim, input_dim), 101)
            bias = draws(torch.rand, (input_dim,), 102)
            make_param("gate_weight", (2.0 * weights - 1.0) * bound)
            make_param("gate_bias", (2.0 * bias - 1.0) * bound)

    def forward(self, x):
        """Score input rows as logits of shape [seeds, rows]."""
        torch = self.torch
        p = self.params
        if self.is_biomlp:
            x = torch.nn.functional.pad(x, (0, self.pad_size)) if self.pad_size else x
            x = x.unflatten(-1, (COMPARTMENTS, self.compartment_size))
            local = torch.tanh(torch.einsum("nck,sck->snc", x, p["compartment_weight"]) + p["compartment_bias"][:, None, :])
            lateral = torch.bmm(local, p["lateral"])
            integrated = torch.cat((local, lateral), dim=-1)
            z_soma = torch.einsum("sni,shi->snh", integrated, p["soma_weight"]) + p["soma_bias"][:, None, :]
            h_dend = (
                torch.sin(p["soma_omega"][:, None, :] * z_soma + p["soma_phi"][:, None, :]) * torch.tanh(z_soma)
                + p["soma_baseline"][:, None, :]
            )
            voltage = torch.sigmoid(
                torch.einsum("snh,soh->sno", h_dend, p["gate_weight"]) + p["gate_bias"][:, None, :]
            )
            spike = torch.sigmoid((voltage - BIOMLP_THRESHOLD) * BIOMLP_SHARPNESS)
            gated = h_dend * spike
            z_sparse = torch.einsum("snh,soh->sno", gated, p["transform_weight"]) + p["transform_bias"][:, None, :]
            h_sparse = (
                torch.sin(p["sparse_omega"][:, None, :] * z_sparse + p["sparse_phi"][:, None, :]) * torch.tanh(z_sparse)
                + p["sparse_baseline"][:, None, :]
            )
            return torch.einsum("snh,sh->sn", h_sparse, p["proj_weight"]) + p["proj_bias"]

        if self.has_event_gate:
            voltage = torch.sigmoid(torch.einsum("nd,sod->sno", x, p["gate_weight"]) + p["gate_bias"][:, None, :])
            spike = torch.sigmoid((voltage - EVENT_THRESHOLD) * 10.0)
            x = x * spike

        if self.has_compartments:
            x = torch.nn.functional.pad(x, (0, self.pad_size)) if self.pad_size else x
            x = x.unflatten(-1, (COMPARTMENTS, self.compartment_size))
            if self.has_event_gate:
                local = torch.einsum("snck,sck->snc", x, p["compartment_weight"])
            else:
                local = torch.einsum("nck,sck->snc", x, p["compartment_weight"])
            local = torch.tanh(local + p["compartment_bias"][:, None, :])
            lateral = torch.bmm(local, p["lateral"])
            x = torch.cat((local, lateral), dim=-1)

        if self.has_compartments or self.has_event_gate:
            z = torch.einsum("sni,si->sn", x, p["readout_weight"]) + p["readout_bias"]
        else:
            z = (x @ p["readout_weight"].T).T + p["readout_bias"]

        if self.arch == "sparse":
            return z
        return 2.0 * (torch.sin(p["omega"] * z + p["phi"]) * torch.tanh(z) + p["baseline"])
