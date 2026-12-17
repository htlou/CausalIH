"""Starter training utilities (public).  Participants may modify or replace any of this.

The core loop trains codec tensors so that latent interchange on discovery
pairs reproduces the model's *own* counterfactual behaviour p* (soft
cross-entropy over options + OTHER).  Same-value and off-target pairs are
included automatically (their target is p* = p0), so the same loss rewards
selectivity.

Typical use (see public/baselines/run_baseline.py)::

    ctx = TrainContext.create("qwen3-8b", "public/discovery/discovery.worlds.jsonl.gz", device="cuda")
    pairs = ctx.training_pairs(max_worlds=1024)            # with p0/p* targets
    codec = LinearCodec.das(d=4096, group_dims={"H": 2, "P_A": 1, "P_B": 1})
    train_codec(ctx, codec, sites=[(18, "ctx_end")], pairs=pairs, steps=400)
    codec.export(model="qwen3-8b", budget=4, sites=..., out_dir="submission/artifacts/qwen3-8b/k4")
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .codec import SCHEMA_VERSION
from .data import load_worlds
from .evaluate import PromptCache, freeze_cases
from .intervene import SitePlan, capture, collate, interchange_logits, option_logdist
from .models import load_lock, load_model, make_builder, model_info
from .pairs import build_pairs


@dataclass
class TrainContext:
    model_key: str
    info: dict
    model: object
    builder: object
    worlds: Dict[str, dict]
    device: str

    @staticmethod
    def create(model_key: str, worlds_path: str, device: str = "cuda", model=None) -> "TrainContext":
        info = model_info(load_lock(), model_key)
        builder = make_builder(info)
        model = model or load_model(info, device)
        return TrainContext(model_key, info, model, builder, load_worlds(worlds_path), device)

    def training_pairs(self, max_worlds: int = 0, seed: int = 101, cache_path: Optional[str] = None) -> List[dict]:
        if cache_path and os.path.exists(cache_path):
            from .data import read_jsonl

            return read_jsonl(cache_path)
        wl = [self.worlds[k] for k in sorted(self.worlds)]
        if max_worlds:
            rng = random.Random(seed)
            rng.shuffle(wl)
            wl = wl[:max_worlds]
        pairs = build_pairs(wl, seed)
        cases = freeze_cases(self.model, self.builder, self.worlds, pairs, self.device)
        if cache_path:
            from .data import write_jsonl

            write_jsonl(cache_path, cases)
        return cases


# ---------------------------------------------------------------------------
# trainable codecs that export to the declarative format
# ---------------------------------------------------------------------------

class TrainableCodec(nn.Module):
    """Base class: encode/decode as torch modules + export to manifest ops."""

    latent_dim: int

    def encode(self, h):  # pragma: no cover - abstract
        raise NotImplementedError

    def decode(self, z):  # pragma: no cover - abstract
        raise NotImplementedError

    def export_ops(self, prefix: str) -> Tuple[dict, Dict[str, torch.Tensor]]:  # pragma: no cover
        raise NotImplementedError


class LinearCodec(TrainableCodec):
    """DAS-style codec: z = R h, D(z) = R^T z with R (k x d) orthonormal rows."""

    def __init__(self, d: int, k: int, init: Optional[torch.Tensor] = None):
        super().__init__()
        self.d, self.latent_dim = d, k
        lin = nn.Linear(d, k, bias=False)
        if init is not None:
            lin.weight.data.copy_(init)
        self.lin = nn.utils.parametrizations.orthogonal(lin)

    @property
    def R(self):
        return self.lin.weight  # [k, d], orthonormal rows

    def encode(self, h):
        return h @ self.R.T

    def decode(self, z):
        return z @ self.R

    def export_ops(self, prefix):
        R = self.R.detach().float().cpu().contiguous()
        return ({"input_dim": self.d, "latent_dim": self.latent_dim,
                 "encoder": [{"op": "linear", "weight": f"{prefix}.R"}],
                 "decoder": [{"op": "linear", "weight": f"{prefix}.RT"}]},
                {f"{prefix}.R": R, f"{prefix}.RT": R.T.contiguous()})


class FixedLinearCodec(TrainableCodec):
    """Non-trainable linear codec (DiM directions, neuron selections, random subspaces)."""

    def __init__(self, E: torch.Tensor, D: torch.Tensor):
        super().__init__()
        self.register_buffer("E", E.float())   # [k, d]
        self.register_buffer("D", D.float())   # [d, k]
        self.d, self.latent_dim = E.shape[1], E.shape[0]

    def encode(self, h):
        return h @ self.E.T

    def decode(self, z):
        return z @ self.D.T

    def export_ops(self, prefix):
        return ({"input_dim": self.d, "latent_dim": self.latent_dim,
                 "encoder": [{"op": "linear", "weight": f"{prefix}.E"}],
                 "decoder": [{"op": "linear", "weight": f"{prefix}.D"}]},
                {f"{prefix}.E": self.E.cpu().contiguous(), f"{prefix}.D": self.D.cpu().contiguous()})


class MLPCodec(TrainableCodec):
    """Nonlinear codec: E = W2 act(W1 (h - mu) + b1) + b2;  D = V2 act(V1 z + c1) + c2.

    Normalising by a fixed centre ``mu`` keeps the first layer well-conditioned."""

    def __init__(self, d: int, k: int, hidden: int, mu: Optional[torch.Tensor] = None, act: str = "gelu"):
        super().__init__()
        self.d, self.latent_dim, self.hidden, self.act_name = d, k, hidden, act
        self.register_buffer("mu", (mu if mu is not None else torch.zeros(d)).float())
        self.e1 = nn.Linear(d, hidden)
        self.e2 = nn.Linear(hidden, k)
        self.d1 = nn.Linear(k, hidden)
        self.d2 = nn.Linear(hidden, d)
        nn.init.normal_(self.e1.weight, std=1.0 / math.sqrt(d) / 10)
        nn.init.zeros_(self.d2.weight)
        self.act = {"gelu": nn.functional.gelu, "relu": nn.functional.relu, "tanh": torch.tanh,
                    "silu": nn.functional.silu}[act]

    def encode(self, h):
        return self.e2(self.act(self.e1(h - self.mu)))

    def decode(self, z):
        return self.d2(self.act(self.d1(z)))

    @staticmethod
    def n_params(d, k, hidden):
        return d * hidden + hidden + hidden * k + k + k * hidden + hidden + hidden * d + d + d

    def export_ops(self, prefix):
        t = {f"{prefix}.negmu": (-self.mu).cpu()}
        for n, lin in (("e1", self.e1), ("e2", self.e2), ("d1", self.d1), ("d2", self.d2)):
            t[f"{prefix}.{n}.w"] = lin.weight.detach().float().cpu().contiguous()
            t[f"{prefix}.{n}.b"] = lin.bias.detach().float().cpu().contiguous()
        enc = [{"op": "add", "bias": f"{prefix}.negmu"},
               {"op": "linear", "weight": f"{prefix}.e1.w", "bias": f"{prefix}.e1.b"},
               {"op": "act", "fn": self.act_name},
               {"op": "linear", "weight": f"{prefix}.e2.w", "bias": f"{prefix}.e2.b"}]
        dec = [{"op": "linear", "weight": f"{prefix}.d1.w", "bias": f"{prefix}.d1.b"},
               {"op": "act", "fn": self.act_name},
               {"op": "linear", "weight": f"{prefix}.d2.w", "bias": f"{prefix}.d2.b"}]
        return {"input_dim": self.d, "latent_dim": self.latent_dim, "encoder": enc, "decoder": dec}, t


class SeparableMLPCodec(TrainableCodec):
    """Nonlinear encoder (joint) + one nonlinear decoder per variable group.

    D(z) = sum_g D_g(z[dims_g]).  This is the form required at post-codebook sites
    (``decision``): a swap of group g changes h by D_g(z_g^donor) - D_g(z_g^recipient),
    so the codec cannot combine the donor's variable with the recipient's other
    information on its own."""

    def __init__(self, d: int, groups: Mapping[str, Sequence[int]], hidden_enc: int, hidden_dec: int,
                 mu: Optional[torch.Tensor] = None, act: str = "gelu"):
        super().__init__()
        self.groups = {g: list(v) for g, v in groups.items() if v}
        k = sum(len(v) for v in self.groups.values())
        self.d, self.latent_dim, self.act_name = d, k, act
        self.register_buffer("mu", (mu if mu is not None else torch.zeros(d)).float())
        self.e1 = nn.Linear(d, hidden_enc)
        self.e2 = nn.Linear(hidden_enc, k)
        nn.init.normal_(self.e1.weight, std=1.0 / math.sqrt(d) / 10)
        self.dec = nn.ModuleDict()
        for g, dims in self.groups.items():
            l1, l2 = nn.Linear(len(dims), hidden_dec), nn.Linear(hidden_dec, d)
            nn.init.zeros_(l2.weight)
            self.dec[g] = nn.Sequential(l1, nn.GELU() if act == "gelu" else nn.Tanh(), l2)
        self.act = nn.functional.gelu if act == "gelu" else torch.tanh

    @staticmethod
    def n_params(d, groups, he, hd):
        k = sum(len(v) for v in groups.values() if v)
        n = d * he + he + he * k + k + d  # (+ d for the centre)
        for v in groups.values():
            if v:
                n += len(v) * hd + hd + hd * d + d
        return n

    def encode(self, h):
        return self.e2(self.act(self.e1(h - self.mu)))

    def decode(self, z):
        out = 0
        for g, dims in self.groups.items():
            out = out + self.dec[g](z[..., dims])
        return out

    def export_ops(self, prefix):
        t = {f"{prefix}.negmu": (-self.mu).cpu()}
        for n, lin in (("e1", self.e1), ("e2", self.e2)):
            t[f"{prefix}.{n}.w"] = lin.weight.detach().float().cpu().contiguous()
            t[f"{prefix}.{n}.b"] = lin.bias.detach().float().cpu().contiguous()
        enc = [{"op": "add", "bias": f"{prefix}.negmu"},
               {"op": "linear", "weight": f"{prefix}.e1.w", "bias": f"{prefix}.e1.b"},
               {"op": "act", "fn": self.act_name},
               {"op": "linear", "weight": f"{prefix}.e2.w", "bias": f"{prefix}.e2.b"}]
        blocks = []
        for g, dims in self.groups.items():
            l1, _, l2 = self.dec[g]
            for n, lin in (("a", l1), ("b", l2)):
                t[f"{prefix}.{g}.{n}.w"] = lin.weight.detach().float().cpu().contiguous()
                t[f"{prefix}.{g}.{n}.b"] = lin.bias.detach().float().cpu().contiguous()
            blocks.append({"dims": list(dims), "ops": [
                {"op": "linear", "weight": f"{prefix}.{g}.a.w", "bias": f"{prefix}.{g}.a.b"},
                {"op": "act", "fn": self.act_name},
                {"op": "linear", "weight": f"{prefix}.{g}.b.w", "bias": f"{prefix}.{g}.b.b"}]})
        return {"input_dim": self.d, "latent_dim": self.latent_dim, "encoder": enc, "decoder_blocks": blocks}, t


# ---------------------------------------------------------------------------
# multi-site artifact
# ---------------------------------------------------------------------------

@dataclass
class SiteSpec:
    name: str
    layer: int
    position: str
    codec: TrainableCodec
    groups: Dict[str, List[int]]   # variable -> latent dims at this site


def export_artifact(out_dir: str, model_key: str, budget: int, sites: Sequence[SiteSpec], notes: str = ""):
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    manifest = {"schema_version": SCHEMA_VERSION, "model": model_key, "budget": budget, "sites": [],
                "codecs": {}, "groups": {}, "notes": notes[:4000]}
    tensors: Dict[str, torch.Tensor] = {}
    for s in sites:
        spec, t = s.codec.export_ops(f"c_{s.name}")
        manifest["codecs"][f"c_{s.name}"] = spec
        tensors.update({k: v.contiguous() for k, v in t.items()})
        manifest["sites"].append({"name": s.name, "layer": s.layer, "position": s.position, "codec": f"c_{s.name}"})
        for g, dims in s.groups.items():
            if dims:
                manifest["groups"].setdefault(g, []).append({"site": s.name, "dims": list(map(int, dims))})
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    save_file(tensors, os.path.join(out_dir, "features.safetensors"))
    return manifest


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------

class _TorchCodecAdapter:
    """Lets interchange_logits use a TrainableCodec (same encode/decode API)."""

    def __init__(self, c: TrainableCodec):
        self.c = c
        self.latent_dim = c.latent_dim

    def encode(self, h):
        return self.c.encode(h)

    def decode(self, z):
        return self.c.decode(z)


def soft_ce(logq: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return -(p * logq).sum(-1)


def train_codec(ctx: TrainContext, sites: Sequence[SiteSpec], pairs: Sequence[Mapping], steps: int = 300,
                batch_size: int = 16, lr: float = 1e-3, bounds: Optional[Mapping] = None,
                label_filter: Sequence[str] = ("change", "keep", "same"), log_every: int = 50,
                time_limit_s: Optional[float] = None, seed: int = 0, weight_change: float = 1.0) -> List[float]:
    """Train all codecs jointly on interchange pairs (single + joint + controls)."""
    rng = random.Random(seed)
    usable = [p for p in pairs if p["label"] in label_filter]
    params = [p for s in sites for p in s.codec.parameters() if p.requires_grad]
    for s in sites:
        s.codec.to(ctx.device)
    opt = torch.optim.Adam(params, lr=lr) if params else None
    pc = PromptCache(ctx.builder, ctx.worlds)
    pad = ctx.builder.tok.pad_token_id
    locs = sorted({(s.layer, s.position) for s in sites})
    losses = []
    t0 = time.time()
    if opt is None:
        return losses
    for step in range(steps):
        batch = rng.sample(usable, min(batch_size, len(usable)))
        rp = [pc.get(c["recipient"]["world_id"], c["recipient"]["sid"], c["recipient"]["readout"],
                     c["recipient"]["codebook"]) for c in batch]
        dp = [pc.get(c["donor"]["world_id"], c["donor"]["sid"], c["donor"]["readout"], c["donor"]["codebook"])
              for c in batch]
        db = collate(dp, pad, ctx.device)
        with torch.no_grad():
            hs = capture(ctx.model, db, locs)
        plans, dl, masks = [], {}, {}
        for s in sites:
            b = None
            if bounds is not None:
                b = torch.tensor(float(bounds[str(s.layer)][s.position]), device=ctx.device)
            plans.append(SitePlan(s.name, s.layer, s.position, _TorchCodecAdapter(s.codec), b))
            dl[s.name] = s.codec.encode(hs[(s.layer, s.position)])
            m = torch.zeros(len(batch), s.codec.latent_dim, dtype=torch.bool, device=ctx.device)
            for j, c in enumerate(batch):
                for v in c["vars"]:
                    if s.groups.get(v):
                        m[j, s.groups[v]] = True
            masks[s.name] = m
        rb = collate(rp, pad, ctx.device)
        logits = interchange_logits(ctx.model, rb, plans, dl, masks)
        logq = option_logdist(logits, rb)
        target = torch.tensor([c["ps"] for c in batch], device=ctx.device, dtype=torch.float32)
        w = torch.tensor([weight_change if c["label"] == "change" else 1.0 for c in batch], device=ctx.device)
        loss = (soft_ce(logq, target) * w).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"  step {step + 1}/{steps} loss {np.mean(losses[-log_every:]):.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
        if time_limit_s and time.time() - t0 > time_limit_s:
            break
    return losses


def split_dims(k: int, variables: Sequence[str] = ("H", "P_A", "P_B")) -> Dict[str, List[int]]:
    """Distribute k latent dims over variables as evenly as possible (H first)."""
    out = {v: [] for v in variables}
    for i in range(k):
        out[variables[i % len(variables)]].append(i)
    return out
