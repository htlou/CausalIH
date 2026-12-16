"""Declarative feature codecs.

A submission is *data*: a JSON manifest plus a safetensors file.  The manifest
describes, for each intervention site, an encoder ``E: R^d -> R^k`` and decoder
``D: R^k -> R^d`` as a short list of whitelisted operations whose parameters
are named tensors.  Nothing in a submission is executed as code.

Interchange (performed by the evaluator, never by the submission)::

    z_r = E(h_r);  z_d = E(h_d)
    z~  = z_r with the dims of the swapped variable group(s) replaced by z_d
    h~  = h_r + clip(D(z~) - D(z_r))

so an intervention that does not change the latent leaves the hidden state
exactly unchanged.

Operations (``"op"`` field) -- each maps a width ``w_in`` to ``w_out``:

=============  =======================================================  ===============
op             fields                                                   params
=============  =======================================================  ===============
linear         weight [out,in], bias [out] (optional)                   counted
act            fn in ACTIVATIONS                                        --
topk           k (keep the k largest entries, zero the rest)            --
jumprelu       threshold [w]  (x * (x > threshold))                     counted
layernorm      eps, weight [w] (opt), bias [w] (opt)                    counted
rmsnorm        eps, weight [w] (opt)                                    counted
scale          weight [w], bias [w] (opt)   (elementwise affine)        counted
add            bias [w]                                                 counted
residual       body: list of ops mapping w -> w;  x + body(x)           body's
glu            gate: linear-op, up: linear-op, fn;  act(gate x) * up x  counted
=============  =======================================================  ===============
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Set, Tuple

import torch
import torch.nn.functional as F

SCHEMA_VERSION = "causalih-codec/1"
ACTIVATIONS = ("identity", "relu", "gelu", "tanh", "sigmoid", "silu", "softplus", "leaky_relu")
OPS = ("linear", "act", "topk", "jumprelu", "layernorm", "rmsnorm", "scale", "add", "residual", "glu")
MAX_OPS_PER_NETWORK = 32
MAX_NESTING = 2
MAX_WIDTH = 16384
GROUP_NAMES = ("H", "P_A", "P_B", "context")
VARIABLE_GROUPS = ("H", "P_A", "P_B")
BUDGETS = (4, 16, 64, 256)
MAX_SITES = 4
PARAM_MULTIPLIER = 8


class CodecError(ValueError):
    pass


def das_reference_params(d: int, k: int) -> int:
    """Parameter count of a single-site DAS export with k features (enc + dec + biases)."""
    return 2 * d * k + d + k


def param_limit(d: int, budget: int) -> int:
    return PARAM_MULTIPLIER * das_reference_params(d, budget)


# ---------------------------------------------------------------------------
# static analysis
# ---------------------------------------------------------------------------

def _req(op: Mapping, key: str):
    if key not in op:
        raise CodecError(f"op {op.get('op')!r} missing field {key!r}")
    return op[key]


def _shape(tensors: Mapping[str, Tuple[int, ...]], name, where: str) -> Tuple[int, ...]:
    if not isinstance(name, str):
        raise CodecError(f"{where}: tensor reference must be a string")
    if name not in tensors:
        raise CodecError(f"{where}: unknown tensor {name!r}")
    return tuple(tensors[name])


def analyse_network(ops: List[Mapping], w_in: int, shapes: Mapping[str, Tuple[int, ...]],
                    used: Set[str], depth: int = 0, where: str = "net") -> Tuple[int, int]:
    """Propagate widths through an op list. Returns (w_out, n_ops). Records used tensors."""
    if not isinstance(ops, list) or not ops:
        raise CodecError(f"{where}: op list must be a non-empty list")
    if depth > MAX_NESTING:
        raise CodecError(f"{where}: nesting deeper than {MAX_NESTING}")
    if len(ops) > MAX_OPS_PER_NETWORK:
        raise CodecError(f"{where}: {len(ops)} ops > {MAX_OPS_PER_NETWORK}")
    w = w_in
    n = 0
    for i, op in enumerate(ops):
        loc = f"{where}[{i}]"
        if not isinstance(op, dict):
            raise CodecError(f"{loc}: op must be an object")
        kind = op.get("op")
        if kind not in OPS:
            raise CodecError(f"{loc}: op {kind!r} not allowed")
        n += 1
        allowed_keys = {"op"}
        if kind == "linear":
            allowed_keys |= {"weight", "bias"}
            ws = _shape(shapes, _req(op, "weight"), loc)
            if len(ws) != 2 or ws[1] != w:
                raise CodecError(f"{loc}: weight shape {ws} incompatible with input width {w}")
            used.add(op["weight"])
            if op.get("bias") is not None:
                bs = _shape(shapes, op["bias"], loc)
                if bs != (ws[0],):
                    raise CodecError(f"{loc}: bias shape {bs} != ({ws[0]},)")
                used.add(op["bias"])
            w = ws[0]
        elif kind == "act":
            allowed_keys |= {"fn"}
            if _req(op, "fn") not in ACTIVATIONS:
                raise CodecError(f"{loc}: activation {op['fn']!r} not allowed")
        elif kind == "topk":
            allowed_keys |= {"k"}
            k = _req(op, "k")
            if not isinstance(k, int) or isinstance(k, bool) or not (1 <= k <= w):
                raise CodecError(f"{loc}: topk k must be an int in [1, {w}]")
        elif kind == "jumprelu":
            allowed_keys |= {"threshold"}
            ts = _shape(shapes, _req(op, "threshold"), loc)
            if ts != (w,):
                raise CodecError(f"{loc}: threshold shape {ts} != ({w},)")
            used.add(op["threshold"])
        elif kind in ("layernorm", "rmsnorm"):
            allowed_keys |= {"eps", "weight", "bias"} if kind == "layernorm" else {"eps", "weight"}
            eps = op.get("eps", 1e-5)
            if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not (1e-12 <= eps <= 1.0):
                raise CodecError(f"{loc}: eps out of range")
            for key in ("weight", "bias"):
                if key in allowed_keys and op.get(key) is not None:
                    s = _shape(shapes, op[key], loc)
                    if s != (w,):
                        raise CodecError(f"{loc}: {key} shape {s} != ({w},)")
                    used.add(op[key])
        elif kind == "scale":
            allowed_keys |= {"weight", "bias"}
            s = _shape(shapes, _req(op, "weight"), loc)
            if s != (w,):
                raise CodecError(f"{loc}: weight shape {s} != ({w},)")
            used.add(op["weight"])
            if op.get("bias") is not None:
                s = _shape(shapes, op["bias"], loc)
                if s != (w,):
                    raise CodecError(f"{loc}: bias shape {s} != ({w},)")
                used.add(op["bias"])
        elif kind == "add":
            allowed_keys |= {"bias"}
            s = _shape(shapes, _req(op, "bias"), loc)
            if s != (w,):
                raise CodecError(f"{loc}: bias shape {s} != ({w},)")
            used.add(op["bias"])
        elif kind == "residual":
            allowed_keys |= {"body"}
            w2, m = analyse_network(_req(op, "body"), w, shapes, used, depth + 1, loc + ".body")
            if w2 != w:
                raise CodecError(f"{loc}: residual body must preserve width ({w} -> {w2})")
            n += m
        elif kind == "glu":
            allowed_keys |= {"gate", "up", "fn"}
            if _req(op, "fn") not in ACTIVATIONS:
                raise CodecError(f"{loc}: activation {op['fn']!r} not allowed")
            outs = []
            for key in ("gate", "up"):
                sub = _req(op, key)
                if not isinstance(sub, dict) or sub.get("op") != "linear":
                    raise CodecError(f"{loc}.{key}: must be a linear op")
                w2, m = analyse_network([sub], w, shapes, used, depth + 1, f"{loc}.{key}")
                outs.append(w2)
                n += m
            if outs[0] != outs[1]:
                raise CodecError(f"{loc}: gate/up widths differ")
            w = outs[0]
        extra = set(op) - allowed_keys
        if extra:
            raise CodecError(f"{loc}: unknown fields {sorted(extra)}")
        if not (1 <= w <= MAX_WIDTH):
            raise CodecError(f"{loc}: width {w} outside [1, {MAX_WIDTH}]")
        if n > MAX_OPS_PER_NETWORK:
            raise CodecError(f"{where}: {n} ops > {MAX_OPS_PER_NETWORK}")
    return w, n


# ---------------------------------------------------------------------------
# execution (pure function of manifest + tensors)
# ---------------------------------------------------------------------------

def _act(fn: str, x: torch.Tensor) -> torch.Tensor:
    if fn == "identity":
        return x
    if fn == "relu":
        return F.relu(x)
    if fn == "gelu":
        return F.gelu(x)
    if fn == "tanh":
        return torch.tanh(x)
    if fn == "sigmoid":
        return torch.sigmoid(x)
    if fn == "silu":
        return F.silu(x)
    if fn == "softplus":
        return F.softplus(x)
    if fn == "leaky_relu":
        return F.leaky_relu(x, 0.01)
    raise CodecError(fn)


def run_network(ops: List[Mapping], x: torch.Tensor, T: Mapping[str, torch.Tensor]) -> torch.Tensor:
    for op in ops:
        kind = op["op"]
        if kind == "linear":
            x = F.linear(x, T[op["weight"]], T[op["bias"]] if op.get("bias") is not None else None)
        elif kind == "act":
            x = _act(op["fn"], x)
        elif kind == "topk":
            k = op["k"]
            vals, idx = torch.topk(x, k, dim=-1)
            x = torch.zeros_like(x).scatter(-1, idx, vals)
        elif kind == "jumprelu":
            th = T[op["threshold"]]
            x = x * (x > th).to(x.dtype)
        elif kind == "layernorm":
            w = T[op["weight"]] if op.get("weight") is not None else None
            b = T[op["bias"]] if op.get("bias") is not None else None
            x = F.layer_norm(x, (x.shape[-1],), w, b, op.get("eps", 1e-5))
        elif kind == "rmsnorm":
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + op.get("eps", 1e-5))
            if op.get("weight") is not None:
                x = x * T[op["weight"]]
        elif kind == "scale":
            x = x * T[op["weight"]]
            if op.get("bias") is not None:
                x = x + T[op["bias"]]
        elif kind == "add":
            x = x + T[op["bias"]]
        elif kind == "residual":
            x = x + run_network(op["body"], x, T)
        elif kind == "glu":
            g = run_network([op["gate"]], x, T)
            u = run_network([op["up"]], x, T)
            x = _act(op["fn"], g) * u
        else:  # pragma: no cover - validated earlier
            raise CodecError(kind)
    return x


class Codec:
    """Encoder/decoder pair for one site (tensors on a device, float32)."""

    def __init__(self, spec: Mapping, tensors: Mapping[str, torch.Tensor]):
        self.spec = spec
        self.T = tensors
        self.latent_dim = int(spec["latent_dim"])
        self.input_dim = int(spec["input_dim"])

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return run_network(self.spec["encoder"], h, self.T)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if "decoder_blocks" in self.spec:
            out = None
            for blk in self.spec["decoder_blocks"]:
                idx = blk["dims"]
                y = run_network(blk["ops"], z[..., idx], self.T)
                out = y if out is None else out + y
            return out
        return run_network(self.spec["decoder"], z, self.T)


def decoder_is_separable(spec: Mapping) -> bool:
    """True if D(z) is a sum of functions of disjoint latent blocks (so a swap of one
    group cannot interact with any other group's latents)."""
    if "decoder_blocks" in spec:
        return True
    dec = spec.get("decoder", [])
    return len(dec) == 1 and isinstance(dec[0], dict) and dec[0].get("op") == "linear"


def analyse_decoder(spec: Mapping, d: int, shapes, used, where: str) -> int:
    """Validate the decoder (joint list or separable blocks); returns its output width."""
    k = int(spec["latent_dim"])
    if "decoder_blocks" in spec:
        blocks = spec["decoder_blocks"]
        if not isinstance(blocks, list) or not blocks:
            raise CodecError(f"{where}: decoder_blocks must be a non-empty list")
        seen = []
        for i, blk in enumerate(blocks):
            if not isinstance(blk, dict) or set(blk) != {"dims", "ops"}:
                raise CodecError(f"{where}[{i}]: a decoder block needs exactly dims, ops")
            dims = blk["dims"]
            if (not isinstance(dims, list) or not dims
                    or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < k for x in dims)):
                raise CodecError(f"{where}[{i}]: dims must be a non-empty list of ints in [0, {k})")
            seen.extend(dims)
            w, _ = analyse_network(blk["ops"], len(dims), shapes, used, where=f"{where}[{i}]")
            if w != d:
                raise CodecError(f"{where}[{i}]: block decoder outputs {w}, model width is {d}")
        if sorted(seen) != list(range(k)):
            raise CodecError(f"{where}: decoder blocks must partition latent dims 0..{k - 1}")
        if len(blocks) > 64:
            raise CodecError(f"{where}: at most 64 decoder blocks")
        return d
    w, _ = analyse_network(spec["decoder"], k, shapes, used, where=where)
    return w


def build_codecs(manifest: Mapping, tensors: Mapping[str, torch.Tensor], device="cpu",
                 dtype=torch.float32) -> Dict[str, Codec]:
    T = {k: v.to(device=device, dtype=dtype) for k, v in tensors.items()}
    return {name: Codec(spec, T) for name, spec in manifest["codecs"].items()}


def count_params(manifest: Mapping, shapes: Mapping[str, Tuple[int, ...]]) -> int:
    used: Set[str] = set()
    for spec in manifest["codecs"].values():
        analyse_network(spec["encoder"], int(spec["input_dim"]), shapes, used, where="enc")
        analyse_decoder(spec, int(spec["input_dim"]), shapes, used, where="dec")
    return int(sum(math.prod(shapes[n]) for n in used))


def total_latent_dims(manifest: Mapping) -> int:
    return int(sum(int(manifest["codecs"][s["codec"]]["latent_dim"]) for s in manifest["sites"]))
