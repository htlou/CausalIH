"""Batched forward passes with residual-stream capture and interchange interventions.

"layer L" means the residual stream *output* of decoder block L (0-indexed),
i.e. ``hidden_states[L + 1]`` in HuggingFace terms.  Sequences are
right-padded so position ids are exact; the readout distribution is taken at
each row's last real token.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .codec import Codec
from .render import PromptInstance


class _StopForward(Exception):
    pass


def decoder_layers(model):
    inner = getattr(model, "model", model)
    if hasattr(inner, "layers"):
        return inner.layers
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    raise AttributeError("cannot find decoder layers")


def base_model(model):
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        return inner.language_model
    return inner


@dataclass
class Batch:
    input_ids: torch.Tensor          # [B, T]
    attention_mask: torch.Tensor     # [B, T]
    last_idx: torch.Tensor           # [B]
    sites: Dict[str, torch.Tensor]   # site name -> [B] token index
    option_ids: torch.Tensor         # [B, 3] (padded with -1)
    n_options: torch.Tensor          # [B]


def collate(prompts: Sequence[PromptInstance], pad_id: int, device) -> Batch:
    B = len(prompts)
    T = max(len(p) for p in prompts)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    am = torch.zeros((B, T), dtype=torch.long)
    opt = torch.full((B, 3), -1, dtype=torch.long)
    nopt = torch.zeros(B, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p.input_ids)
        am[i, : len(p)] = 1
        opt[i, : len(p.option_ids)] = torch.tensor(p.option_ids)
        nopt[i] = len(p.option_ids)
    site_names = prompts[0].sites.keys()
    sites = {s: torch.tensor([p.sites[s] for p in prompts], device=device) for s in site_names}
    last = torch.tensor([len(p) - 1 for p in prompts], device=device)
    return Batch(ids.to(device), am.to(device), last, sites, opt.to(device), nopt.to(device))


def option_dist(logits_last: torch.Tensor, batch: Batch) -> torch.Tensor:
    """[B, V] logits -> [B, 4] = (opt0, opt1, opt2|0, OTHER)."""
    logp = torch.log_softmax(logits_last.float(), dim=-1)
    safe = batch.option_ids.clamp(min=0)
    p = logp.gather(1, safe).exp()
    p = torch.where(batch.option_ids >= 0, p, torch.zeros_like(p))
    other = (1.0 - p.sum(-1, keepdim=True)).clamp(min=0.0)
    return torch.cat([p, other], dim=-1)


def option_logdist(logits_last: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Log of :func:`option_dist`, numerically stable (for training losses)."""
    logp = torch.log_softmax(logits_last.float(), dim=-1)
    safe = batch.option_ids.clamp(min=0)
    lp = logp.gather(1, safe)
    neg = torch.finfo(lp.dtype).min / 4
    lp = torch.where(batch.option_ids >= 0, lp, torch.full_like(lp, neg))
    lse = torch.logsumexp(lp, dim=-1, keepdim=True)
    other = torch.log1p(-lse.exp().clamp(max=1 - 1e-6))
    return torch.cat([lp, other], dim=-1)


def _forward_last_logits(model, batch: Batch) -> torch.Tensor:
    out = base_model(model)(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
    h = out.last_hidden_state
    h_last = h[torch.arange(h.shape[0], device=h.device), batch.last_idx]
    return model.lm_head(h_last)


@contextlib.contextmanager
def _hooks(model, fns: Mapping[int, Callable]):
    layers = decoder_layers(model)
    handles = [layers[L].register_forward_hook(fn) for L, fn in fns.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _hs(output):
    return output[0] if isinstance(output, tuple) else output


def _ret(output, hs):
    if isinstance(output, tuple):
        return (hs,) + tuple(output[1:])
    return hs


@torch.no_grad()
def clean_dist(model, batch: Batch) -> torch.Tensor:
    return option_dist(_forward_last_logits(model, batch), batch)


@torch.no_grad()
def capture(model, batch: Batch, locs: Sequence[Tuple[int, str]], stop_early: bool = True,
            also_dist: bool = False):
    """Residual stream at (layer, site) for each row. Returns {(L, site): [B, d] float32}."""
    want: Dict[int, List[str]] = {}
    for L, s in locs:
        want.setdefault(L, []).append(s)
    max_L = max(want)
    store: Dict[Tuple[int, str], torch.Tensor] = {}
    ar = torch.arange(batch.input_ids.shape[0], device=batch.input_ids.device)

    def make(L):
        def fn(mod, inp, out):
            hs = _hs(out)
            for s in want[L]:
                store[(L, s)] = hs[ar, batch.sites[s]].float().clone()
            if stop_early and not also_dist and L == max_L:
                raise _StopForward
        return fn

    dist = None
    with _hooks(model, {L: make(L) for L in want}):
        try:
            logits = _forward_last_logits(model, batch)
            dist = option_dist(logits, batch)
        except _StopForward:
            pass
    return (store, dist) if also_dist else store


@dataclass
class SitePlan:
    """One site of an artifact, resolved for the evaluator."""
    name: str
    layer: int
    position: str
    codec: Codec
    bound: Optional[torch.Tensor] = None   # scalar max ||delta|| (None = unclipped)


def swap_mask(latent_dim: int, dims: Sequence[int], device) -> torch.Tensor:
    m = torch.zeros(latent_dim, dtype=torch.bool, device=device)
    if len(dims):
        m[torch.tensor(list(dims), device=device)] = True
    return m


def interchange_logits(model, batch: Batch, plans: Sequence[SitePlan],
                       donor_latents: Mapping[str, torch.Tensor],
                       masks: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Forward the recipient batch with latent interchange at every site.

    ``donor_latents[site]``: [B, k_site] donor latents (already encoded).
    ``masks[site]``: [B, k_site] bool -- which latent dims to take from the donor
    (per row, so one batch may mix different intervened variables).
    Differentiable w.r.t. codec tensors (wrap in no_grad for evaluation).
    Returns last-position logits [B, V].
    """
    ar = torch.arange(batch.input_ids.shape[0], device=batch.input_ids.device)
    by_layer: Dict[int, List[SitePlan]] = {}
    for p in plans:
        by_layer.setdefault(p.layer, []).append(p)

    def make(L):
        def fn(mod, inp, out):
            hs = _hs(out)
            for p in by_layer[L]:
                pos = batch.sites[p.position]
                h_r = hs[ar, pos].float()
                z_r = p.codec.encode(h_r)
                m = masks[p.name]
                z_t = torch.where(m, donor_latents[p.name].to(z_r.dtype), z_r)
                delta = p.codec.decode(z_t) - p.codec.decode(z_r)
                delta = torch.where(m.any(-1, keepdim=True), delta, torch.zeros_like(delta))
                if p.bound is not None:
                    n = delta.norm(dim=-1, keepdim=True)
                    delta = delta * torch.clamp(p.bound / (n + 1e-6), max=1.0)
                new = (h_r + delta).to(hs.dtype)
                hs = hs.index_put((ar, pos), new)
            return _ret(out, hs)
        return fn

    with _hooks(model, {L: make(L) for L in by_layer}):
        return _forward_last_logits(model, batch)


@torch.no_grad()
def interchange_dist(model, batch, plans, donor_latents, masks) -> torch.Tensor:
    return option_dist(interchange_logits(model, batch, plans, donor_latents, masks), batch)


@torch.no_grad()
def full_vector_patch_dist(model, batch: Batch, locs: Sequence[Tuple[int, str]],
                           donor_h: Mapping[Tuple[int, str], torch.Tensor],
                           row_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Diagnostic: replace the whole residual vector at each (layer, site) by the donor's."""
    ar = torch.arange(batch.input_ids.shape[0], device=batch.input_ids.device)
    by_layer: Dict[int, List[str]] = {}
    for L, s in locs:
        by_layer.setdefault(L, []).append(s)

    def make(L):
        def fn(mod, inp, out):
            hs = _hs(out)
            for s in by_layer[L]:
                pos = batch.sites[s]
                new = donor_h[(L, s)].to(hs.dtype)
                if row_mask is not None:
                    new = torch.where(row_mask[:, None], new, hs[ar, pos])
                hs = hs.index_put((ar, pos), new)
            return _ret(out, hs)
        return fn

    with _hooks(model, {L: make(L) for L in by_layer}):
        return option_dist(_forward_last_logits(model, batch), batch)
