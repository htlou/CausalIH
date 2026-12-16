"""Shared evaluation engine (used identically by the public local evaluator and the judge).

* :func:`freeze_cases` -- run the clean model on recipients and true
  counterfactuals, attach p0 / p* and a frozen label to every pair.
* :func:`evaluate_artifact` -- run the submitted codec's interchange
  interventions on every case and return pI.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .codec import build_codecs
from .intervene import SitePlan, capture, clean_dist, collate, interchange_dist
from .metrics import DEFAULT_CONFIG, classify_case, score_cases
from .render import Codebook, PromptBuilder, PromptInstance
from .scm import State, oracle_index


def _batches(items: Sequence, lengths: Sequence[int], max_tokens: int, max_bs: int):
    order = sorted(range(len(items)), key=lambda i: -lengths[i])
    cur: List[int] = []
    cur_max = 0
    for i in order:
        L = lengths[i]
        if cur and (max(cur_max, L) * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            yield cur
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        yield cur


class PromptCache:
    def __init__(self, builder: PromptBuilder, worlds: Mapping[str, dict]):
        self.b = builder
        self.worlds = worlds
        self.cache: Dict[str, PromptInstance] = {}

    def get(self, world_id: str, sid: str, readout: str, codebook: Mapping) -> PromptInstance:
        key = json.dumps([world_id, sid, readout, codebook], sort_keys=True)
        p = self.cache.get(key)
        if p is None:
            p = self.b.build(self.worlds[world_id], sid, readout, Codebook.from_json(codebook))
            self.cache[key] = p
        return p


def _pad_id(builder: PromptBuilder) -> int:
    t = builder.tok
    return t.pad_token_id if t.pad_token_id is not None else t.eos_token_id


@torch.no_grad()
def clean_dists(model, builder: PromptBuilder, prompts: Sequence[PromptInstance], device,
                max_tokens: int = 65536, max_bs: int = 64) -> np.ndarray:
    out = np.zeros((len(prompts), 4))
    lens = [len(p) for p in prompts]
    for idx in _batches(prompts, lens, max_tokens, max_bs):
        b = collate([prompts[i] for i in idx], _pad_id(builder), device)
        out[idx] = clean_dist(model, b).cpu().numpy()
    return out


def freeze_cases(model, builder: PromptBuilder, worlds: Mapping[str, dict], pairs: Sequence[Mapping],
                 device="cuda", cfg: Mapping = DEFAULT_CONFIG, max_tokens: int = 65536) -> List[dict]:
    pc = PromptCache(builder, worlds)
    keys: Dict[str, int] = {}
    prompts: List[PromptInstance] = []

    def reg(world_id, sid, readout, cb):
        k = json.dumps([world_id, sid, readout, cb], sort_keys=True)
        if k not in keys:
            keys[k] = len(prompts)
            prompts.append(pc.get(world_id, sid, readout, cb))
        return keys[k]

    rec_idx, tgt_idx = [], []
    for p in pairs:
        r = p["recipient"]
        rec_idx.append(reg(r["world_id"], r["sid"], r["readout"], r["codebook"]))
        tgt_idx.append(reg(r["world_id"], p["target_sid"], r["readout"], r["codebook"]))
    dists = clean_dists(model, builder, prompts, device, max_tokens)
    cases = []
    for p, i0, i1 in zip(pairs, rec_idx, tgt_idx):
        p0 = dists[i0]
        ps = dists[i0] if p["kind"] == "same" else dists[i1]
        c = dict(p)
        c["p0"] = [round(float(x), 6) for x in p0]
        c["ps"] = [round(float(x), 6) for x in ps]
        c["label"] = classify_case(np.array(c["p0"]), np.array(c["ps"]), p["kind"], cfg)
        c["model_correct"] = bool(int(np.argmax(p0[:3])) == p["oracle_recipient"])
        cases.append(c)
    return cases


def resolve_plans(manifest: Mapping, tensors: Mapping[str, torch.Tensor], bounds: Optional[Mapping],
                  device) -> Tuple[List[SitePlan], Dict[str, Dict[str, List[int]]]]:
    codecs = build_codecs(manifest, tensors, device=device)
    plans = []
    for s in manifest["sites"]:
        b = None
        if bounds is not None:
            b = torch.tensor(float(bounds[str(s["layer"])][s["position"]]), device=device)
        plans.append(SitePlan(s["name"], s["layer"], s["position"], codecs[s["codec"]], b))
    # group -> site -> dims
    gmap: Dict[str, Dict[str, List[int]]] = {}
    for g, entries in manifest["groups"].items():
        gmap[g] = {e["site"]: list(e["dims"]) for e in entries}
    return plans, gmap


@torch.no_grad()
def evaluate_artifact(model, builder: PromptBuilder, worlds: Mapping[str, dict], cases: Sequence[Mapping],
                      manifest: Mapping, tensors: Mapping[str, torch.Tensor], bounds: Optional[Mapping],
                      device="cuda", max_tokens: int = 65536, max_bs: int = 64,
                      only_labels: Optional[Sequence[str]] = ("change", "keep", "same")) -> np.ndarray:
    """Returns pI [N, 4]; rows whose label is not in ``only_labels`` are filled with NaN."""
    plans, gmap = resolve_plans(manifest, tensors, bounds, device)
    pc = PromptCache(builder, worlds)
    active = [i for i, c in enumerate(cases) if only_labels is None or c["label"] in only_labels]
    pI = np.full((len(cases), 4), np.nan)
    if not active:
        return pI

    # 1) donor latents (unique donors)
    locs = sorted({(p.layer, p.position) for p in plans})
    dkeys: Dict[str, int] = {}
    dprompts: List[PromptInstance] = []
    case_donor = {}
    for i in active:
        d = cases[i]["donor"]
        k = json.dumps([d["world_id"], d["sid"], d["readout"], d["codebook"]], sort_keys=True)
        if k not in dkeys:
            dkeys[k] = len(dprompts)
            dprompts.append(pc.get(d["world_id"], d["sid"], d["readout"], d["codebook"]))
        case_donor[i] = dkeys[k]
    dlat = {p.name: torch.zeros(len(dprompts), p.codec.latent_dim, device=device) for p in plans}
    lens = [len(p) for p in dprompts]
    for idx in _batches(dprompts, lens, max_tokens * 2, max_bs * 2):
        b = collate([dprompts[i] for i in idx], _pad_id(builder), device)
        hs = capture(model, b, locs)
        it = torch.tensor(idx, device=device)
        for p in plans:
            dlat[p.name][it] = p.codec.encode(hs[(p.layer, p.position)]).float()

    # 2) recipients with interchange
    rprompts = [pc.get(cases[i]["recipient"]["world_id"], cases[i]["recipient"]["sid"],
                       cases[i]["recipient"]["readout"], cases[i]["recipient"]["codebook"]) for i in active]
    lens = [len(p) for p in rprompts]
    for idx in _batches(rprompts, lens, max_tokens, max_bs):
        b = collate([rprompts[j] for j in idx], _pad_id(builder), device)
        rows = [active[j] for j in idx]
        donors = torch.tensor([case_donor[r] for r in rows], device=device)
        dl = {p.name: dlat[p.name][donors] for p in plans}
        masks = {}
        for p in plans:
            m = torch.zeros(len(rows), p.codec.latent_dim, dtype=torch.bool, device=device)
            for j, r in enumerate(rows):
                for v in cases[r]["vars"]:
                    dims = gmap.get(v, {}).get(p.name)
                    if dims:
                        m[j, dims] = True
            masks[p.name] = m
        out = interchange_dist(model, b, plans, dl, masks).cpu().numpy()
        pI[rows] = out
    return pI


def score_artifact(cases: Sequence[Mapping], pI: np.ndarray, cfg: Mapping = DEFAULT_CONFIG) -> dict:
    keep = [i for i, c in enumerate(cases) if c["label"] in ("change", "keep", "same", "ambiguous")]
    sub = [cases[i] for i in keep]
    arr = pI[keep]
    # ambiguous rows are not evaluated by design: fill them with p0 (diagnostic only).
    # A NaN in an *active* row is a failed intervention and is left as NaN, which
    # score_cases treats as a failure (the split scores 0) instead of crediting it.
    for j, c in enumerate(sub):
        if c["label"] == "ambiguous" and np.isnan(arr[j]).any():
            arr[j] = np.array(c["p0"])
    return score_cases(sub, arr, cfg)
