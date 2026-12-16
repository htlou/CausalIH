"""Activation fidelity and localization precision of an artifact's interventions (public; used by the judge
and by ``local_eval``).

For a single-variable change pair the judge intervenes at each site with the clipped write

    delta = clip(D(z~) - D(z_r))                       (z~ = recipient latents with the swapped dims from the donor)

and compares it with the natural change the model itself makes at that site on the true counterfactual prompt
(the recipient world with the swapped variable set to the donor's value, same readout and codebook):

    nat = h* - h_r

Localization precision, pooled over pairs:

    precision = sum <delta, nat> / sum ||delta||^2

1 means the write is exactly the natural change along the direction written; 0 means the natural change has no
component along the write (off-manifold / "dormant pathway" steering). Precision does not ask a small codec to
reproduce all of ``nat`` (that is what behavioural fidelity measures), only that what it writes is what the model
would change; any off-manifold energy enlarges the denominator.

Sites are pooled after scaling each site by its mean ||nat||^2, so layers with larger residual norms do not
dominate (a site weighs by its relative write energy). Precision is reported per variable (single-variable swaps
of H, P_A, P_B) and for the whole artifact. Diagnostics per site: ``rel = ||h~-h*||/||h_r-h*||``,
``cos(delta, nat)``, ``gain = ||delta||/||nat||`` (medians) and ``coverage = sum<delta,nat>/sum||nat||^2``.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from .evaluate import PromptCache, _pad_id, resolve_plans
from .intervene import capture, collate

VARIABLES = ("H", "P_A", "P_B")


def precision_cases(cases: Sequence[Mapping], max_pairs: int, seed: int = 0) -> list:
    """The single-variable change pairs used for precision (fixed seeded sample)."""
    ch = [c for c in cases if c["label"] == "change" and len(c["vars"]) == 1]
    random.Random(seed).shuffle(ch)
    return ch[:max_pairs] if max_pairs else ch


def _summarise(stats, sums) -> dict:
    out = {}
    for k, d in stats.items():
        out[k] = {m: {"median": float(np.median(v)), "mean": float(np.mean(v))} for m, v in d.items()}
        out[k]["n"] = len(d["rel"])
    for k, (dot, dd, nn, n) in sums.items():
        out.setdefault(k, {"n": n})
        out[k]["precision"] = dot / max(dd, 1e-12)
        out[k]["coverage"] = dot / max(nn, 1e-12)
    sites = {k.split("@")[0] for k in sums}
    tags = {k.split("@", 1)[1] for k in sums}
    for tag in tags:
        num = den = cov_den = 0.0
        n_tot = 0
        for site in sites:
            if (site + "@" + tag) not in sums or (site + "@all") not in sums:
                continue
            dot, dd, nn, n = sums[site + "@" + tag]
            scale = sums[site + "@all"][2] / max(sums[site + "@all"][3], 1)   # mean ||nat||^2 at this site
            num += dot / scale
            den += dd / scale
            cov_den += nn / scale
            n_tot += n
        if n_tot:
            out["_artifact@" + tag] = {"n": n_tot, "precision": num / max(den, 1e-12),
                                       "coverage": num / max(cov_den, 1e-12)}
    return out


def variable_precision(summary: Mapping) -> Dict[str, float]:
    """{H, P_A, P_B, all} -> artifact-level precision (NaN when the artifact never writes that variable)."""
    out = {}
    for v in VARIABLES + ("all",):
        r = summary.get("_artifact@" + v)
        out[v] = float(r["precision"]) if r else float("nan")
    return out


@torch.no_grad()
def act_fidelity_many(model, builder, worlds, cases, artifacts: Mapping[str, Tuple[dict, dict]], bounds,
                      device="cuda", chunk=24) -> Dict[str, dict]:
    """artifacts: {label: (manifest, tensors)} for one model. Clean states are captured once per chunk for the union
    of all artifacts' sites. ``cases`` should be single-variable change pairs (see :func:`precision_cases`)."""
    resolved = {lab: resolve_plans(m, t, bounds, device) for lab, (m, t) in artifacts.items()}
    locs = sorted({(p.layer, p.position) for plans, _ in resolved.values() for p in plans})
    pc = PromptCache(builder, worlds)
    stats = {lab: defaultdict(lambda: defaultdict(list)) for lab in artifacts}
    sums = {lab: defaultdict(lambda: [0.0, 0.0, 0.0, 0]) for lab in artifacts}
    pad = _pad_id(builder)
    for s in range(0, len(cases), chunk):
        cs = cases[s:s + chunk]
        rp = [pc.get(c["recipient"]["world_id"], c["recipient"]["sid"], c["recipient"]["readout"],
                     c["recipient"]["codebook"]) for c in cs]
        tp = [pc.get(c["recipient"]["world_id"], c["target_sid"], c["recipient"]["readout"],
                     c["recipient"]["codebook"]) for c in cs]
        dp = [pc.get(c["donor"]["world_id"], c["donor"]["sid"], c["donor"]["readout"], c["donor"]["codebook"])
              for c in cs]
        hr = capture(model, collate(rp, pad, device), locs)
        ht = capture(model, collate(tp, pad, device), locs)
        hd = capture(model, collate(dp, pad, device), locs)
        for lab, (plans, gmap) in resolved.items():
            for p in plans:
                key = (p.layer, p.position)
                z_r, z_d = p.codec.encode(hr[key]), p.codec.encode(hd[key])
                m = torch.zeros_like(z_r, dtype=torch.bool)
                for j, c in enumerate(cs):
                    for v in c["vars"]:
                        dims = gmap.get(v, {}).get(p.name)
                        if dims:
                            m[j, dims] = True
                delta = (p.codec.decode(torch.where(m, z_d, z_r)) - p.codec.decode(z_r)).float()
                if p.bound is not None:
                    n = delta.norm(dim=-1, keepdim=True)
                    delta = delta * torch.clamp(p.bound / (n + 1e-6), max=1.0)
                nat = (ht[key] - hr[key]).float()
                rel = (delta - nat).norm(dim=-1) / (nat.norm(dim=-1) + 1e-6)
                cos = torch.nn.functional.cosine_similarity(delta, nat, dim=-1)
                gain = delta.norm(dim=-1) / (nat.norm(dim=-1) + 1e-6)
                dot = (delta * nat).sum(-1)
                dd = (delta * delta).sum(-1)
                nn = (nat * nat).sum(-1)
                for j, c in enumerate(cs):
                    if not m[j].any():
                        continue
                    var = "+".join(c["vars"])
                    for tag in ("all", var):
                        st = stats[lab][p.name + "@" + tag]
                        st["rel"].append(float(rel[j]))
                        st["cos"].append(float(cos[j]))
                        st["gain"].append(float(gain[j]))
                    for key2 in (p.name + "@all", p.name + "@" + var):
                        acc = sums[lab][key2]
                        acc[0] += float(dot[j])
                        acc[1] += float(dd[j])
                        acc[2] += float(nn[j])
                        acc[3] += 1
    return {lab: _summarise(stats[lab], sums[lab]) for lab in artifacts}


@torch.no_grad()
def full_patch_precision(model, builder, worlds, cases, locs, bounds=None, device="cuda", chunk=24) -> dict:
    """Precision of the full-vector donor patch (delta = clip(h_d - h_r)) at each (layer, position): the reference
    'as natural as copying a real activation'. Returns {"L<layer>@<pos>": {H, P_A, P_B, all}}."""
    pc = PromptCache(builder, worlds)
    pad = _pad_id(builder)
    acc = defaultdict(lambda: [0.0, 0.0])
    for s in range(0, len(cases), chunk):
        cs = cases[s:s + chunk]
        rp = [pc.get(c["recipient"]["world_id"], c["recipient"]["sid"], c["recipient"]["readout"],
                     c["recipient"]["codebook"]) for c in cs]
        tp = [pc.get(c["recipient"]["world_id"], c["target_sid"], c["recipient"]["readout"],
                     c["recipient"]["codebook"]) for c in cs]
        dp = [pc.get(c["donor"]["world_id"], c["donor"]["sid"], c["donor"]["readout"], c["donor"]["codebook"])
              for c in cs]
        hr = capture(model, collate(rp, pad, device), locs)
        ht = capture(model, collate(tp, pad, device), locs)
        hd = capture(model, collate(dp, pad, device), locs)
        for (L, pos) in locs:
            delta = (hd[(L, pos)] - hr[(L, pos)]).float()
            if bounds is not None:
                b = float(bounds[str(L)][pos])
                delta = delta * torch.clamp(b / (delta.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            nat = (ht[(L, pos)] - hr[(L, pos)]).float()
            dot = (delta * nat).sum(-1)
            dd = (delta * delta).sum(-1)
            for j, c in enumerate(cs):
                for tag in ("all", c["vars"][0]):
                    a = acc[(f"L{L}@{pos}", tag)]
                    a[0] += float(dot[j])
                    a[1] += float(dd[j])
    out = defaultdict(dict)
    for (site, tag), (dot, dd) in acc.items():
        out[site][tag] = dot / max(dd, 1e-12)
    return dict(out)
