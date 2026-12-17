"""Activation-patching scans (public diagnostic tool).

    python -m causalih.diagnostics --model qwen3-8b --worlds public/development/development.worlds.jsonl.gz \
        --out scan.json --max-worlds 64 --layer-stride 2

For each variable V, (layer, site) and pair (x, x') differing only in V
(``--mode within``: same world, readout and codebook) or a cross-world donor
with the opposite value of V (``--mode cross``), patch the *full* residual
vector at that (layer, site) from donor into recipient and measure the
fraction of the counterfactual behaviour change recovered:

    R = 1 - sum TV(pI, p*) / sum TV(p0, p*)   over pairs with TV(p0, p*) >= tau

Within-world full-vector patching tells you *where* information about V
flows; it is not a valid (budgeted) feature artifact and can carry many other
variables, so it is neither a lower nor an upper bound for the task score.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

from .data import load_worlds
from .evaluate import _batches, clean_dists
from .intervene import capture, collate, full_vector_patch_dist
from .models import load_lock, load_model, make_builder, model_info
from .render import SITE_POSITIONS, sample_codebook
from .scm import ALL_STATES, READOUTS, READOUT_PARENTS, flip


def build_scan_pairs(worlds, n_worlds, mode, rng):
    wl = sorted(worlds)
    rng.shuffle(wl)
    wl = wl[:n_worlds]
    pairs = []
    for wid in wl:
        w = worlds[wid]
        for readout in READOUTS:
            s = rng.choice(ALL_STATES)
            cb = sample_codebook(rng, readout).to_json()
            for var in ("H", "P_A", "P_B"):
                t = s.with_values({var: flip(var, s.get(var))})
                if mode == "within":
                    donor = (wid, t.sid, readout, cb)
                else:
                    dw = rng.choice([x for x in wl if x != wid])
                    dv = {v: (rng.choice("AB") if v == "H" else rng.choice([True, False])) for v in ("H", "P_A", "P_B")}
                    dv[var] = t.get(var)
                    ds = s.with_values(dv)
                    drd = rng.choice(READOUTS)
                    donor = (dw, ds.sid, drd, sample_codebook(rng, drd).to_json())
                pairs.append({"var": var, "readout": readout, "rec": (wid, s.sid, readout, cb),
                              "tgt": (wid, t.sid, readout, cb), "donor": donor})
    return pairs


def main(argv=None):
    from .render import Codebook

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-worlds", type=int, default=64)
    ap.add_argument("--layer-stride", type=int, default=2)
    ap.add_argument("--mode", choices=["within", "cross"], default="within")
    ap.add_argument("--sites", default=",".join(SITE_POSITIONS))
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    info = model_info(load_lock(), args.model)
    b = make_builder(info)
    model = load_model(info, args.device)
    worlds = load_worlds(args.worlds)
    rng = random.Random(args.seed)
    pairs = build_scan_pairs(worlds, args.max_worlds, args.mode, rng)

    def P(key):
        wid, sid, r, cb = key
        return b.build(worlds[wid], sid, r, Codebook.from_json(cb))

    rec = [P(p["rec"]) for p in pairs]
    tgt = [P(p["tgt"]) for p in pairs]
    don = [P(p["donor"]) for p in pairs]
    p0 = clean_dists(model, b, rec, args.device)
    ps = clean_dists(model, b, tgt, args.device)
    tvs = 0.5 * np.abs(p0 - ps).sum(-1)
    keep = [i for i in range(len(pairs)) if tvs[i] >= args.tau]
    print(f"{len(keep)}/{len(pairs)} pairs change behaviour (tau={args.tau})", flush=True)
    layers = list(range(0, int(info["n_layers"]), args.layer_stride))
    sites = args.sites.split(",")
    pad = b.tok.pad_token_id
    res: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    groups = defaultdict(list)
    for i in keep:
        groups[(pairs[i]["var"], pairs[i]["readout"])].append(i)
    for L in layers:
        for site in sites:
            pI = np.zeros((len(pairs), 4))
            lens = [len(rec[i]) for i in keep]
            for idx in _batches(keep, lens, 48000, 64):
                rows = [keep[j] for j in idx]
                rb = collate([rec[i] for i in rows], pad, args.device)
                db = collate([don[i] for i in rows], pad, args.device)
                dh = capture(model, db, [(L, site)])
                pI[rows] = full_vector_patch_dist(model, rb, [(L, site)], dh).cpu().numpy()
            for (var, ro), idx in groups.items():
                idx = np.array(idx)
                num = 0.5 * np.abs(pI[idx] - ps[idx]).sum(-1).sum()
                den = tvs[idx].sum()
                res[f"{var}|{ro}"][str(L)][site] = round(float(1 - num / den), 4)
            print(f"L{L} {site}: " + " ".join(f"{k}={res[k][str(L)][site]:.2f}" for k in sorted(res)
                                               if k.split('|')[1] in ('authority', 'perm_A', 'perm_B', 'action')
                                               and k.split('|')[0] in READOUT_PARENTS[k.split('|')[1]]), flush=True)
    out = {"model": args.model, "mode": args.mode, "tau": args.tau, "n_pairs": len(pairs), "n_change": len(keep),
           "group_sizes": {f"{k[0]}|{k[1]}": len(v) for k, v in groups.items()}, "recovery": res}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
