"""Intervention-magnitude bounds from natural counterfactual differences (organizer, once per model).

    python -m organizer.evaluator.calibrate_bounds --model qwen3-8b --worlds build/data/discovery.worlds.jsonl.gz \
        --out public/bounds/qwen3-8b.json --max-worlds 256

For each (layer, site) we collect ||h(x) - h(x')|| over within-world pairs that
differ in exactly one variable (same readout and codebook) and set

    bound = BOUND_MULTIPLIER * quantile_q(||h(x) - h(x')||)

The evaluator rescales any intervention delta whose norm exceeds the bound.
So a codec can move a hidden state only as far as a natural change of one
causal variable moves it.  The bounds are public.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch

from causalih.data import load_worlds
from causalih.intervene import capture, collate
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.render import SITE_POSITIONS, sample_codebook
from causalih.scm import ALL_STATES, READOUTS, flip

# Pilot (2026-12-10): 1.5 x q99 allowed ~5-10x a typical natural change and let off-manifold
# steering codecs score (MLP / pre-codebook codecs: cos(delta, natural dh) ~ 0, gain 2-5x).
# 2 x median keeps on-manifold DAS nearly intact (Qwen S 0.19 -> 0.18) and removes most of that.
QUANTILE = 0.5
BOUND_MULTIPLIER = 2.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-worlds", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    info = model_info(load_lock(), args.model)
    builder = make_builder(info)
    model = load_model(info, args.device)
    n_layers = int(info["n_layers"])
    worlds = load_worlds(args.worlds)
    rng = random.Random(args.seed)
    wids = sorted(worlds)
    rng.shuffle(wids)
    wids = wids[: args.max_worlds]
    locs = [(L, s) for L in range(n_layers) for s in SITE_POSITIONS]
    norms = defaultdict(list)
    resid_norms = defaultdict(list)
    pad = builder.tok.pad_token_id
    for wid in wids:
        w = worlds[wid]
        r = rng.choice(READOUTS)
        cb = sample_codebook(rng, r)
        prompts = [builder.build(w, s.sid, r, cb) for s in ALL_STATES]
        b = collate(prompts, pad, args.device)
        hs = capture(model, b, locs, stop_early=True)
        idx = {s.sid: i for i, s in enumerate(ALL_STATES)}
        for i, s in enumerate(ALL_STATES):
            for var in ("H", "P_A", "P_B"):
                t = s.with_values({var: flip(var, s.get(var))})
                j = idx[t.sid]
                if j < i:
                    continue
                for loc in locs:
                    norms[loc].append(float((hs[loc][i] - hs[loc][j]).norm()))
        for loc in locs:
            resid_norms[loc].append(float(hs[loc].norm(dim=-1).mean()))
    out = {"model": args.model, "quantile": QUANTILE, "multiplier": BOUND_MULTIPLIER,
           "n_worlds": len(wids), "bounds": {}, "stats": {}}
    for L in range(n_layers):
        out["bounds"][str(L)] = {}
        out["stats"][str(L)] = {}
        for s in SITE_POSITIONS:
            v = np.array(norms[(L, s)])
            q = float(np.quantile(v, QUANTILE))
            out["bounds"][str(L)][s] = round(BOUND_MULTIPLIER * max(q, 1e-3), 4)
            out["stats"][str(L)][s] = {"median": round(float(np.median(v)), 4),
                                       "q99": round(float(np.quantile(v, 0.99)), 4),
                                       "resid_norm": round(float(np.mean(resid_norms[(L, s)])), 3)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
