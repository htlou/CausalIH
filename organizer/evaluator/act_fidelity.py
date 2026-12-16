"""Diagnostic (organizer-side; not part of the score): activation fidelity of an artifact's interventions.

For change pairs, compares the intervened state at each site, h~ = h_r + clip(D(z~) - D(z_r)), with the
state the model actually has there on the true counterfactual prompt, h* (the recipient world with the
swapped variable set to the donor's value, same readout and codebook):

    rel   = ||h~ - h*|| / ||h_r - h*||    (< 1: moves toward the natural counterfactual; >= 1: does not)
    cos   = cos(h~ - h_r, h* - h_r)
    gain  = ||h~ - h_r|| / ||h* - h_r||

High behavioural fidelity with rel >= 1 and cos ~ 0 indicates an off-manifold ("dormant pathway") intervention:
the codec reaches the counterfactual output through a route the clean model does not use.
For multi-site artifacts each site is evaluated against clean recipient states (upstream sites ignored).

Localization precision (pooled over pairs, with delta = h~ - h_r and nat = h* - h_r):

    precision = sum <delta, nat> / sum ||delta||^2   (1: writes exactly the natural change along its own write;
                                                       0: the natural change has no component along the write)
    coverage  = sum <delta, nat> / sum ||nat||^2     (diagnostic: share of the natural change reproduced)

Precision is budget-fair (a k=4 codec is not asked to reproduce all of nat, only to write what the model itself
would change along the direction it writes) and any off-manifold energy enlarges the denominator. It is pooled per
site, per variable and over the whole artifact ("_artifact", all sites and pairs; sites that write more weigh more).

    python -m organizer.evaluator.act_fidelity --model qwen3-8b --artifact DIR/artifacts/qwen3-8b/k16 --budget 16 \
        --cases build/cases/cases.qwen3-8b.development.jsonl.gz --worlds build/data/development.worlds.jsonl.gz \
        --bounds build/bounds_v2/qwen3-8b.json --max-cases 1200
    # many submissions / budgets with one model load:
    python -m organizer.evaluator.act_fidelity --model qwen3-8b --submissions das=DIR1 llm=DIR2 --budgets 4,16,64,256 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch

from causalih.data import load_worlds, read_jsonl
from causalih.fidelity import act_fidelity_many  # noqa: F401  (re-exported; the metric lives in causalih/fidelity.py)
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.validate import load_and_validate


def act_fidelity(model, builder, worlds, cases, manifest, tensors, bounds, device="cuda", chunk=24):
    return act_fidelity_many(model, builder, worlds, cases, {"a": (manifest, tensors)}, bounds, device, chunk)["a"]


def _print(res, prefix=""):
    for k in sorted(res):
        r = res[k]
        extra = "".join(f" {m}={r[m]['median']:.3f}" for m in ("rel", "cos", "gain") if m in r)
        print(f"{prefix}{k:28s} n={r['n']:5d}{extra} precision={r.get('precision', float('nan')):.3f} "
              f"coverage={r.get('coverage', float('nan')):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact", default="", help="directory with manifest.json + features.safetensors")
    ap.add_argument("--budget", type=int, default=0, help="budget of --artifact")
    ap.add_argument("--submissions", nargs="*", default=[], help="LABEL=SUBMISSION_DIR (uses artifacts/<model>/k<K>)")
    ap.add_argument("--budgets", default="4,16,64,256", help="budgets for --submissions")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--bounds", required=True)
    ap.add_argument("--max-cases", type=int, default=1200)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    info = model_info(load_lock(), args.model)
    arts = {}
    if args.artifact:
        arts["artifact"] = load_and_validate(args.artifact, info, expected_model=args.model,
                                             expected_budget=args.budget)[:2]
    for spec in args.submissions:
        lab, root = spec.split("=", 1)
        for k in (int(x) for x in args.budgets.split(",")):
            d = os.path.join(root, "artifacts", args.model, f"k{k}")
            if os.path.exists(os.path.join(d, "manifest.json")):
                arts[f"{lab}/k{k}"] = load_and_validate(d, info, expected_model=args.model, expected_budget=k)[:2]
    if not arts:
        ap.error("nothing to evaluate: give --artifact or --submissions")
    cases = [c for c in read_jsonl(args.cases) if c["label"] == "change" and len(c["vars"]) == 1]
    random.Random(0).shuffle(cases)
    cases = cases[: args.max_cases]
    worlds = load_worlds(args.worlds)
    bounds = json.load(open(args.bounds))["bounds"]
    model = load_model(info, args.device)
    res = act_fidelity_many(model, make_builder(info), worlds, cases, arts, bounds, device=args.device)
    if list(res) == ["artifact"]:
        res = res["artifact"]
        _print(res)
    else:
        for lab in res:
            _print(res[lab], prefix=f"{lab:24s} ")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
