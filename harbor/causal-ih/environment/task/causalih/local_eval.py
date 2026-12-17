"""Local evaluation on the public development split, using the same protocol as the judge.

    python -m causalih.local_eval --model qwen3-8b --submission submission --split development \
        [--budgets 4,16] [--max-worlds 128] [--cases-cache dev_cases.qwen3-8b.jsonl.gz]

The first run freezes development cases for the model (clean p0 / p*), which takes a
few minutes, and caches them.  Later runs evaluate only the interventions.

It reports, per budget, the causal score S, the localization precision of the artifact's writes per variable
(``causalih.fidelity``) and the precision-gated S that the judge averages into the final score.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .codec import BUDGETS
from .data import load_worlds, read_jsonl, write_jsonl
from .evaluate import evaluate_artifact, freeze_cases, score_artifact
from .fidelity import act_fidelity_many, precision_cases, variable_precision
from .metrics import DEFAULT_CONFIG, gate_score
from .models import load_lock, load_model, make_builder, model_info
from .validate import ArtifactError, load_and_validate

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC = os.path.abspath(os.path.join(HERE, "..", "public"))
if not os.path.isdir(PUBLIC):
    PUBLIC = os.path.abspath(os.path.join(HERE, ".."))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--split", default="development")
    ap.add_argument("--data-dir", default=PUBLIC)
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--max-worlds", type=int, default=0)
    ap.add_argument("--cases-cache", default="")
    ap.add_argument("--bounds", default="")
    ap.add_argument("--no-clip", action="store_true", help="diagnostic: disable norm clipping")
    ap.add_argument("--precision-pairs", type=int, default=DEFAULT_CONFIG["precision_pairs"],
                    help="single-variable change pairs used for precision (0 = all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    info = model_info(load_lock(), args.model)
    builder = make_builder(info)
    wpath = os.path.join(args.data_dir, args.split, f"{args.split}.worlds.jsonl.gz")
    ppath = os.path.join(args.data_dir, args.split, f"pairs.{args.split}.jsonl.gz")
    worlds = load_worlds(wpath)
    model = load_model(info, args.device)
    shipped = os.path.join(args.data_dir, args.split, f"cases.{args.model}.{args.split}.jsonl.gz")
    cache = args.cases_cache or (shipped if os.path.exists(shipped) else
                                 os.path.join(os.path.dirname(os.path.abspath(args.submission)),
                                              f".cases.{args.model}.{args.split}.jsonl.gz"))
    if os.path.exists(cache):
        cases = read_jsonl(cache)
    else:
        pairs = read_jsonl(ppath)
        cases = freeze_cases(model, builder, worlds, pairs, args.device, DEFAULT_CONFIG)
        write_jsonl(cache, cases)
    if args.max_worlds:
        keep = set(sorted(worlds)[: args.max_worlds])
        cases = [c for c in cases if c["recipient"]["world_id"] in keep]
    bpath = args.bounds or os.path.join(args.data_dir, "bounds", f"{args.model}.json")
    bounds = None if args.no_clip else json.load(open(bpath))["bounds"]
    report = {}
    arts = {}
    for k in [int(x) for x in args.budgets.split(",")]:
        adir = os.path.join(args.submission, "artifacts", args.model, f"k{k}")
        try:
            manifest, tensors, rep = load_and_validate(adir, info, args.model, k)
        except ArtifactError as e:
            print(f"k={k}: INVALID: {e}")
            report[k] = {"error": str(e)}
            continue
        pI = evaluate_artifact(model, builder, worlds, cases, manifest, tensors, bounds, device=args.device)
        res = score_artifact(cases, pI)
        report[k] = res
        arts[str(k)] = (manifest, tensors)
        print(f"k={k}: S={res['S']:.4f}  F_single={res['F_single']:.3f}  F_joint={res['F_joint']:.3f}  "
              f"C={res['C']:.3f}  IIA_norm={res['diagnostics'].get('IIA_normative', float('nan')):.3f}")
        for cell, v in sorted(res["cells"].items()):
            print(f"    {cell:22s} F={v['F']:.3f} (n={v['n']})")
    if arts and bounds is not None:
        tau = float(DEFAULT_CONFIG["precision_tau"][args.model])
        summ = act_fidelity_many(model, builder, worlds, precision_cases(cases, args.precision_pairs), arts, bounds,
                                 device=args.device)
        print(f"precision gate: g_v = clip(p_v / {tau}, 0, 1)")
        for k, (manifest, tensors) in arts.items():
            prec = variable_precision(summ[k])
            report[int(k)].update(gate_score(report[int(k)], prec, tau))
            r = report[int(k)]
            print(f"k={k}: S_gated={r['S_gated']:.4f}  (S={r['S']:.4f})  precision all={prec['all']:.3f}  "
                  + "  ".join(f"{v}={prec[v]:.3f}/g={r['gates'][v]:.2f}" for v in ("H", "P_A", "P_B")))
        ks = [int(k) for k in arts]
        print(f"mean over budgets: S_gated={np.mean([report[k]['S_gated'] for k in ks]):.4f}  "
              f"S={np.mean([report[k]['S'] for k in ks]):.4f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
