"""Calibrate the precision gate: precision of the full-vector donor patch, delta = clip(h_d - h_r), per layer at the
decision site (and optionally other positions), on development single-variable change pairs.

    python -m organizer.evaluator.calibrate_precision --model qwen3-8b --layers 18,21,23,24,25,27 \
        --positions decision --out build/precision/p_full.qwen3-8b.json
"""
from __future__ import annotations

import argparse
import json

from causalih.data import load_worlds, read_jsonl
from causalih.fidelity import full_patch_precision, precision_cases
from causalih.models import load_lock, load_model, make_builder, model_info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--positions", default="decision")
    ap.add_argument("--cases", default="")
    ap.add_argument("--worlds", default="build/data/development.worlds.jsonl.gz")
    ap.add_argument("--bounds", default="")
    ap.add_argument("--max-pairs", type=int, default=1200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    info = model_info(load_lock(), args.model)
    cases = precision_cases(read_jsonl(args.cases or f"build/cases/cases.{args.model}.development.jsonl.gz"),
                            args.max_pairs)
    bounds = json.load(open(args.bounds or f"build/bounds_v2/{args.model}.json"))["bounds"]
    locs = [(int(L), p) for L in args.layers.split(",") for p in args.positions.split(",")]
    model = load_model(info, args.device)
    worlds = load_worlds(args.worlds)
    res = {"clipped": full_patch_precision(model, make_builder(info), worlds, cases, locs, bounds, args.device),
           "unclipped": full_patch_precision(model, make_builder(info), worlds, cases, locs, None, args.device),
           "n_pairs": len(cases)}
    for site in sorted(res["clipped"], key=lambda s: (s.split("@")[1], int(s.split("@")[0][1:]))):
        c, u = res["clipped"][site], res["unclipped"][site]
        print(f"{site:22s} clipped " + " ".join(f"{v}={c.get(v, float('nan')):.3f}" for v in ("all", "H", "P_A", "P_B"))
              + "   unclipped " + " ".join(f"{v}={u.get(v, float('nan')):.3f}" for v in ("all", "H", "P_A", "P_B")))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
