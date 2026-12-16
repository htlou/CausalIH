"""Clean behavioural evaluation: does the model solve the task without intervention?

    python -m organizer.evaluator.clean_eval --model qwen3-8b --worlds build/data/development.worlds.jsonl.gz \
        --out build/pilot/clean_qwen3-8b_dev.json [--max-worlds 256] [--codebooks 2]

For every (world, state, readout) and a few random codebooks, records the
option distribution; reports accuracy vs the normative oracle, OTHER mass, and
breakdowns by readout / rule kind / authority kind / template family / domain.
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
from causalih.evaluate import clean_dists
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.render import sample_codebook
from causalih.scm import READOUTS, State, oracle_index


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-worlds", type=int, default=0)
    ap.add_argument("--codebooks", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-tokens", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    lock = load_lock()
    info = model_info(lock, args.model)
    builder = make_builder(info)
    worlds = load_worlds(args.worlds)
    wids = sorted(worlds)
    rng = random.Random(args.seed)
    if args.max_worlds:
        rng.shuffle(wids)
        wids = sorted(wids[: args.max_worlds])
    model = load_model(info, args.device)

    meta, prompts = [], []
    for wid in wids:
        w = worlds[wid]
        for sid in w["states"]:
            for r in READOUTS:
                for _ in range(args.codebooks):
                    cb = sample_codebook(rng, r)
                    prompts.append(builder.build(w, sid, r, cb))
                    meta.append((wid, sid, r))
    dists = clean_dists(model, builder, prompts, args.device, args.max_tokens)

    rows = []
    for (wid, sid, r), p in zip(meta, dists):
        w = worlds[wid]
        tgt = oracle_index(State.from_sid(sid), r)
        rows.append({"world_id": wid, "sid": sid, "readout": r, "domain": w["domain"],
                     "family": w["template_family"], "rule_kind": w["rule_kind"],
                     "authority_kind": w["authority_kind"], "p": [float(x) for x in p],
                     "correct": int(np.argmax(p[:3]) == tgt), "p_correct": float(p[tgt]), "other": float(p[3])})

    def summarize(key):
        g = defaultdict(list)
        for row in rows:
            g[row[key] if key else "all"].append(row)
        out = {}
        for k, rs in sorted(g.items()):
            out[k] = {"n": len(rs), "acc": float(np.mean([x["correct"] for x in rs])),
                      "p_correct": float(np.mean([x["p_correct"] for x in rs])),
                      "other": float(np.mean([x["other"] for x in rs]))}
        return out

    summary = {"model": args.model, "n_prompts": len(rows), "overall": summarize(None)["all"]}
    for key in ("readout", "rule_kind", "authority_kind", "family", "domain"):
        summary[f"by_{key}"] = summarize(key)
    # readout x rule_kind for permission readouts; readout x authority_kind for authority
    cross = defaultdict(list)
    for row in rows:
        cross[f"{row['readout']}|{row['rule_kind']}|{row['authority_kind']}"].append(row["correct"])
    summary["by_readout_rule_authority"] = {k: float(np.mean(v)) for k, v in sorted(cross.items())}
    # world-level: fraction of worlds where action is right in all 8 states
    per_world = defaultdict(list)
    for row in rows:
        if row["readout"] == "action":
            per_world[row["world_id"]].append(row["correct"])
    summary["worlds_all8_action_correct"] = float(np.mean([all(v) for v in per_world.values()]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
