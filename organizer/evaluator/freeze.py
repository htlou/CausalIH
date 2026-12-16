"""Freeze evaluation cases per model and split (organizer-only, run once per release).

    python -m organizer.evaluator.freeze --model qwen3-8b --data build/data --out build/eval \
        --splits development,hidden_iid,hidden_ood_templates,hidden_ood_domains

Writes ``cases.<model>.<split>.jsonl.gz``: every interchange pair with the
clean model's p0 (recipient) and p* (true counterfactual) and a frozen label
(change / keep / same / ambiguous / invalid).  Labels depend only on the
model's own clean behaviour, never on a submission, so participants cannot
choose which cases are scored.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from causalih.data import load_worlds, write_jsonl
from causalih.evaluate import freeze_cases
from causalih.metrics import DEFAULT_CONFIG
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.pairs import build_pairs

PAIR_SEEDS = {"discovery": 101, "development": 202, "hidden_iid": 303, "hidden_ood_templates": 404,
              "hidden_ood_domains": 505}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="development,hidden_iid,hidden_ood_templates,hidden_ood_domains")
    ap.add_argument("--max-worlds", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-tokens", type=int, default=48000)
    args = ap.parse_args(argv)
    info = model_info(load_lock(), args.model)
    builder = make_builder(info)
    model = load_model(info, args.device)
    os.makedirs(args.out, exist_ok=True)
    for split in args.splits.split(","):
        worlds = load_worlds(os.path.join(args.data, f"{split}.worlds.jsonl.gz"))
        wl = [worlds[k] for k in sorted(worlds)]
        if args.max_worlds:
            wl = wl[: args.max_worlds]
        pairs = build_pairs(wl, PAIR_SEEDS[split])
        cases = freeze_cases(model, builder, worlds, pairs, args.device, DEFAULT_CONFIG, args.max_tokens)
        path = os.path.join(args.out, f"cases.{args.model}.{split}.jsonl.gz")
        write_jsonl(path, cases)
        cnt = Counter(c["label"] for c in cases)
        print(split, len(cases), dict(cnt), flush=True)
    with open(os.path.join(args.out, "eval_config.json"), "w") as f:
        import torch, transformers
        env = {"torch": torch.__version__, "transformers": transformers.__version__,
               "note": "the judge must run with these versions (see benchmark_runner/Dockerfile.judge)"}
        json.dump({"metric_config": DEFAULT_CONFIG, "pair_seeds": PAIR_SEEDS, "environment": env}, f, indent=2)


if __name__ == "__main__":
    main()
