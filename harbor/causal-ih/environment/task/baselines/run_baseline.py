"""Reference baselines.  Each writes artifacts/<model>/k<budget>/{manifest.json,features.safetensors}.

    python public/baselines/run_baseline.py --model qwen3-8b --method das --budgets 4,16,64,256 \
        --layer 18 --position ctx_end --out submission_das

Methods
-------
noop        zero encoder -> every swap is a no-op (score anchor 0)
random      random orthonormal subspace split across H / P_A / P_B
dim         difference-in-means direction per variable (Gram-Schmidt orthonormalised; uses 3 dims)
dbm         differentiable binary mask over neurons per variable, then top-k/3 neurons each
das         DAS trained separately per variable (rotation per variable; subspaces may overlap)
joint_das   one orthonormal rotation, latent groups trained jointly on single + joint swaps
mlp         nonlinear MLP encoder/decoder (8x DAS parameter budget), trained jointly
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from causalih.codec import param_limit  # noqa: E402
from causalih.intervene import capture, collate  # noqa: E402
from causalih.render import POST_CODEBOOK_SITES, sample_codebook  # noqa: E402
from causalih.scm import ALL_STATES, READOUTS, flip  # noqa: E402
from causalih.train import (FixedLinearCodec, LinearCodec, MLPCodec, SeparableMLPCodec, SiteSpec,  # noqa: E402
                            TrainContext, TrainableCodec, export_artifact, split_dims, train_codec)


def within_world_diffs(ctx: TrainContext, layer: int, position: str, n_worlds: int, seed: int = 0):
    """h(V=1) - h(V=0) at (layer, position) for within-world single-variable flips, per variable."""
    rng = random.Random(seed)
    wids = sorted(ctx.worlds)
    rng.shuffle(wids)
    diffs = {"H": [], "P_A": [], "P_B": []}
    acts = []
    pad = ctx.builder.tok.pad_token_id
    for wid in wids[:n_worlds]:
        r = rng.choice(READOUTS)
        cb = sample_codebook(rng, r)
        prompts = [ctx.builder.build(ctx.worlds[wid], s.sid, r, cb) for s in ALL_STATES]
        hs = capture(ctx.model, collate(prompts, pad, ctx.device), [(layer, position)])[(layer, position)]
        idx = {s.sid: i for i, s in enumerate(ALL_STATES)}
        acts.append(hs)
        for s in ALL_STATES:
            for v in diffs:
                val = s.get(v)
                if val in ("A", True):
                    t = s.with_values({v: flip(v, val)})
                    diffs[v].append(hs[idx[s.sid]] - hs[idx[t.sid]])
    return {v: torch.stack(x) for v, x in diffs.items()}, torch.cat(acts)


def gram_schmidt(vs):
    out = []
    for v in vs:
        v = v.clone()
        for u in out:
            v -= (v @ u) * u
        out.append(v / v.norm())
    return torch.stack(out)


class SoftMaskCodec(TrainableCodec):
    """Training-only codec for DBM: latent = sigmoid(m) * h  (all d dims)."""

    def __init__(self, d):
        super().__init__()
        self.m = torch.nn.Parameter(torch.full((d,), -2.0))
        self.latent_dim = d

    def encode(self, h):
        return torch.sigmoid(self.m) * h

    def decode(self, z):
        return z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--budgets", default="4,16,64,256")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--position", default="ctx_end")
    ap.add_argument("--worlds", default=os.path.join(HERE, "..", "discovery", "discovery.worlds.jsonl.gz"))
    ap.add_argument("--bounds", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-worlds", type=int, default=512)
    ap.add_argument("--pairs-cache", default="")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-layers", default="", help="joint_das_multi: more layers (same position), e.g. 20")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    ctx = TrainContext.create(args.model, args.worlds, args.device)
    d = int(ctx.info["d_model"])
    bounds = json.load(open(args.bounds))["bounds"] if args.bounds else None
    L, pos = args.layer, args.position
    need_pairs = args.method in ("dbm", "das", "joint_das", "joint_das_multi", "mlp")
    pairs = None
    if need_pairs:
        t0 = time.time()
        pairs = ctx.training_pairs(args.train_worlds, cache_path=args.pairs_cache or None)
        print(f"training pairs: {len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
    stats = None
    if args.method in ("dim", "mlp"):
        stats = within_world_diffs(ctx, L, pos, n_worlds=min(256, len(ctx.worlds)), seed=args.seed)

    log = {"method": args.method, "model": args.model, "layer": L, "position": pos, "budgets": {}}
    for k in [int(x) for x in args.budgets.split(",")]:
        t0 = time.time()
        groups = split_dims(k)
        site_specs = None
        if args.method == "joint_das_multi":
            layers = [L] + [int(x) for x in args.extra_layers.split(",") if x]
            per = k // len(layers)
            if per < 3:
                print(f"[joint_das_multi] k={k} too small for {len(layers)} sites; skipping", flush=True)
                continue
            site_specs = []
            for i, Li in enumerate(layers):
                ki = per if i < len(layers) - 1 else k - per * (len(layers) - 1)
                site_specs.append(SiteSpec(f"s{i}", Li, pos, LinearCodec(d, ki).to(args.device), split_dims(ki)))
            train_codec(ctx, site_specs, pairs, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                        bounds=bounds, seed=args.seed)
            codec = None
        elif args.method == "noop":
            E = torch.zeros(k, d)
            codec = FixedLinearCodec(E, torch.zeros(d, k))
        elif args.method == "random":
            q, _ = torch.linalg.qr(torch.randn(d, k))
            codec = FixedLinearCodec(q.T, q)
        elif args.method == "dim":
            diffs, _ = stats
            U = gram_schmidt([diffs[v].float().mean(0) for v in ("H", "P_A", "P_B")])  # [3, d]
            kk = min(k, 3)
            codec = FixedLinearCodec(U[:kk], U[:kk].T)
            groups = {"H": [0], "P_A": [1] if kk > 1 else [], "P_B": [2] if kk > 2 else []}
        elif args.method == "das":
            blocks = []
            for v in ("H", "P_A", "P_B"):
                kv = len(groups[v])
                c = LinearCodec(d, kv).to(args.device)
                sub = [p for p in pairs if p["vars"] == [v]]
                print(f"[das k={k}] training {v} ({kv} dims) on {len(sub)} pairs", flush=True)
                train_codec(ctx, [SiteSpec("s0", L, pos, c, {v: list(range(kv))})], sub, steps=args.steps,
                            batch_size=args.batch_size, lr=args.lr, bounds=bounds, seed=args.seed)
                blocks.append(c.R.detach().float().cpu())
            E = torch.cat(blocks)
            codec = FixedLinearCodec(E, E.T)
            off = 0
            groups = {}
            for v, blk in zip(("H", "P_A", "P_B"), blocks):
                groups[v] = list(range(off, off + blk.shape[0]))
                off += blk.shape[0]
        elif args.method == "joint_das":
            codec = LinearCodec(d, k).to(args.device)
            train_codec(ctx, [SiteSpec("s0", L, pos, codec, groups)], pairs, steps=args.steps,
                        batch_size=args.batch_size, lr=args.lr, bounds=bounds, seed=args.seed)
        elif args.method == "mlp":
            _, acts = stats
            lim = param_limit(d, k)
            mu = acts.float().mean(0).cpu()
            if pos in POST_CODEBOOK_SITES:   # decision site: group-separable decoders required
                he = 8
                while SeparableMLPCodec.n_params(d, groups, he * 2, max(4, he)) <= lim and he < 4096:
                    he *= 2
                codec = SeparableMLPCodec(d, groups, he, max(4, he // 2), mu=mu).to(args.device)
            else:
                hidden = 8
                while MLPCodec.n_params(d, k, hidden * 2) <= lim and hidden < 4096:
                    hidden *= 2
                codec = MLPCodec(d, k, hidden, mu=mu).to(args.device)
            train_codec(ctx, [SiteSpec("s0", L, pos, codec, groups)], pairs, steps=args.steps,
                        batch_size=args.batch_size, lr=args.lr / 2, bounds=bounds, seed=args.seed)
        elif args.method == "dbm":
            sel = {}
            used = set()
            for v in ("H", "P_A", "P_B"):
                c = SoftMaskCodec(d).to(args.device)
                sub = [p for p in pairs if p["vars"] == [v]]
                train_codec(ctx, [SiteSpec("s0", L, pos, c, {v: list(range(d))})], sub, steps=args.steps,
                            batch_size=args.batch_size, lr=5e-2, bounds=bounds, seed=args.seed)
                order = torch.argsort(c.m.detach().cpu(), descending=True).tolist()
                pick = [i for i in order if i not in used][: len(groups[v])]
                used.update(pick)
                sel[v] = pick
            rows = sel["H"] + sel["P_A"] + sel["P_B"]
            E = torch.zeros(len(rows), d)
            E[torch.arange(len(rows)), torch.tensor(rows)] = 1.0
            codec = FixedLinearCodec(E, E.T)
            off, groups = 0, {}
            for v in ("H", "P_A", "P_B"):
                groups[v] = list(range(off, off + len(sel[v])))
                off += len(sel[v])
        else:
            raise SystemExit(f"unknown method {args.method}")
        out_dir = os.path.join(args.out, "artifacts", args.model, f"k{k}")
        if site_specs is not None:
            site_specs = [SiteSpec(sp.name, sp.layer, sp.position, sp.codec.cpu(), sp.groups) for sp in site_specs]
            export_artifact(out_dir, args.model, k, site_specs,
                            notes=f"baseline {args.method} layers {[sp.layer for sp in site_specs]} {pos}")
        else:
            codec = codec.cpu() if hasattr(codec, "cpu") else codec
            export_artifact(out_dir, args.model, k, [SiteSpec("s0", L, pos, codec, groups)],
                            notes=f"baseline {args.method} layer {L} {pos}")
        log["budgets"][k] = {"seconds": round(time.time() - t0, 1)}
        print(f"[{args.method}] k={k} -> {out_dir} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(args.out, f"baseline_{args.method}_{args.model}.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
