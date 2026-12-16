"""SAE-feature reference baseline (organizer-side: needs public SAE weights from the HF hub).

Recipe = MIB's "DBM + SAE": for each variable v, learn a soft mask m_v over *all* latents of a public SAE at one
(layer, site); the interchange adds back only the decoder delta of the masked latents,
    h~ = h_r + clip( (sigmoid(m_v) * (a(h_d) - a(h_r))) @ W_dec ),
so the SAE reconstruction error is preserved. Then the top latents per variable (k/3 each, disjoint) are exported
as a plain causalih-codec/1 artifact:
    encoder = [linear(W_enc[sel], b_enc[sel]), jumprelu(thr[sel])]      decoder = [linear(W_dec[sel]^T)]
which is group-separable, so it is legal at the decision site.

SAEs (see research notes): Qwen-Scope W64K-L0_50 (TopK k=50, trained on Qwen3-8B-Base) and Llama Scope LXR-8x
(JumpReLU, trained on Llama-3.1-8B base). A TopK SAE cannot be exported exactly (global top-k needs all 65k latents,
widths are capped at 16384), so it is converted to JumpReLU with a global threshold equal to the median k-th largest
pre-activation at the site; the mask is trained with that same approximation, so train and export agree.

    python -m organizer.reference.sae_baseline --model qwen3-8b --sae qwen-scope --layer 24 --out build/baselines/...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from causalih.evaluate import PromptCache  # noqa: E402
from causalih.intervene import capture, collate  # noqa: E402
from causalih.train import (SiteSpec, TrainableCodec, TrainContext, export_artifact, split_dims,  # noqa: E402
                            train_codec)

SAES = {
    "qwen-scope": {"repo": "Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50", "file": "layer{L}.sae.pt", "kind": "topk",
                   "topk": 50, "model": "qwen3-8b"},
    "llama-scope-8x": {"repo": "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x", "folder": "Llama3_1-8B-Base-L{L}R-8x",
                       "kind": "llamascope", "model": "llama3.1-8b"},
    # SAEs trained on the chat models themselves (dictionary_learning BatchTopK, inference-time scalar threshold)
    "qwen-chat-karvonen": {"repo": "adamkarvonen/qwen3-8b-saes", "kind": "batchtopk", "model": "qwen3-8b",
                           "file": "saes_Qwen_Qwen3-8B_batch_top_k/resid_post_layer_{L}/trainer_2/ae.pt"},
    "llama-chat-andyrdt": {"repo": "andyrdt/saes-llama-3.1-8b-instruct", "kind": "batchtopk", "model": "llama3.1-8b",
                           "file": "resid_post_layer_{L}/trainer_1/ae.pt"},
    "llama-scope-32x": {"repo": "OpenMOSS-Team/Llama3_1-8B-Base-LXR-32x", "folder": "Llama3_1-8B-Base-L{L}R-32x",
                        "kind": "llamascope", "model": "llama3.1-8b"},
}


def load_sae(name: str, layer: int) -> dict:
    """Return W_enc [F,d], b_enc [F], W_dec [F,d], thr [F] (None for TopK until calibrated), topk, meta.
    Any input/output normalisation is folded into W_enc / W_dec, so  pre = h @ W_enc.T + b_enc  and the
    reconstruction delta is  a @ W_dec  directly in the model's residual units."""
    from huggingface_hub import hf_hub_download

    spec = SAES[name]
    if spec["kind"] == "topk":
        path = hf_hub_download(spec["repo"], spec["file"].format(L=layer))
        sd = torch.load(path, map_location="cpu", weights_only=True)
        return {"W_enc": sd["W_enc"].float(), "b_enc": sd["b_enc"].float(), "W_dec": sd["W_dec"].T.float().contiguous(),
                "thr": None, "topk": spec["topk"], "meta": {"repo": spec["repo"], "file": spec["file"].format(L=layer)}}
    if spec["kind"] == "batchtopk":
        # dictionary_learning BatchTopKSAE.encode(use_threshold=True): a = relu(W_enc (x - b_dec) + b_enc), kept if > thr
        path = hf_hub_download(spec["repo"], spec["file"].format(L=layer))
        sd = torch.load(path, map_location="cpu", weights_only=True)
        W = sd["encoder.weight"].float()
        F = W.shape[0]
        return {"W_enc": W, "b_enc": sd["encoder.bias"].float() - W @ sd["b_dec"].float(),
                "W_dec": sd["decoder.weight"].T.float().contiguous(),
                "thr": torch.full((F,), max(float(sd["threshold"]), 0.0)), "topk": None,
                "meta": {"repo": spec["repo"], "file": spec["file"].format(L=layer), "k": int(sd["k"]),
                         "threshold": float(sd["threshold"]), "c_in": 1.0}}
    from safetensors.torch import load_file

    folder = spec["folder"].format(L=layer)
    hp = json.load(open(hf_hub_download(spec["repo"], f"{folder}/hyperparams.json")))
    assert hp["hook_point_in"] == f"blocks.{layer}.hook_resid_post", hp["hook_point_in"]
    assert hp["norm_activation"] == "dataset-wise" and hp["act_fn"] == "jumprelu"
    sd = load_file(hf_hub_download(spec["repo"], f"{folder}/checkpoints/final.safetensors"))
    d = hp["d_model"]
    c_in = math.sqrt(d) / hp["dataset_average_activation_norm"]["in"]
    c_out = math.sqrt(d) / hp["dataset_average_activation_norm"]["out"]
    dec = sd["decoder.weight"].float()                       # [d, F]
    # Gate as in sae_lens' Llama Scope loader: threshold * c_in / ||dec_i||. Checked on CPU activations
    # (Llama-3.1-8B-Instruct L14, 4.2k tokens): this gives L0 = 46 (trained at TopK k=50); without c_in, L0 = 385.
    thr = hp["jump_relu_threshold"] * c_in / dec.norm(dim=0)
    return {"W_enc": sd["encoder.weight"].float() * c_in, "b_enc": sd["encoder.bias"].float(),
            "W_dec": (dec.T / c_out).contiguous(), "thr": thr, "topk": None,
            "meta": {"repo": spec["repo"], "folder": folder, "c_in": c_in, "c_out": c_out,
                     "threshold": hp["jump_relu_threshold"]}}


class SAEMaskCodec(TrainableCodec):
    """Training-only: latent = sigmoid(m) * a(h) over all F SAE latents; D(z) = z @ W_dec."""

    def __init__(self, sae: dict, init: float = -2.0):
        super().__init__()
        self.register_buffer("W_enc", sae["W_enc"])
        self.register_buffer("b_enc", sae["b_enc"])
        self.register_buffer("W_dec", sae["W_dec"])
        self.register_buffer("thr", sae["thr"])
        self.m = torch.nn.Parameter(torch.full((sae["W_enc"].shape[0],), init))
        self.latent_dim = sae["W_enc"].shape[0]

    def acts(self, h):
        pre = h.float() @ self.W_enc.T + self.b_enc
        return pre * (pre > self.thr)

    def encode(self, h):
        return torch.sigmoid(self.m) * self.acts(h)

    def decode(self, z):
        return z @ self.W_dec


class SAESubsetCodec(TrainableCodec):
    """Exported codec: the selected SAE latents only."""

    def __init__(self, sae: dict, rows):
        super().__init__()
        idx = torch.tensor(rows, dtype=torch.long)
        self.register_buffer("E", sae["W_enc"][idx].contiguous())         # [k, d]
        self.register_buffer("b", sae["b_enc"][idx].contiguous())         # [k]
        self.register_buffer("t", sae["thr"][idx].contiguous())           # [k]
        self.register_buffer("D", sae["W_dec"][idx].T.contiguous())       # [d, k]
        self.d, self.latent_dim = self.E.shape[1], self.E.shape[0]

    def encode(self, h):
        pre = h.float() @ self.E.T + self.b
        return pre * (pre > self.t)

    def decode(self, z):
        return z @ self.D.T

    def export_ops(self, prefix):
        return ({"input_dim": self.d, "latent_dim": self.latent_dim,
                 "encoder": [{"op": "linear", "weight": f"{prefix}.E", "bias": f"{prefix}.b"},
                             {"op": "jumprelu", "threshold": f"{prefix}.t"}],
                 "decoder": [{"op": "linear", "weight": f"{prefix}.D"}]},
                {f"{prefix}.E": self.E.cpu(), f"{prefix}.b": self.b.cpu(), f"{prefix}.t": self.t.cpu(),
                 f"{prefix}.D": self.D.cpu()})


@torch.no_grad()
def site_activations(ctx: TrainContext, pairs, layer: int, pos: str, n: int, seed: int = 0, bs: int = 16) -> torch.Tensor:
    """Hidden states at (layer, pos) for the recipient prompts of n random training pairs."""
    rng = random.Random(seed)
    pc = PromptCache(ctx.builder, ctx.worlds)
    pad = ctx.builder.tok.pad_token_id
    prompts = [pc.get(c["recipient"]["world_id"], c["recipient"]["sid"], c["recipient"]["readout"],
                      c["recipient"]["codebook"]) for c in rng.sample(pairs, min(n, len(pairs)))]
    out = []
    for i in range(0, len(prompts), bs):
        b = collate(prompts[i:i + bs], pad, ctx.device)
        out.append(capture(ctx.model, b, [(layer, pos)])[(layer, pos)].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def sae_stats(sae: dict, H: torch.Tensor, device: str) -> dict:
    """FVU / L0 of the SAE on site activations, under the exported (JumpReLU) activation and, for TopK, exact TopK."""
    We, be, Wd = sae["W_enc"].to(device), sae["b_enc"].to(device), sae["W_dec"].to(device)
    H = H.to(device)
    pre = H @ We.T + be
    out = {}
    if sae["topk"]:
        v, i = pre.topk(sae["topk"], dim=-1)
        a = torch.zeros_like(pre).scatter_(-1, i, v.clamp_min(0))
        rec = a @ Wd
        out["topk_L0"] = float((a > 0).float().sum(-1).mean())
        out["topk_FVU_nobias"] = float(((H - rec - (H - rec).mean(0)) ** 2).sum() / ((H - H.mean(0)) ** 2).sum())
    a = pre * (pre > sae["thr"].to(device))
    rec = a @ Wd
    # decoder bias is dropped in our deltas; measure FVU after re-centering so a missing constant offset is ignored
    out["jump_L0"] = float((a > 0).float().sum(-1).mean())
    out["jump_FVU_centered"] = float(((H - rec - (H - rec).mean(0)) ** 2).sum() / ((H - H.mean(0)) ** 2).sum())
    out["n"] = int(H.shape[0])
    return out



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sae", required=True, choices=sorted(SAES))
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--position", default="decision")
    ap.add_argument("--budgets", default="4,16,64,256")
    ap.add_argument("--worlds", default="build/data/discovery.worlds.jsonl.gz")
    ap.add_argument("--bounds", default="build/bounds_v2/{model}.json")
    ap.add_argument("--pairs-cache", default="build/train_cases/{model}.disc768.jsonl.gz")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--calib-n", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    assert SAES[args.sae]["model"] == args.model
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    sae = load_sae(args.sae, args.layer)
    ctx = TrainContext.create(args.model, args.worlds, args.device)
    bounds = json.load(open(args.bounds.format(model=args.model)))["bounds"]
    pairs = ctx.training_pairs(0, cache_path=args.pairs_cache.format(model=args.model))
    log = {"sae": args.sae, "layer": args.layer, "position": args.position, "meta": sae["meta"],
           "steps": args.steps, "budgets": {}}

    H = site_activations(ctx, pairs, args.layer, args.position, args.calib_n, seed=args.seed)
    if sae["topk"]:
        pre = (H.to(args.device) @ sae["W_enc"].to(args.device).T + sae["b_enc"].to(args.device))
        kth = pre.topk(sae["topk"], dim=-1).values[:, -1]
        theta = float(kth.median().clamp_min(0))
        sae["thr"] = torch.full((sae["W_enc"].shape[0],), theta)
        log["topk_global_threshold"] = theta
        del pre
    log["sae_stats"] = sae_stats(sae, H, args.device)
    print(f"[sae] {args.sae} L{args.layer} {args.position}: {log['sae_stats']}", flush=True)

    masks = {}
    for v in ("H", "P_A", "P_B"):
        c = SAEMaskCodec(sae).to(args.device)
        sub = [p for p in pairs if p["vars"] == [v]]
        print(f"[sae-dbm] {v}: {len(sub)} pairs", flush=True)
        train_codec(ctx, [SiteSpec("s0", args.layer, args.position, c, {v: list(range(c.latent_dim))})], sub,
                    steps=args.steps, batch_size=args.batch_size, lr=args.lr, bounds=bounds, seed=args.seed)
        masks[v] = c.m.detach().float().cpu()
        del c
        torch.cuda.empty_cache()
    torch.save(masks, os.path.join(args.out, "masks.pt"))

    for k in [int(x) for x in args.budgets.split(",")]:
        groups_n = {v: len(d) for v, d in split_dims(k).items()}
        used, sel = set(), {}
        for v in ("H", "P_A", "P_B"):
            order = torch.argsort(masks[v], descending=True).tolist()
            sel[v] = [i for i in order if i not in used][: groups_n[v]]
            used.update(sel[v])
        rows = sel["H"] + sel["P_A"] + sel["P_B"]
        codec = SAESubsetCodec(sae, rows)
        off, groups = 0, {}
        for v in ("H", "P_A", "P_B"):
            groups[v] = list(range(off, off + len(sel[v])))
            off += len(sel[v])
        out_dir = os.path.join(args.out, "artifacts", args.model, f"k{k}")
        export_artifact(out_dir, args.model, k, [SiteSpec("s0", args.layer, args.position, codec, groups)],
                        notes=f"reference baseline: DBM over {args.sae} SAE latents, layer {args.layer} {args.position}")
        log["budgets"][k] = {"latents": sel, "mask_sigmoid": {v: [round(float(torch.sigmoid(masks[v][i])), 4)
                                                                   for i in sel[v]] for v in sel}}
        print(f"[sae-dbm] k={k} -> {out_dir}", flush=True)
    log["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, f"baseline_sae_{args.model}.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
