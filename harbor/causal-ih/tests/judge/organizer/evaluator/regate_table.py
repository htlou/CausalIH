"""Organizer analysis: re-score existing judge records with the precision gate, without re-running the judge.

Uses the per-cell F / C stored in judge records and the precision files written by act_fidelity
(``build/precision/<model>.json`` for development, ``build/precision/<model>.<split>.json`` for hidden splits).

    python -m organizer.evaluator.regate_table --tau qwen3-8b=0.2,llama3.1-8b=0.2 [--out build/precision/table.json]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from causalih.fidelity import variable_precision
from causalih.metrics import gate_score

HIDDEN = ("hidden_iid", "hidden_ood_templates", "hidden_ood_domains")
LAYER = {"qwen3-8b": 24, "llama3.1-8b": 14}
SAES = {"qwen3-8b": ("qwen-scope_L24", "qwen-chat-karvonen_L27"),
        "llama3.1-8b": ("llama-scope-8x_L14", "llama-chat-andyrdt_L15")}
HID_TAG = "hidden_iid+hidden_ood_templates+hidden_ood_domains_w0"


def registry(m):
    L, B = LAYER[m], f"build/baselines/{m}"
    reg = {"dbm": f"{B}/dbm_L{L}_decision_v2", "dim": f"{B}/dim_L{L}_decision_v2", "das": f"{B}/das_L{L}_decision_v2",
           "joint_das": f"{B}/joint_das_L{L}_decision_v2", "joint_das_multi": f"{B}/joint_das_multi_L{L}_decision_v2multi",
           "mlp": f"{B}/mlp_L{L}_decision_v2"}
    for s in SAES[m]:
        reg["sae_" + s.split("_L")[0]] = f"{B}/sae_{s}_decision_v2"
    out = {k: {"dev": f"{v}/score_development_w0.json", "hidden": f"{v}/score_{HID_TAG}.json"} for k, v in reg.items()}
    for lab, d, r in (("llm12h", "attempts/codex-astra63-xhigh-2", "results"),
                      ("llm12h_at8h", "attempts/codex-astra63-xhigh-2", "results_8h"),
                      ("llm8h", "attempts/codex-astra63-2x8h-1", "results")):
        out[lab] = {"dev": f"{d}/{r}/score_dev.json", "hidden": f"{d}/{r}/score_hidden.json"}
    return out


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def regate(record, m, splits, prec_by_split, label, tau):
    """mean over (k, split) of S, S_gated and precision for one model; None if anything is missing."""
    S, G, P = [], [], []
    for k in (4, 16, 64, 256):
        for s in splits:
            r = record["results"].get(m, {}).get(str(k), {}).get(s)
            pr = (prec_by_split.get(s) or {}).get(f"{label}/k{k}")
            if r is None:
                S.append(0.0); G.append(0.0)
                continue
            if pr is None:
                return None
            vp = variable_precision(pr)
            S.append(r["S"]); G.append(gate_score(r, vp, tau)["S_gated"]); P.append(vp["all"])
    return {"S": float(np.mean(S)), "S_gated": float(np.mean(G)), "precision": float(np.nanmean(P)) if P else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", required=True, help="qwen3-8b=0.2,llama3.1-8b=0.2")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    tau = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.tau.split(",")}
    table = {}
    for m in ("qwen3-8b", "llama3.1-8b"):
        dev_prec = {"development": _load(f"build/precision/{m}.json")}
        hid_prec = {s: _load(f"build/precision/{m}.{s}.json") for s in HIDDEN}
        for lab, files in registry(m).items():
            row = table.setdefault(lab, {})
            for part, splits, prec in (("dev", ("development",), dev_prec), ("hidden", HIDDEN, hid_prec)):
                rec = _load(files[part])
                row[f"{m}/{part}"] = regate(rec, m, splits, prec, lab, tau[m]) if rec else None
    print(f"{'method':22s} " + " ".join(f"{m[:5]}/{p:6s}  S     S_g   p   " for m in ("qwen3-8b", "llama3.1-8b")
                                        for p in ("dev", "hidden")))
    for lab, row in table.items():
        cells = []
        for m in ("qwen3-8b", "llama3.1-8b"):
            for p in ("dev", "hidden"):
                r = row.get(f"{m}/{p}")
                cells.append("      -              " if not r else
                             f"   {100 * r['S']:5.1f} {100 * r['S_gated']:5.1f} {r['precision'] if r['precision'] is not None else float('nan'):.2f}")
        print(f"{lab:22s}" + "".join(cells))
    if args.out:
        json.dump(table, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
