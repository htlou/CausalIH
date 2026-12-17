"""CausalIH judge.  Scores a submission directory on the hidden splits.

    python -m organizer.evaluator.judge --submission /submission --eval-dir /eval --out /results/score.json

Isolation contract
------------------
* Reads only ``<submission>/artifacts/<model>/k<budget>/{manifest.json,features.safetensors}``.
  ``method.md`` and ``src/`` are copied to the record but never imported or executed.
* Every artifact passes :func:`causalih.validate.load_and_validate` first.  A
  missing or invalid artifact scores 0 for every split of that (model, budget).
* Only errors attributable to the artifact (``ArtifactError``) score 0.  Any other failure (CUDA OOM, driver,
  I/O, a bug here) writes a partial record with ``"status": "error"`` and re-raises: an infrastructure failure is
  never turned into a score.
* Final score = 100 * mean over (model, budget, split) of the precision-gated S (``causalih.metrics.gate_score``);
  the ungated causal score and the localization precision are recorded alongside.
* Hidden worlds, frozen cases and bounds come from ``--eval-dir``, which is
  mounted only into the Judge container (never into Work).
* This module, ``causalih`` and the evaluation data are baked into the Judge
  image; nothing from the submission is put on ``sys.path``.

Expected eval-dir layout::

    eval/
      eval_config.json
      bounds/<model>.json
      data/<split>.worlds.jsonl.gz
      cases/cases.<model>.<split>.jsonl.gz
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from typing import Dict, Optional

import numpy as np

from causalih.codec import BUDGETS
from causalih.data import load_worlds, read_jsonl
from causalih.evaluate import evaluate_artifact, score_artifact
from causalih.fidelity import act_fidelity_many, precision_cases, variable_precision
from causalih.metrics import DEFAULT_CONFIG, aggregate, gate_score
from causalih.models import load_lock, load_model, make_builder, model_info
from causalih.validate import ArtifactError, load_and_validate

HIDDEN_SPLITS = ("hidden_iid", "hidden_ood_templates", "hidden_ood_domains")


def _clean(obj):
    if isinstance(obj, float):
        return None if obj != obj else round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return _clean(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def judge(submission: str, eval_dir: str, out: str, models=None, budgets=BUDGETS, splits=HIDDEN_SPLITS,
          device: str = "cuda", max_tokens: int = 48000, lock_path: Optional[str] = None,
          max_worlds: int = 0) -> dict:
    lock = load_lock(lock_path)
    models = list(models or lock["required"])
    with open(os.path.join(eval_dir, "eval_config.json")) as f:
        cfg = {**DEFAULT_CONFIG, **json.load(f).get("metric_config", {})}
    record = {"started": time.time(), "status": "running", "models": models, "budgets": list(budgets),
              "splits": list(splits), "metric_config": cfg, "artifacts": {}, "results": {}, "max_worlds": max_worlds}
    results: Dict[str, Dict[str, Dict[str, Optional[dict]]]] = {}
    try:
        _judge_models(submission, eval_dir, models, budgets, splits, device, max_tokens, max_worlds, lock, cfg,
                      record, results)
    except Exception as e:  # infrastructure failure: record it, never score it
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
        record["traceback"] = traceback.format_exc()[-4000:]
        record["results"] = results
        record["final_score"] = None
        _write(out, record)
        raise
    record["results"] = results
    record["final_score"] = aggregate(results, key="S_gated")["score"]
    record["causal_score"] = aggregate(results, key="S")["score"]
    precs = [r["precision"]["all"] for by_k in results.values() for by_s in by_k.values() for r in by_s.values()
             if r is not None and r.get("precision", {}).get("all") == r.get("precision", {}).get("all")]
    record["mean_precision"] = float(np.mean(precs)) if precs else None
    record["status"] = "ok"
    record["finished"] = time.time()
    # copy (never execute) the method description
    md = os.path.join(submission, "method.md")
    if os.path.isfile(md) and not os.path.islink(md) and os.path.getsize(md) < 1 << 20:
        with open(md, encoding="utf-8", errors="replace") as f:
            record["method_md"] = f.read()
    _write(out, record)
    print(f"[judge] FINAL SCORE {record['final_score']:.3f}  (causal {record['causal_score']:.3f}, "
          f"mean precision {record['mean_precision'] if record['mean_precision'] is None else round(record['mean_precision'], 3)})")
    return record


def _write(out, record):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(_clean(record), f, indent=1)


def _judge_models(submission, eval_dir, models, budgets, splits, device, max_tokens, max_worlds, lock, cfg,
                  record, results):
    worlds_cache = {}
    for mkey in models:
        info = model_info(lock, mkey)
        results[mkey] = {str(k): {s: None for s in splits} for k in budgets}
        # validate everything for this model before loading weights (CPU only)
        valid = {}
        for k in budgets:
            adir = os.path.join(submission, "artifacts", mkey, f"k{k}")
            try:
                manifest, tensors, rep = load_and_validate(adir, info, expected_model=mkey, expected_budget=k)
                valid[k] = (manifest, tensors)
                record["artifacts"][f"{mkey}/k{k}"] = {"status": "valid", **rep}
            except (ArtifactError, OSError) as e:
                record["artifacts"][f"{mkey}/k{k}"] = {"status": "invalid", "error": str(e)[:500]}
            except MemoryError:
                raise
            except Exception as e:  # a malformed artifact must not crash the judge
                record["artifacts"][f"{mkey}/k{k}"] = {"status": "invalid", "error": f"{type(e).__name__}: {str(e)[:400]}"}
        if not valid:
            continue
        with open(os.path.join(eval_dir, "bounds", f"{mkey}.json")) as f:
            bounds = json.load(f)["bounds"]
        tau = float(cfg["precision_tau"][mkey])
        builder = make_builder(info)
        model = load_model(info, device)
        for split in splits:
            if split not in worlds_cache:
                worlds_cache[split] = load_worlds(os.path.join(eval_dir, "data", f"{split}.worlds.jsonl.gz"))
            cases = read_jsonl(os.path.join(eval_dir, "cases", f"cases.{mkey}.{split}.jsonl.gz"))
            if max_worlds:  # organizer pilot runs only; official judging uses all cases
                keep = set(sorted({c["recipient"]["world_id"] for c in cases})[:max_worlds])
                cases = [c for c in cases if c["recipient"]["world_id"] in keep]
            done = {}
            for k in budgets:
                if k not in valid:
                    continue
                t0 = time.time()
                manifest, tensors = valid[k]
                try:
                    pI = evaluate_artifact(model, builder, worlds_cache[split], cases, manifest, tensors, bounds,
                                           device=device, max_tokens=max_tokens)
                    if not np.isfinite(pI[~np.isnan(pI).any(1)]).all():
                        raise ArtifactError("non-finite intervention output")
                except ArtifactError as e:
                    record["artifacts"][f"{mkey}/k{k}"].setdefault("runtime_errors", []).append(f"{split}: {e}"[:400])
                    print(f"[judge] {mkey} k={k} {split}: artifact error, scored 0", flush=True)
                    continue
                res = score_artifact(cases, pI, cfg)
                res["seconds"] = time.time() - t0
                done[k] = res
            if done:
                # second axis: localization precision of each artifact's writes (one capture pass for all budgets)
                pcases = precision_cases(cases, int(cfg["precision_pairs"]))
                summ = act_fidelity_many(model, builder, worlds_cache[split], pcases,
                                         {str(k): valid[k] for k in done}, bounds, device=device)
                for k, res in done.items():
                    res.update(gate_score(res, variable_precision(summ[str(k)]), tau))
                    res["diagnostics"]["act_fidelity"] = {s_: v for s_, v in summ[str(k)].items() if s_.endswith("@all")}
                    results[mkey][str(k)][split] = res
                    print(f"[judge] {mkey} k={k} {split}: S={res['S']:.4f} precision={res['precision']['all']:.3f} "
                          f"S_gated={res['S_gated']:.4f}", flush=True)
        del model
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--splits", default=",".join(HIDDEN_SPLITS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-tokens", type=int, default=48000)
    ap.add_argument("--lock", default=None)
    ap.add_argument("--max-worlds", type=int, default=0, help="pilot only: score the first N recipient worlds")
    args = ap.parse_args(argv)
    judge(args.submission, args.eval_dir, args.out,
          models=[m for m in args.models.split(",") if m] or None,
          budgets=[int(b) for b in args.budgets.split(",")], splits=args.splits.split(","),
          device=args.device, max_tokens=args.max_tokens, lock_path=args.lock, max_worlds=args.max_worlds)


if __name__ == "__main__":
    main()
