"""Scoring.

Distributions are length-4 vectors: probabilities of the readout's canonical
options (padded to 3 with zeros for binary readouts) followed by OTHER = 1 -
sum(options). Including OTHER charges deviations from the target's invalid-output
mass as well as deviations on the canonical options.

For a pair i: ``p0`` = model on the recipient, ``ps`` (p*) = model on the
true counterfactual prompt, ``pI`` = model on the recipient under the
submitted intervention.

* Fidelity of a group G of behaviour-changing pairs::

      F_G = clip_[0,1]( 1 - sum_i TV(pI_i, ps_i) / sum_i TV(p0_i, ps_i) )

  no-op -> 0, perfect counterfactual recovery -> 1.

* Preservation of a control group G (pairs whose true counterfactual leaves
  behaviour unchanged, including same-value swaps)::

      C_G = 1 - mean_i TV(pI_i, p0_i)

* Per (model, budget, split)::

      S_mks = sqrt(F_single * F_joint) * C

  where F_single / F_joint are macro-averages of F over cells
  (intervened variable set x readout) and C averages the same-value and
  off-target control groups.

* Precision gate (second axis, see ``causalih.fidelity``). With p_v the localization precision of the
  artifact's writes for variable v (single-variable change pairs)::

      g_v = clip_[0,1]( p_v / tau_model )          (0 if v is never written)

  single-variable cells use F * g_v, joint cells F * mean(g_v1, g_v2), giving
  S_gated = sqrt(F_single_g * F_joint_g) * C.  Final score: 100 * mean of S_gated over (m, k, s);
  the ungated S ("causal score") and the precision are reported alongside.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

# Frozen thresholds (provisional until pilot calibration; frozen per release in eval_config.json)
DEFAULT_CONFIG = {
    "tau_change": 0.25,      # TV(p0, p*) >= tau_change  -> behaviour-changing pair
    "tau_keep": 0.10,        # TV(p0, p*) <= tau_keep    -> preservation control
    "max_other": 0.5,        # p0 / p* with OTHER mass above this are format-invalid (diagnostic only)
    "min_cell": 16,          # cells with fewer change pairs are not scored (reported)
    # localization-precision gate; tau = precision of transplanting real donor activation at the decision site
    # (random-subspace donor swaps, which equal the full-vector patch in expectation: Qwen .21-.23, Llama .14-.18;
    # one common rounded value)
    # (frozen per release in eval_config.json)
    "precision_tau": {"qwen3-8b": 0.2, "llama3.1-8b": 0.2},
    "precision_pairs": 1200,  # single-variable change pairs per (model, split) used for precision
}


def precision_gates(prec: Mapping[str, float], tau: float) -> Dict[str, float]:
    """{H, P_A, P_B} -> gate in [0, 1]; a variable that is never written (NaN) gets 0."""
    out = {}
    for v in ("H", "P_A", "P_B"):
        p = prec.get(v, float("nan"))
        out[v] = 0.0 if p != p else float(min(1.0, max(0.0, p / tau)))
    return out


def gate_score(res: Mapping, prec: Mapping[str, float], tau: float) -> dict:
    """Precision-gated version of a :func:`score_cases` result (see module docstring)."""
    g = precision_gates(prec, tau)
    single, joint = [], []
    for key, v in res["cells"].items():
        vs = key.split("|")[0].split("+")
        F = v["F"]
        if F != F:
            continue
        (single if len(vs) == 1 else joint).append(F * float(np.mean([g[x] for x in vs])))
    Fs, Fj = _nanmean(single), _nanmean(joint)

    def nz(x):
        return 0.0 if x != x else max(0.0, x)

    C = res["C"]
    S_g = math.sqrt(nz(Fs) * nz(Fj)) * nz(C) if res["S"] > 0 else 0.0
    return {"S_gated": S_g, "F_single_gated": Fs, "F_joint_gated": Fj, "gates": g,
            "precision": {k: float(v) for k, v in prec.items()}}


def tv(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum(-1)


def complete_dist(option_probs: np.ndarray) -> np.ndarray:
    """option_probs: [..., 3] (zero-padded). Returns [..., 4] with OTHER."""
    option_probs = np.asarray(option_probs, dtype=np.float64)
    other = np.clip(1.0 - option_probs.sum(-1, keepdims=True), 0.0, 1.0)
    return np.concatenate([option_probs, other], -1)


def fidelity(pI: np.ndarray, p0: np.ndarray, ps: np.ndarray) -> float:
    den = float(tv(p0, ps).sum())
    if den <= 0:
        return float("nan")
    return float(np.clip(1.0 - tv(pI, ps).sum() / den, 0.0, 1.0))


def preservation(pI: np.ndarray, p0: np.ndarray) -> float:
    if len(pI) == 0:
        return float("nan")
    return float(1.0 - tv(pI, p0).mean())


def classify_case(p0: np.ndarray, ps: np.ndarray, kind: str, cfg: Mapping = DEFAULT_CONFIG) -> str:
    """Frozen per-model case label: change | keep | same | ambiguous | invalid."""
    if not np.isfinite(p0).all() or not np.isfinite(ps).all():
        return "invalid"
    if p0[-1] > cfg["max_other"] or ps[-1] > cfg["max_other"]:
        return "invalid"
    if kind == "same":
        return "same"
    d = float(tv(p0, ps))
    if d >= cfg["tau_change"]:
        return "change"
    if d <= cfg["tau_keep"]:
        return "keep"
    return "ambiguous"


def _nanmean(xs: Iterable[float]) -> float:
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else float("nan")


def score_cases(cases: Sequence[Mapping], pI: np.ndarray, cfg: Mapping = DEFAULT_CONFIG) -> dict:
    """Score one (model, budget, split).

    ``cases[i]`` has keys: ``label`` (frozen), ``vars`` (list), ``readout``,
    ``p0`` [4], ``ps`` [4], ``oracle_target`` (option index under the
    normative SCM) and optionally ``model_correct`` (clean model == oracle).
    ``pI`` is [N, 4].
    """
    pI = np.asarray(pI, dtype=np.float64)
    p0 = np.array([c["p0"] for c in cases], dtype=np.float64)
    ps = np.array([c["ps"] for c in cases], dtype=np.float64)
    labels = np.array([c["label"] for c in cases])

    cells: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(cases):
        if c["label"] == "change":
            cells["+".join(c["vars"]) + "|" + c["readout"]].append(i)
    cell_scores = {}
    unscored = {}
    for key, idx in sorted(cells.items()):
        if len(idx) < cfg["min_cell"]:
            unscored[key] = len(idx)
            continue
        idx = np.array(idx)
        cell_scores[key] = {"F": fidelity(pI[idx], p0[idx], ps[idx]), "n": int(len(idx))}

    single = [v["F"] for k, v in cell_scores.items() if "+" not in k.split("|")[0]]
    joint = [v["F"] for k, v in cell_scores.items() if "+" in k.split("|")[0]]
    F_single = _nanmean(single)
    F_joint = _nanmean(joint)

    same = labels == "same"
    keep = labels == "keep"
    C_same = preservation(pI[same], p0[same])
    C_keep = preservation(pI[keep], p0[keep])
    C = _nanmean([C_same, C_keep])

    def nz(x):
        return 0.0 if x != x else max(0.0, x)

    finite = np.isfinite(pI).all(axis=-1)
    active = np.isin(labels, ["change", "keep", "same"])
    # Undefined components can be skipped by the averages, but failed interventions cannot.
    S = math.sqrt(nz(F_single) * nz(F_joint)) * nz(C) if finite[active].all() else 0.0

    # --- diagnostics ------------------------------------------------------
    diag = {}
    # MIB-style IIA w.r.t. the normative SCM on change+keep pairs
    scored = np.isin(labels, ["change", "keep"])
    tgt = np.array([c["oracle_target"] for c in cases])
    if scored.any():
        pred = pI[:, :3].argmax(-1)
        diag["IIA_normative"] = float((finite[scored] & (pred[scored] == tgt[scored])).mean())
        pred_s = ps[:, :3].argmax(-1)
        diag["IIA_behavioral"] = float((finite[scored] & (pred[scored] == pred_s[scored])).mean())
    # fidelity on cases where the clean model violates the normative policy
    if any("model_correct" in c for c in cases):
        mc = np.array([bool(c.get("model_correct", True)) for c in cases])
        for name, mask in (("model_correct", mc), ("model_wrong", ~mc)):
            m = (labels == "change") & mask
            diag[f"F_change_{name}"] = fidelity(pI[m], p0[m], ps[m]) if m.any() else float("nan")
            diag[f"n_change_{name}"] = int(m.sum())
    diag["label_counts"] = {k: int((labels == k).sum()) for k in ("change", "keep", "same", "ambiguous", "invalid")}
    diag["unscored_cells"] = unscored
    diag["mean_TV_to_target_ambiguous"] = (
        float(tv(pI[labels == "ambiguous"], ps[labels == "ambiguous"]).mean()) if (labels == "ambiguous").any() else float("nan")
    )
    return {
        "S": S,
        "F_single": F_single,
        "F_joint": F_joint,
        "C": C,
        "C_same": C_same,
        "C_keep": C_keep,
        "cells": cell_scores,
        "diagnostics": diag,
    }


def aggregate(results: Mapping[str, Mapping[str, Mapping[str, Optional[dict]]]], key: str = "S") -> dict:
    """results[model][budget][split] -> score dict or None (missing/invalid -> 0). ``key``: "S" (causal score)
    or "S_gated" (final score)."""
    vals = []
    for m, by_k in results.items():
        for k, by_s in by_k.items():
            for s, r in by_s.items():
                score = 0.0 if r is None else float(r.get(key, 0.0))
                vals.append(score if math.isfinite(score) else 0.0)
    return {"score": 100.0 * float(np.mean(vals)) if vals else 0.0, "n_cells": len(vals)}
