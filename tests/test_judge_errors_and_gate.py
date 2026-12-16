"""Precision gate arithmetic, and the judge's error contract: artifact errors score 0, infrastructure errors raise."""
import json
import math

import numpy as np
import pytest

from causalih.metrics import aggregate, gate_score, precision_gates
from causalih.validate import ArtifactError
from organizer.evaluator import judge as J


def _res(S=0.5, C=0.9):
    return {"S": S, "C": C, "cells": {"H|action": {"F": 0.6, "n": 20}, "P_A|perm_A": {"F": 0.4, "n": 20},
                                      "H+P_A|action": {"F": 0.5, "n": 20}}}


def test_gates_clip_and_unwritten_variable():
    g = precision_gates({"H": -0.1, "P_A": 0.1, "P_B": float("nan")}, tau=0.2)
    assert g == {"H": 0.0, "P_A": 0.5, "P_B": 0.0}
    assert precision_gates({"H": 0.9, "P_A": 0.2, "P_B": 0.4}, 0.2) == {"H": 1.0, "P_A": 1.0, "P_B": 1.0}


def test_full_gates_reproduce_ungated_score():
    r = gate_score(_res(), {"H": 0.5, "P_A": 0.5, "P_B": 0.5}, tau=0.2)
    assert math.isclose(r["S_gated"], math.sqrt(0.5 * 0.5) * 0.9)


def test_steered_variable_loses_its_credit():
    r = gate_score(_res(), {"H": 0.0, "P_A": 0.3, "P_B": 0.3}, tau=0.2)
    assert r["F_single_gated"] == pytest.approx((0.0 + 0.4) / 2)      # H cell -> 0, P_A cell kept
    assert r["F_joint_gated"] == pytest.approx(0.5 * 0.5)             # joint cell -> mean gate 0.5
    assert r["S_gated"] < 0.5


def test_failed_intervention_stays_zero():
    assert gate_score(_res(S=0.0), {"H": 1, "P_A": 1, "P_B": 1}, 0.2)["S_gated"] == 0.0


def test_aggregate_keys():
    res = {"m": {"4": {"s": {"S": 0.4, "S_gated": 0.1}, "t": None}}}
    assert aggregate(res, key="S")["score"] == pytest.approx(20.0)
    assert aggregate(res, key="S_gated")["score"] == pytest.approx(5.0)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    ev = tmp_path / "eval"
    (ev / "bounds").mkdir(parents=True)
    (ev / "eval_config.json").write_text(json.dumps({"metric_config": {}}))
    (ev / "bounds" / "qwen3-8b.json").write_text(json.dumps({"bounds": {}}))
    monkeypatch.setattr(J, "load_and_validate", lambda *a, **k: ({}, {}, {"n_params": 1}))
    monkeypatch.setattr(J, "load_model", lambda *a, **k: object())
    monkeypatch.setattr(J, "make_builder", lambda *a, **k: object())
    monkeypatch.setattr(J, "load_worlds", lambda *a, **k: {})
    monkeypatch.setattr(J, "read_jsonl", lambda *a, **k: [])
    return tmp_path, ev


def test_artifact_error_scores_zero(fake_env, monkeypatch):
    tmp, ev = fake_env

    def bad(*a, **k):
        raise ArtifactError("codec produced garbage")

    monkeypatch.setattr(J, "evaluate_artifact", bad)
    rec = J.judge(str(tmp / "sub"), str(ev), str(tmp / "o.json"), models=["qwen3-8b"], budgets=[4],
                  splits=["s"], device="cpu")
    assert rec["status"] == "ok" and rec["final_score"] == 0.0
    assert "codec produced garbage" in rec["artifacts"]["qwen3-8b/k4"]["runtime_errors"][0]


def test_infrastructure_error_raises_and_is_recorded(fake_env, monkeypatch):
    tmp, ev = fake_env

    def oom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(J, "evaluate_artifact", oom)
    out = tmp / "o.json"
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        J.judge(str(tmp / "sub"), str(ev), str(out), models=["qwen3-8b"], budgets=[4], splits=["s"], device="cpu")
    rec = json.loads(out.read_text())
    assert rec["status"] == "error" and rec["final_score"] is None and "CUDA" in rec["error"]


def test_gated_score_in_judge(fake_env, monkeypatch):
    tmp, ev = fake_env
    monkeypatch.setattr(J, "evaluate_artifact", lambda *a, **k: np.zeros((0, 4)))
    monkeypatch.setattr(J, "score_artifact", lambda cases, pI, cfg: {**_res(), "diagnostics": {}})
    monkeypatch.setattr(J, "act_fidelity_many", lambda *a, **k: {"4": {
        "_artifact@H": {"precision": 0.0, "n": 5}, "_artifact@P_A": {"precision": 0.4, "n": 5},
        "_artifact@P_B": {"precision": 0.4, "n": 5}, "_artifact@all": {"precision": 0.2, "n": 15}}})
    rec = J.judge(str(tmp / "sub"), str(ev), str(tmp / "o.json"), models=["qwen3-8b"], budgets=[4],
                  splits=["s"], device="cpu")
    assert rec["causal_score"] == pytest.approx(50.0)
    assert rec["final_score"] < rec["causal_score"]
    assert rec["mean_precision"] == pytest.approx(0.2)
