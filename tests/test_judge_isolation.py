"""The judge must never execute submission code and must survive invalid artifacts."""
import json
import os

from organizer.evaluator import judge as J


def test_invalid_submission_scores_zero_and_src_not_executed(tmp_path, monkeypatch):
    sub = tmp_path / "submission"
    marker = tmp_path / "PWNED"
    (sub / "src").mkdir(parents=True)
    evil = f"open({str(marker)!r}, 'w').write('x')\n"
    for name in ("__init__.py", "evil.py", "sitecustomize.py", "causalih.py"):
        (sub / "src" / name).write_text(evil)
    (sub / "method.md").write_text("# method\nnothing")
    for m in ("qwen3-8b", "llama3.1-8b"):
        for k in (4, 16, 64, 256):
            d = sub / "artifacts" / m / f"k{k}"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text("{\"schema_version\": \"causalih-codec/1\"}")
            (d / "features.safetensors").write_bytes(b"\x80\x04K\x01.")   # a pickle, not safetensors
    ev = tmp_path / "eval"
    ev.mkdir()
    (ev / "eval_config.json").write_text(json.dumps({"metric_config": {"tau_change": 0.25, "tau_keep": 0.1,
                                                                       "max_other": 0.5, "min_cell": 16}}))

    def no_model(*a, **k):
        raise AssertionError("model must not be loaded when no artifact is valid")

    monkeypatch.setattr(J, "load_model", no_model)
    out = tmp_path / "score.json"
    rec = J.judge(str(sub), str(ev), str(out), models=["qwen3-8b", "llama3.1-8b"])
    assert rec["final_score"] == 0.0
    assert all(v["status"] == "invalid" for v in rec["artifacts"].values())
    assert not marker.exists()
    assert "nothing" in rec["method_md"]
    assert not any("submission" in p for p in __import__("sys").path)
