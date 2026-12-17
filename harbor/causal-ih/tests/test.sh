#!/bin/bash
# Verifier: run the fixed CausalIH judge on the submitted artifacts against the hidden splits, then write the reward.
# The judge reads only artifacts/**/manifest.json and features.safetensors after strict validation and never executes
# submitted code. A grader-side failure (e.g. CUDA OOM) exits non-zero without a reward instead of scoring 0.
set -uo pipefail
mkdir -p /logs/verifier
export PYTHONPATH=/tests/judge CAUSALIH_MODELS_LOCK=/tests/judge/models.lock.json \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=/models CAUSALIH_HF_CACHES=/models
cd /tests
python -m organizer.evaluator.judge --submission /workspace/submission --eval-dir /tests/eval \
    --lock /tests/judge/models.lock.json --out /logs/verifier/score.json
rc=$?
python - <<'PY' || exit 1
import json, sys
r = json.load(open("/logs/verifier/score.json"))
if r.get("status") != "ok" or r.get("final_score") is None:
    sys.exit(f"judge status {r.get('status')!r}: no score")
reward = {"reward": r["final_score"] / 100.0, "causal_score": r["causal_score"] / 100.0}
if isinstance(r.get("mean_precision"), (int, float)):
    reward["mean_precision"] = r["mean_precision"]
json.dump(reward, open("/logs/verifier/reward.json", "w"))
print("reward", reward)
PY
exit $rc
