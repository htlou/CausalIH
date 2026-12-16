#!/usr/bin/env bash
# Score a finished attempt's frozen submission on the host (same code + versions as the judge image).
#   GPU=5 organizer/benchmark_runner/codex/score_attempt.sh attempts/codex-astra63-xhigh-2
#   SUB=<attempt>/submission_at_8h RESULTS=<attempt>/results_8h GPU=5 ... (score an intermediate snapshot)
# Writes <attempt>/results/{validate.txt, score_hidden.json, score_dev.json, actfid_*.json}.
set -euo pipefail
main() {
  A=${1%/}
  SUB=${SUB:-$A/submission_final}   # e.g. SUB=$A/submission_at_8h RESULTS=$A/results_8h
  R=${RESULTS:-$A/results}
  mkdir -p "$R"
  export CUDA_VISIBLE_DEVICES=${GPU:?set GPU}
  export CAUSALIH_HF_CACHES=${CAUSALIH_HF_CACHES:-/srv/share/huggingface/hub:$HOME/.cache/huggingface/hub}
  python -m causalih.validate_cli "$SUB" 2>&1 | tee "$R/validate.txt"
  python -m organizer.evaluator.judge --submission "$SUB" --eval-dir dist/judge_eval --out "$R/score_hidden.json" \
    2>&1 | tee "$R/judge_hidden.log"
  python -m organizer.evaluator.judge --submission "$SUB" --eval-dir build/eval_v2 --out "$R/score_dev.json" \
    --splits development 2>&1 | tee "$R/judge_dev.log"
  for M in qwen3-8b llama3.1-8b; do
    for K in ${ACTFID_BUDGETS:-16 64}; do
      [ -f "$SUB/artifacts/$M/k$K/manifest.json" ] || continue
      python -m organizer.evaluator.act_fidelity --model "$M" --artifact "$SUB/artifacts/$M/k$K" \
        --cases "build/cases/cases.$M.development.jsonl.gz" --worlds build/data/development.worlds.jsonl.gz \
        --bounds "build/bounds_v2/$M.json" --budget "$K" --out "$R/actfid_${M}_k$K.json" 2>&1 | tail -6 \
        | tee -a "$R/actfid.log" || true
    done
  done
}
main "$@"
exit $?
