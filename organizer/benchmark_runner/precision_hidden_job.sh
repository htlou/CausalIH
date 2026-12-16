#!/usr/bin/env bash
# Localization precision on the hidden splits (same 1,200-pair sample as the judge) for submissions that have
# hidden scores:  precision_hidden_job.sh qwen3-8b
set -euo pipefail
main() {
  M=$1; B=build/baselines/$M; OUT=build/precision; mkdir -p "$OUT"
  if [ "$M" = qwen3-8b ]; then L=24; else L=14; fi
  SUBS=(joint_das=$B/joint_das_L${L}_decision_v2 mlp=$B/mlp_L${L}_decision_v2
        llm12h=attempts/codex-astra63-xhigh-2/submission_final llm12h_at8h=attempts/codex-astra63-xhigh-2/submission_at_8h
        llm8h=attempts/codex-astra63-2x8h-1/submission_final)
  for S in hidden_iid hidden_ood_templates hidden_ood_domains; do
    python -m organizer.evaluator.act_fidelity --model "$M" --submissions "${SUBS[@]}" --budgets 4,16,64,256 \
      --cases "build/cases/cases.$M.$S.jsonl.gz" --worlds "build/data/$S.worlds.jsonl.gz" \
      --bounds "build/bounds_v2/$M.json" --max-cases "${MAX_CASES:-1200}" --out "$OUT/$M.$S.json" > "$OUT/$M.$S.log" 2>&1
  done
}
main "$@"
