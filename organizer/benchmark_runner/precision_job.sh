#!/usr/bin/env bash
# Localization precision (and act-fidelity) for all reference baselines and frontier-agent submissions of one model,
# on dev single-variable change pairs, one model load:  precision_job.sh qwen3-8b
set -euo pipefail
main() {
  M=$1; B=build/baselines/$M; OUT=build/precision; mkdir -p "$OUT"
  if [ "$M" = qwen3-8b ]; then L=24; SAES="qwen-scope_L24 qwen-chat-karvonen_L27"; else L=14; SAES="llama-scope-8x_L14 llama-chat-andyrdt_L15"; fi
  RL=$(ls -d $B/random_L*_decision | head -1)
  SUBS=(random=$RL dbm=$B/dbm_L${L}_decision_v2 dim=$B/dim_L${L}_decision_v2 das=$B/das_L${L}_decision_v2
        joint_das=$B/joint_das_L${L}_decision_v2 joint_das_multi=$B/joint_das_multi_L${L}_decision_v2multi
        mlp=$B/mlp_L${L}_decision_v2
        llm12h=attempts/codex-astra63-xhigh-2/submission_final llm12h_at8h=attempts/codex-astra63-xhigh-2/submission_at_8h
        llm8h=attempts/codex-astra63-2x8h-1/submission_final)
  for s in $SAES; do SUBS+=("sae_${s%%_L*}=$B/sae_${s}_decision_v2"); done
  python -m organizer.evaluator.act_fidelity --model "$M" --submissions "${SUBS[@]}" --budgets 4,16,64,256 \
    --cases "build/cases/cases.$M.development.jsonl.gz" --worlds build/data/development.worlds.jsonl.gz \
    --bounds "build/bounds_v2/$M.json" --max-cases "${MAX_CASES:-1200}" --out "$OUT/$M.json" > "$OUT/$M.log" 2>&1
  grep "_artifact@all" "$OUT/$M.log"
}
main "$@"
