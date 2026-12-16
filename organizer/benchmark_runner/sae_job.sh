#!/usr/bin/env bash
# Train one SAE reference baseline (all budgets, decision site, v2 bounds) and score it on the full dev split.
#   organizer/benchmark_runner/sae_job.sh MODEL SAE LAYER [SPLITS]
set -euo pipefail
main() {
  M=$1; SAE=$2; L=$3; SPLITS=${4:-development}
  OUT=build/baselines/$M/sae_${SAE}_L${L}_decision_v2
  mkdir -p "$OUT"
  if [ ! -f "$OUT/artifacts/$M/k256/manifest.json" ]; then
    python -m organizer.reference.sae_baseline --model "$M" --sae "$SAE" --layer "$L" --position decision \
      --bounds "build/bounds_v2/{model}.json" --out "$OUT" 2>&1 | tee "$OUT/train.log"
  fi
  TAG=$(echo "$SPLITS" | tr ',' '+')_w0
  python -m organizer.evaluator.judge --submission "$OUT" --eval-dir build/eval_v2 --out "$OUT/score_$TAG.json" \
    --models "$M" --splits "$SPLITS" --budgets 4,16,64,256 2>&1 | tee "$OUT/judge_$TAG.log"
}
main "$@"
exit $?
