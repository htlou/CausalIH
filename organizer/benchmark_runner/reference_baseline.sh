#!/usr/bin/env bash
# Train one reference baseline (all budgets) and score it with the judge code path.
#   organizer/benchmark_runner/reference_baseline.sh MODEL METHOD LAYER POSITION STEPS SPLITS MAX_WORLDS
# e.g. ... qwen3-8b joint_das 21 decision 600 development 256
# env: BUDGETS, OUT_SUFFIX, BOUNDS_DIR, EVAL_DIR, EXTRA (extra layers), SEED, LR
set -euo pipefail
M=$1; METHOD=$2; LAYER=$3; POS=$4; STEPS=${5:-300}; SPLITS=${6:-development}; MAXW=${7:-0}
BUDGETS=${BUDGETS:-4,16,64,256}
OUT=build/baselines/$M/${METHOD}_L${LAYER}_${POS}${OUT_SUFFIX:-}
mkdir -p "$OUT"
LASTK=${BUDGETS##*,}
if [ ! -f "$OUT/artifacts/$M/k$LASTK/manifest.json" ]; then
  python public/baselines/run_baseline.py --model "$M" --method "$METHOD" --layer "$LAYER" --position "$POS" \
    --worlds build/data/discovery.worlds.jsonl.gz --bounds "${BOUNDS_DIR:-build/bounds}/$M.json" \
    --pairs-cache "build/train_cases/$M.disc768.jsonl.gz" --steps "$STEPS" --budgets "$BUDGETS" ${EXTRA:+--extra-layers $EXTRA} ${SEED:+--seed $SEED} ${LR:+--lr $LR} --out "$OUT" 2>&1 | tee "$OUT/train.log"
fi
TAG=$(echo "$SPLITS" | tr ',' '+')_w${MAXW}
python -m organizer.evaluator.judge --submission "$OUT" --eval-dir "${EVAL_DIR:-build/eval_pilot}" --out "$OUT/score_$TAG.json" \
  --models "$M" --splits "$SPLITS" --budgets "$BUDGETS" --max-worlds "$MAXW" 2>&1 | tee "$OUT/judge_$TAG.log"
