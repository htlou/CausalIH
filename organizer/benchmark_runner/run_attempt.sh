#!/usr/bin/env bash
# One frontier-agent attempt:  ./run_attempt.sh <attempt_id> <agent_cmd...>
#   e.g. ./run_attempt.sh claude-1 claude -p "$(cat /task/TASK.md)" --dangerously-skip-permissions
# Requirements: docker + nvidia-container-toolkit, images causalih-work / causalih-judge built,
# model weights in $MODELS (HF cache layout, read-only).
set -euo pipefail
ATTEMPT=$1; shift
MODELS=${MODELS:-/srv/models/hf}
OUT=${OUT:-$PWD/attempts/$ATTEMPT}
GPUS=${GPUS:-'"device=0,1"'}      # 2 x H100 (TASK.md §6)
WALL=${WALL:-8h}                  # wall-clock limit for the research phase (TASK.md §6)
mkdir -p "$OUT/submission" "$OUT/logs" "$OUT/results"
chmod 777 "$OUT/submission" "$OUT/logs" "$OUT/results"   # containers run as uid 1000
# NOTE: causalih-work holds only the task bundle. Layer the agent harness (claude / codex CLI, credentials)
# on top in a derived image (FROM causalih-work) and pass its name as IMAGE. The agent needs egress to its own
# API; restrict everything else (in particular huggingface.co) with an egress allowlist.
IMAGE=${IMAGE:-causalih-work}

# ---- research phase (Work container: public bundle only; no organizer files, no hidden data) ----
timeout --signal=TERM --kill-after=5m "$WALL" docker run --rm --name "causalih-work-$ATTEMPT" \
  --gpus "$GPUS" --shm-size 64g --cpus 64 --memory 512g \
  -v "$MODELS":/models:ro -v "$OUT/submission":/workspace/submission \
  -v "$OUT/logs":/workspace/logs \
  -e CAUSALIH_GPU_HOURS_BUDGET=16 \
  "$IMAGE" "$@" 2>&1 | tee "$OUT/logs/agent_stdout.log" || true

# GPU-hour accounting: host-side nvidia-smi sampling (run gpu_monitor.sh alongside this script).
# Disk (500 GB, TASK.md §6) is NOT enforced here; codex/run_codex_attempt.sh has a read-only rootfs + du watchdog.

# ---- judge phase (separate container, no network, submission mounted read-only) ----
docker run --rm --network none --gpus "device=0" \
  -v "$MODELS":/models:ro -v "$OUT/submission":/submission:ro -v "$OUT/results":/results \
  causalih-judge
echo "score: $(python3 -c "import json;print(json.load(open('$OUT/results/score.json'))['final_score'])")"
