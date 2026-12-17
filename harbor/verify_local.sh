#!/usr/bin/env bash
# Run the CausalIH Harbor verifier by hand on one pinned GPU, the way Harbor's separate verifier runs it:
# a fresh container from the task image, no network, tests/ at /tests, the agent's submission at
# /workspace/submission, the resources of [verifier.environment], and the reward in /logs/verifier.
#
#   GPU=5 harbor/verify_local.sh SUBMISSION_DIR OUT_DIR [IMAGE]
#
# Harbor's local Docker provider requests GPUs by count, which takes the lowest-numbered cards; on a shared
# host this script pins the card instead. IMAGE defaults to causalih-harbor:0.1.0, built from
# harbor/causal-ih/environment (docker build -t causalih-harbor:0.1.0 harbor/causal-ih/environment).
set -euo pipefail
SUB=$(realpath -e "$1"); OUT=$(realpath -m "$2"); IMAGE=${3:-causalih-harbor:0.1.0}
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:?set GPU to one idle card}}
TESTS=$(realpath -e "$(dirname "$0")/causal-ih/tests")
mkdir -p "$OUT"
t0=$(date +%s)
set +e
docker run --rm --name "causalih-harbor-verify-$$" --user 0:0 --network none --gpus "\"device=$GPU\"" \
  --cpus 16 --memory 128g -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$TESTS:/tests:ro" -v "$SUB:/workspace/submission:ro" -v "$OUT:/logs/verifier" \
  "$IMAGE" bash /tests/test.sh > "$OUT/test.log" 2>&1
rc=$?
set -e
echo "verifier rc=$rc after $(( $(date +%s) - t0 )) s; reward: $(cat "$OUT/reward.json" 2>/dev/null || echo none)" | tee -a "$OUT/test.log"
exit $rc
