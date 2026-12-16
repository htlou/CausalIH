#!/usr/bin/env bash
# Minimal job queue: each worker pops the next line of JOBS (under flock) and runs it on its GPU.
#   organizer/benchmark_runner/gpu_queue.sh JOBS_FILE GPU LOG        (start one worker per free GPU)
# A job line is a shell command run from the repo root; `#` lines are skipped. Popped jobs are appended to
# JOBS_FILE.taken so the queue can be inspected or resumed.
set -uo pipefail
main() {
  JOBS=$1; GPU=$2; LOG=$3
  while true; do
    job=$(
      flock "$JOBS.lock" bash -c '
        line=$(grep -v "^#" "$0" | grep -v "^[[:space:]]*$" | head -1)
        [ -z "$line" ] && exit 0
        grep -vxF -- "$line" "$0" > "$0.tmp"; mv "$0.tmp" "$0"
        echo "$line" >> "$0.taken"; echo "$line"' "$JOBS"
    )
    [ -z "$job" ] && break
    echo "[start $(date -u +%FT%TZ)] gpu$GPU: $job" >> "$LOG"
    CUDA_VISIBLE_DEVICES=$GPU bash -c "$job"
    echo "[done rc=$? $(date -u +%FT%TZ)] gpu$GPU: $job" >> "$LOG"
  done
  echo "[worker gpu$GPU idle $(date -u +%FT%TZ)]" >> "$LOG"
}
main "$@"
exit $?
