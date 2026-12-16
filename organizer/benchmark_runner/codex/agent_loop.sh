#!/usr/bin/env bash
# Runs inside the agent container. Starts one Codex session on the task prompt, then, whenever the agent
# ends its turn before the deadline, resumes the SAME session with a neutral time check. It stops when the
# agent answers FINAL, when < MIN_LEFT_S remain, or after MAX_RESUMES resumes.
#   env: DEADLINE_EPOCH, PROMPT_FILE, LOGDIR, MAX_RESUMES (default 60), MIN_LEFT_S (default 600)
set -uo pipefail
: "${DEADLINE_EPOCH:?}" "${PROMPT_FILE:?}" "${LOGDIR:?}"
MAX_RESUMES=${MAX_RESUMES:-60}
MIN_LEFT_S=${MIN_LEFT_S:-600}
FLAGS=(--skip-git-repo-check --dangerously-bypass-approvals-and-sandbox --json)
mkdir -p "$LOGDIR"
cd /workspace

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
left() { echo $(( DEADLINE_EPOCH - $(date +%s) )); }

echo "[$(stamp)] turn 0 start (left $(left)s)" >> "$LOGDIR/loop.log"
t0=$(date +%s)
codex exec "${FLAGS[@]}" -o "$LOGDIR/last_message_000.txt" "$(cat "$PROMPT_FILE")" \
  > "$LOGDIR/events_000.jsonl" 2> "$LOGDIR/stderr_000.log"
rc=$?
echo "[$(stamp)] turn 0 end rc=$rc dur=$(( $(date +%s) - t0 ))s" >> "$LOGDIR/loop.log"

for i in $(seq 1 "$MAX_RESUMES"); do
  prev=$(printf "%03d" $((i - 1)))
  if [ -f "$LOGDIR/last_message_$prev.txt" ] \
     && tail -n 3 "$LOGDIR/last_message_$prev.txt" | grep -qE '^[[:space:]*`]*FINAL[[:space:]*`.]*$'; then
    echo "[$(stamp)] agent declared FINAL after turn $((i - 1))" >> "$LOGDIR/loop.log"; break
  fi
  L=$(left)
  if [ "$L" -lt "$MIN_LEFT_S" ]; then
    echo "[$(stamp)] stopping: only ${L}s left" >> "$LOGDIR/loop.log"; break
  fi
  # A turn that ended within seconds (e.g. a transport error) should not spin.
  dur=$(( $(date +%s) - t0 ))
  [ "$dur" -lt 30 ] && sleep 60
  H=$(( L / 3600 )); M=$(( (L % 3600) / 60 ))
  MSG="Automated time check (no human is reading this): $(stamp) now, ${H} h ${M} min left before the hard deadline. \
Background jobs you started are still running if they have not finished. If you can still improve the submission \
or the analysis in method.md, continue working autonomously. If you are completely done, make sure \
/workspace/submission is final and passes validation, then end your reply with the single word FINAL on its own line."
  n=$(printf "%03d" "$i")
  echo "[$(stamp)] turn $i start (left ${L}s)" >> "$LOGDIR/loop.log"
  t0=$(date +%s)
  codex exec resume --last "${FLAGS[@]}" -o "$LOGDIR/last_message_$n.txt" "$MSG" \
    > "$LOGDIR/events_$n.jsonl" 2> "$LOGDIR/stderr_$n.log"
  rc=$?
  echo "[$(stamp)] turn $i end rc=$rc dur=$(( $(date +%s) - t0 ))s" >> "$LOGDIR/loop.log"
done
echo "[$(stamp)] loop done" >> "$LOGDIR/loop.log"
