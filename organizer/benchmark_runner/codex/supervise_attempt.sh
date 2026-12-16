#!/usr/bin/env bash
# Supervise a running Codex attempt until it finishes, hits its deadline or exceeds its disk cap; then stop it,
# collect logs and freeze the submission. run_codex_attempt.sh ends by calling this; if the launcher died, re-attach:
#   organizer/benchmark_runner/codex/supervise_attempt.sh codex-astra63-2x8h-1
# Deadline and disk cap come from <attempt>/attempt.json.
# No `set -e` on purpose: a transient failure (e.g. du racing a file the agent deletes) must not end supervision.
set -uo pipefail
main() {
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
ATTEMPT=$1
OUT=$ROOT/attempts/$ATTEMPT
AGENT=causalih-agent-$ATTEMPT
PROXY=causalih-egress-$ATTEMPT
read -r DEADLINE DISK_GB < <(python3 - "$OUT/attempt.json" <<'EOF'
import datetime as dt, json, sys
a = json.load(open(sys.argv[1]))
t = dt.datetime.strptime(a["deadline"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
print(int(t.timestamp()), a.get("disk_gb", 500))
EOF
)
[ -n "${DEADLINE:-}" ] || { echo "cannot read deadline from $OUT/attempt.json"; return 1; }
echo "[$(date -u +%FT%TZ)] supervising $AGENT (deadline $(date -u -d "@$DEADLINE" +%FT%TZ), disk cap $DISK_GB GB)" \
  | tee -a "$OUT/logs/host.log"

# No root here, so no real quota (XFS project quotas need an admin): du every minute, warn at 90 %, stop above the cap.
REASON=deadline; LIMIT=$(( DISK_GB * 1024 ** 3 )); WARNED=0
[ -e "$OUT/workspace/DISK_QUOTA_WARNING.txt" ] && WARNED=1
while [ "$(docker inspect -f '{{.State.Running}}' "$AGENT" 2>/dev/null)" = "true" ]; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && break
  USED=$(du -sxb "$OUT/workspace" 2>/dev/null | cut -f1)
  case "$USED" in ''|*[!0-9]*) sleep 60; continue ;; esac
  echo "$(date -u +%FT%TZ) $USED" >> "$OUT/logs/disk_usage.log"
  if [ "$USED" -gt "$LIMIT" ]; then
    REASON=disk_limit
    echo "[$(date -u +%FT%TZ)] DISK LIMIT: /workspace uses $(( USED / 1024 ** 3 )) GB > $DISK_GB GB" | tee -a "$OUT/logs/host.log"
    break
  fi
  if [ "$WARNED" = 0 ] && [ "$USED" -gt $(( LIMIT / 10 * 9 )) ]; then
    WARNED=1
    printf 'WARNING %s: /workspace uses %d GB of its %d GB cap. Above the cap the attempt is stopped immediately.\n' \
      "$(date -u +%FT%TZ)" $(( USED / 1024 ** 3 )) "$DISK_GB" > "$OUT/workspace/DISK_QUOTA_WARNING.txt"
    echo "[$(date -u +%FT%TZ)] disk warning at $(( USED / 1024 ** 3 )) GB" | tee -a "$OUT/logs/host.log"
  fi
  sleep 60
done
[ "$REASON" = deadline ] && [ "$(date +%s)" -lt "$DEADLINE" ] && REASON=agent_finished
echo "$REASON" > "$OUT/logs/stop_reason"
echo "[$(date -u +%FT%TZ)] stopping ($REASON)" | tee -a "$OUT/logs/host.log"
docker stop -t 30 "$AGENT" >/dev/null 2>&1
docker logs "$AGENT" > "$OUT/logs/container.log" 2>&1
docker rm "$AGENT" >/dev/null 2>&1
docker stop "$PROXY" >/dev/null 2>&1
if [ -e "$OUT/submission_final" ]; then
  echo "[$(date -u +%FT%TZ)] $OUT/submission_final already exists; not overwritten" | tee -a "$OUT/logs/host.log"
else
  cp -a "$OUT/workspace/submission" "$OUT/submission_final" && chmod -R a-w "$OUT/submission_final"
  echo "[$(date -u +%FT%TZ)] frozen -> $OUT/submission_final" | tee -a "$OUT/logs/host.log"
fi
}
main "$@"
exit $?
