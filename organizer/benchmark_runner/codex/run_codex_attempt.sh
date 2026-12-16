#!/usr/bin/env bash
# One Codex (ChatGPT-subscription) attempt on the CausalIH Work bundle.
#   GPUS=0,3 WALL_H=8 organizer/benchmark_runner/codex/run_codex_attempt.sh codex-astra63-1
#
# Rootless docker: in-container root == the host user, so files land owned by us and auth.json (0600) is readable.
# Isolation: the agent container sees only the public bundle (dist/public bind-mounted read-only at /task), the two
# locked model repos (read-only), and its own /workspace. It sits on an --internal docker network; the only
# way out is an allowlisting CONNECT proxy (chatgpt.com / openai.com) that logs every attempt.
# Credentials: a copy of ~/.codex/auth.json WITHOUT the refresh token, so the attempt can never rotate the
# host's refresh token (the access token must stay valid for the whole run; checked below).
set -euo pipefail
# The whole body is one function, so bash has parsed all of it before running anything (editing this file
# while an attempt is in flight can no longer change the running attempt).
main() {
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
ATTEMPT=$1
GPUS=${GPUS:?set GPUS, e.g. 0,3}
WALL_H=${WALL_H:-8}    # TASK.md §6: 2 x H100, 8 h, 500 GB
MODEL=${MODEL:-gpt-6.3-astra}
EFFORT=${EFFORT:-xhigh}
QWEN_HUB=${QWEN_HUB:-$HOME/.cache/huggingface/hub}          # each must hold the full snapshot at the locked revision
LLAMA_HUB=${LLAMA_HUB:-/srv/share/huggingface/hub}
IMAGE=${IMAGE:-causalih-work-codex:pilot}
PROMPT_SRC=${PROMPT_SRC:-$HERE/prompt.md}
DISK_GB=${DISK_GB:-500}   # cap on everything under /workspace; checked every minute, exceeding it stops the attempt
TMP_GB=${TMP_GB:-32}      # rootfs is read-only; /tmp is a tmpfs of this size (counts against --memory)
NET=causalih-noinet
PROXY=causalih-egress-$ATTEMPT
AGENT=causalih-agent-$ATTEMPT
OUT=$ROOT/attempts/$ATTEMPT
NGPU=$(awk -F, '{print NF}' <<<"$GPUS")

# ---- preflight: both locked snapshots complete (weights + tokenizer), else fail before spending anything ----
python3 - "$ROOT/public/models.lock.json" "$QWEN_HUB" "$LLAMA_HUB" <<'EOF2'
import json, os, sys
lock = json.load(open(sys.argv[1]))["models"]
for key, hub in (("qwen3-8b", sys.argv[2]), ("llama3.1-8b", sys.argv[3])):
    m = lock[key]
    snap = os.path.join(hub, "models--" + m["hf_id"].replace("/", "--"), "snapshots", m["revision"])
    need = ["config.json", "model.safetensors.index.json", "tokenizer_config.json", "tokenizer.json"]
    miss = [f for f in need if not os.path.exists(os.path.join(snap, f))]
    idx = json.load(open(os.path.join(snap, "model.safetensors.index.json"))) if not miss else {"weight_map": {}}
    miss += [f for f in set(idx["weight_map"].values()) if not os.path.exists(os.path.join(snap, f))]
    if miss:
        sys.exit(f"preflight: {key} snapshot {snap} incomplete: {miss}")
    print(f"preflight ok: {key} {snap}")
EOF2

[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"/{workspace/submission,logs,codex_home}
DEADLINE=$(( $(date +%s) + WALL_H * 3600 ))
DEADLINE_ISO=$(date -u -d "@$DEADLINE" +%Y-%m-%dT%H:%M:%SZ)

# ---- credentials (no refresh token) + agent config ----
python3 - "$HOME/.codex/auth.json" "$OUT/codex_home/auth.json" "$DEADLINE" <<'EOF'
import base64, json, os, sys
src, dst, deadline = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(src))
tok = d["tokens"]["access_token"]
p = tok.split(".")[1]; p += "=" * (-len(p) % 4)
exp = json.loads(base64.urlsafe_b64decode(p))["exp"]
if exp < deadline + 3600:
    sys.exit(f"access token expires {exp}, before deadline+1h {deadline + 3600}; refresh host login first")
d["tokens"]["refresh_token"] = ""
fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(d, f)
EOF
cat > "$OUT/codex_home/config.toml" <<EOF
model = "$MODEL"
model_reasoning_effort = "$EFFORT"
approval_policy = "never"
sandbox_mode = "danger-full-access"
web_search = "disabled"
EOF

# ---- prompt ----
sed -e "s/@DEADLINE@/$DEADLINE_ISO/g" -e "s/@WALL_H@/$WALL_H/g" -e "s/@NGPU@/$NGPU/g" \
    -e "s/@DISK_GB@/$DISK_GB/g" -e "s/@TMP_GB@/$TMP_GB/g" \
    "$PROMPT_SRC" > "$OUT/prompt.md"

# ---- egress: internal network + allowlisting proxy ----
docker network inspect "$NET" >/dev/null 2>&1 || docker network create --internal "$NET" >/dev/null
docker run -d --rm --name "$PROXY" --user 0:0 \
  -v "$HERE/egress_proxy.py":/p.py:ro -v "$OUT/logs":/logs \
  causalih-work:pilot python -u /p.py --log /logs/egress.log --allow chatgpt.com,openai.com >/dev/null
docker network connect "$NET" "$PROXY"

cat > "$OUT/attempt.json" <<EOF
{"attempt": "$ATTEMPT", "model": "$MODEL", "effort": "$EFFORT", "gpus": "$GPUS", "wall_h": $WALL_H, "disk_gb": $DISK_GB,
 "start": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "deadline": "$DEADLINE_ISO", "image": "$IMAGE",
 "codex_version": "$(docker run --rm "$IMAGE" codex --version 2>/dev/null)"}
EOF

# ---- research phase ----
docker run -d --init --name "$AGENT" --network "$NET" \
  --gpus "\"device=$GPUS\"" --shm-size 64g --cpus 48 --memory 384g \
  --read-only --tmpfs "/tmp:rw,exec,nosuid,size=${TMP_GB}g" --tmpfs /var/tmp:rw,nosuid,size=4g \
  --user 0:0 -v "$ROOT/dist/public":/task:ro \
  -v "$QWEN_HUB/models--Qwen--Qwen3-8B":/models/models--Qwen--Qwen3-8B:ro \
  -v "$LLAMA_HUB/models--meta-llama--Llama-3.1-8B-Instruct":/models/models--meta-llama--Llama-3.1-8B-Instruct:ro \
  -v "$OUT/workspace":/workspace -v "$OUT/codex_home":/codex_home -v "$OUT/logs":/agent_logs \
  -v "$OUT/prompt.md":/agent/prompt.md:ro \
  -e HOME=/workspace -e CODEX_HOME=/codex_home \
  -e HTTPS_PROXY="http://$PROXY:3128" -e HTTP_PROXY="http://$PROXY:3128" \
  -e https_proxy="http://$PROXY:3128" -e http_proxy="http://$PROXY:3128" -e NO_PROXY=localhost,127.0.0.1 \
  -e DEADLINE_EPOCH="$DEADLINE" -e PROMPT_FILE=/agent/prompt.md -e LOGDIR=/agent_logs \
  -e CAUSALIH_GPU_HOURS_BUDGET=$(( NGPU * WALL_H )) \
  "$IMAGE" /opt/agent_loop.sh >/dev/null
echo "[$(date -u +%FT%TZ)] started $AGENT, deadline $DEADLINE_ISO" | tee -a "$OUT/logs/host.log"

# supervise (deadline + disk cap), then stop, collect logs and freeze the submission
"$HERE/supervise_attempt.sh" "$ATTEMPT"
}
main "$@"
exit $?
