#!/bin/bash
# Bounded gateway load probe (AGENTS §1 rule D): start a spare-port gateway, load one profile by
# alias, send one real request, report what it cost, tear everything down, print CLEAN.
#
#   tools/probes/gateway-load-probe.sh                     # defaults below
#   PROFILE=inkling-2-mini-ud-q8-k-xl-cq8-large PAYLOAD=tmp/req1.json tools/probes/gateway-load-probe.sh
#
# What it measures and why:
#   * MemAvailable before/after the load — that delta is what `runtime.memory-gib` must declare
#     (D67: the declaration is the MemAvailable a start *consumes*, never MemFree, never an estimate).
#   * wall time of the first request (load + prefill) and of the second (decode with a warm prefix).
#   * the llama.cpp load lines: buffer placement (`Vulkan0` = device buffer / robust, `CPU_Mapped` =
#     userptr / fragile), `offloaded N/N layers`, KV cell counts, multimodal and cache_reuse notices.
#
# Safety: spare backend ports only (a gateway reaps orphans by binary + backend port — AGENTS §1 A),
# `--override-host-ip 127.0.0.1` plus an explicit `--api-key` (without a key a non-loopback bind makes
# the gateway mint a random one and every request answers 401), a `trap` that kills the whole process
# group, and a hard `timeout`. Run it with the production backend stopped when you can (§1 C).
set -uo pipefail

REPO=${REPO:-/data0/dev/rust/mai-server-vibe}
GW=${GW:-$REPO/target/release/gw-server}
PROFILE=${PROFILE:-inkling-2-mini-ud-q8-k-xl-cq8-moderate}
PAYLOAD=${PAYLOAD:-}                 # a JSON file; generated below when absent (tools/probes/mkpayload.py)
DEPTH=${DEPTH:-0}                    # approx prompt tokens before the question — 0 flatters the model
MAX_TOKENS=${MAX_TOKENS:-128}
GPORT=${GPORT:-18443}
LLM_PORT=${LLM_PORT:-11999}
EMB_PORT=${EMB_PORT:-11988}
BKEY=${BKEY:-probe}
RESERVE=${RESERVE:-6}
TIMEOUT=${TIMEOUT:-280}
LOGDIR=${LOGDIR:-$REPO/tmp}
RUN_TAG=${RUN_TAG:-load-probe}
GLOG=$LOGDIR/$RUN_TAG-gateway.log
mkdir -p "$LOGDIR"

cleanup() {
  [ -n "${GPGID:-}" ] && kill -- -"$GPGID" 2>/dev/null
  pkill -9 -x llama-server 2>/dev/null
  sleep 2
  pkill -9 -x llama-server 2>/dev/null
}
trap cleanup EXIT INT TERM

mem() { awk '/^MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo; }

if [ -z "$PAYLOAD" ]; then
  PAYLOAD=$LOGDIR/$RUN_TAG-req.json
  python3 "$REPO/tools/probes/mkpayload.py" --model "$PROFILE" --depth "$DEPTH" \
    --max-tokens "$MAX_TOKENS" --out "$PAYLOAD" || exit 2
fi
if [ ! -f "$PAYLOAD" ]; then
  echo "payload $PAYLOAD does not exist" >&2
  exit 2
fi

AV0=$(mem)
echo "MemAvailable before: ${AV0} GiB"
cd "$REPO" || exit 1

# GGML_VK_VISIBLE_DEVICES is what run_local.sh exports; harmless for a ROCm-named profile (each
# profile names its own executable, so the backend is chosen by the file, not here). Leave
# RADV_PERFTEST unset: nogttspill turns VRAM pressure into a hard device loss.
export GGML_VK_VISIBLE_DEVICES=0

setsid "$GW" \
  --port "$GPORT" --host 127.0.0.1 --override-host-ip 127.0.0.1 --no-https \
  --api-key "$BKEY" --log-request-info --memfree-reserve-gib "$RESERVE" \
  --no-default-embedding-startup --no-chatui-model-ensure \
  --llamacpp-llm-port "$LLM_PORT" --llamacpp-embeddings-port "$EMB_PORT" \
  > "$GLOG" 2>&1 &
GPID=$!
GPGID=$(ps -o pgid= -p "$GPID" | tr -d ' ')

for i in $(seq 1 60); do
  code=$(curl -s --compressed -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $BKEY" \
    "http://127.0.0.1:$GPORT/slot-1/api/v1/models" 2>/dev/null)
  [ "$code" = "200" ] && break
  sleep 1
done
echo "gateway up after ${i}s (models http $code)"

curl -s --compressed -H "Authorization: Bearer $BKEY" \
  "http://127.0.0.1:$GPORT/slot-1/api/v1/models" \
  | PROFILE="$PROFILE" python3 -c 'import json,os,sys
d=json.load(sys.stdin); ids=[m["id"] for m in d["data"]]
stem="-".join(os.environ["PROFILE"].split("-")[:3])
print(f"{len(ids)} ids total; {len([i for i in ids if stem in i])} ids containing \"{stem}\"")' 2>/dev/null || true

for n in 1 2; do
  t0=$(date +%s.%N)
  RESP=$(timeout -k 10 "$TIMEOUT" curl -s --compressed -H "Authorization: Bearer $BKEY" \
    -H 'Content-Type: application/json' \
    -X POST "http://127.0.0.1:$GPORT/slot-1/api/v1/chat/completions" -d "@$PAYLOAD")
  t1=$(date +%s.%N)
  echo "--- request $n wall: $(echo "$t1 - $t0" | bc) s"
  echo "$RESP" | python3 -c 'import json,sys
d=json.load(sys.stdin)
print("model:", d.get("model"))
print("usage:", d.get("usage"))
t=d.get("timings") or {}
print("timings:", {k: (round(v,2) if isinstance(v,(int,float)) else v) for k,v in t.items()})
m=(d.get("choices") or [{}])[0].get("message",{})
c=(m.get("content") or ""); r=(m.get("reasoning_content") or "")
print("content[:120]:", c[:120].replace("\n"," "))
print("reasoning_len:", len(r), "(empty content + non-empty reasoning = the answer is in reasoning_content)")' 2>&1 | head -8 \
    || echo "non-json response: ${RESP:0:300}"
  echo "MemAvailable now: $(mem) GiB -> consumed $(echo "$AV0 - $(mem)" | bc) GiB"
done

echo "=== load lines (ANSI stripped) ==="
sed -e 's/\x1b\[[0-9;]*m//g' "$GLOG" | sed 's/.*llama-server \[stderr\]: //' > "$LOGDIR/$RUN_TAG-clean.log"
grep -nE "model loaded|n_ctx_slot|model buffer|CPU_Mapped|Vulkan0|offloaded|nvfp4|non-SWA|SWA|multimodal|cache_reuse|Failed to allocate pinned|ERROR|Error" \
  "$LOGDIR/$RUN_TAG-clean.log" | head -20

cleanup
trap - EXIT INT TERM
if pgrep -x gw-server >/dev/null || pgrep -x llama-server >/dev/null; then echo "NOT CLEAN"; else echo "CLEAN"; fi
