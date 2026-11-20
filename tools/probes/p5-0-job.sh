#!/usr/bin/env bash
# P5.0 detour probe, packaged as a **bounded dispatched job** (operator rule, 2026-11-11:
# a live probe must start from one tool call and be dead when that call returns; never a
# long-running experiment in the background while the agent keeps working).
#
# Hard cap: the whole job runs under `timeout --signal=TERM --kill-after=15 <JOB_CAP>`.
# TERM lands on this shell -> the EXIT trap kills the gateway's whole process group and any
# llama-server serving OUR backend ports (11999/11998 - never 11440/11441, never the
# operator's 11442), waits for the ports to free, and prints a CLEAN/DIRTY line.
#
# D20 is about the gateway (no wall-clock timeouts on load/save/restore). The caps here are on
# the *harness*, which is what the operator asked for: if a phase is still running when the cap
# fires, the run ends and the jsonl keeps whatever it got.
set -uo pipefail
cd /data0/dev/rust/mai-server-vibe

GWPORT=${GWPORT:-11543}
LLMP=11999
EMHP=11998
KEY=***
A=${A:-qwen3.8-27b-thinking-swift15-gsq-rco-iq3-small}
# tried in order: first B candidate that answers one turn wins the detour
B=${B:-qwen3.8-27b-byteshaped-small,qwen3.8-27b-medium-thinking-gsq-rco-iq3-small}
A_TURNS=${A_TURNS:-3}
B_TURNS=${B_TURNS:-2}
DRIVER_CAP=${DRIVER_CAP:-250}
RUN_TAG=${RUN_TAG:-0b}

TS=$(date -u +%Y%m%dT%H%M%SZ)
GWLOG=logs/gateway-p5-0$RUN_TAG-$TS.log
OUT=logs/kvprobe-p5-0$RUN_TAG-$TS.jsonl
KVDIR=$PWD/target/debug/kvprobe-p5-0$RUN_TAG
mkdir -p logs "$KVDIR"
echo "job start $(date -u +%FT%TZ) · gw http://127.0.0.1:$GWPORT · backend $LLMP/$EMHP · store $KVDIR"
echo "log $GWLOG · turns $OUT"

probe_pids() { # llama-server processes serving our backend ports
    for p in $(pgrep -x llama-server 2>/dev/null); do
        if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qE -- "--port ($LLMP|$EMHP)( |$)"; then
            echo "$p"
        fi
    done
}

teardown() {
    local sig=${1:-TERM} p
    # the gateway was started with setsid: its pid is its process-group id, so this takes the
    # gateway and every backend it spawned with one signal
    [[ -n "${GWPID:-}" ]] && kill -"$sig" -"$GWPID" 2>/dev/null
    for p in $(probe_pids); do kill -"$sig" "$p" 2>/dev/null; done
}

cleanup() {
    teardown TERM
    for _ in $(seq 1 25); do
        if ! pgrep -x gw-server >/dev/null 2>&1 && [ -z "$(probe_pids)" ]; then break; fi
        sleep 1
    done
    teardown KILL
    for _ in $(seq 1 10); do
        if ! pgrep -x gw-server >/dev/null 2>&1 && [ -z "$(probe_pids)" ]; then break; fi
        sleep 1
    done
    local left; left=$(pgrep -x gw-server | tr '\n' ' ')
    local lb; lb=$(probe_pids | tr '\n' ' ')
    echo "TEARDOWN after ${SECONDS}s: gateway procs [${left:-none}] backend procs [${lb:-none}]"
    if [ -z "$left" ] && [ -z "$lb" ]; then echo "CLEAN"; else echo "DIRTY"; fi
}
trap cleanup EXIT INT TERM

export LLAMA_SERVER_SLOTS_DEBUG=1 LLAMA_SERVER_SLOTS_N_DIFF=40
setsid ./target/debug/gw-server \
    --port "$GWPORT" --override-host-ip 127.0.0.1 --no-https \
    --api-key "$KEY" --log-request-info --rocm \
    --llamacpp-llm-port "$LLMP" --llamacpp-embeddings-port "$EMHP" \
    --no-default-embedding-startup --no-chatui-model-ensure \
    --kv-cache-persistence-location "$KVDIR" \
    --kv-cache-min-tokens 512 > "$GWLOG" 2>&1 < /dev/null &
GWPID=$!

# readiness: the gateway listens after it has read the agent configurations
ready=no
for _ in $(seq 1 60); do
    if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$GWPORT/v1/models"; then ready=yes; break; fi
    sleep 1
done
echo "gateway pid $GWPID ready=$ready after ${SECONDS}s"
[ "$ready" = yes ] || exit 1

timeout -k 5 "$DRIVER_CAP" python3 kvprobe-p5-0.py \
    --base "http://127.0.0.1:$GWPORT" --key "$KEY" --llm-port "$LLMP" --out "$OUT" \
    --a "$A" --b "$B" --a-turns "$A_TURNS" --b-turns "$B_TURNS"
echo "driver exit=$? at ${SECONDS}s"

echo "=== kv-save / kv-restore / manifest ==="
grep -aoE "kv-(save|restore)[^$]*" "$GWLOG" | cut -c1-200 | head
echo "=== llama-server prompt-eval per completion ==="
grep -a "prompt eval time" "$GWLOG" | grep -aoE "[0-9.]+ ms / +[0-9]+ tokens" | head -20
echo "=== deaths / give-ups / asserts / 503 ==="
grep -aoE "(GGML_ASSERT\([^)]*\)|died [0-9]+ times in a row|error serving requested model '[^']*'|-> 503[^ ]*)" "$GWLOG" | sort | uniq -c | head
echo "=== store ==="
ls -l "$KVDIR" | tail -8
