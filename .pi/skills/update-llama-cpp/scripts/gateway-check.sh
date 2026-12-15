#!/bin/bash
# Production-shape acceptance: one real request through the gateway, on probe ports, then sweep.
# This is the last step of a cycle - it proves the adopted config serves, not just that the engine loads.
# Usage: gateway-check.sh <profile|alias> [--slot slot-1] [--depth 8192] [--max-tokens 64] [--keep]
# Note: the catalogue DIRECTORY is resolved at compile time (gw-server/src/main.rs:495-497,
# env!("CARGO_MANIFEST_DIR")) but the JSON is read at RUN time by staticmodelconfig::load_profiles
# (verified 2026-11-30) - a catalogue edit needs NO rebuild; rebuild (cargo build --release -p
# gw-server) only if Rust code changed.
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_GW" "$@"

profile=${1:?usage: gateway-check.sh <profile> [--slot slot-1] [--depth n] [--max-tokens n]}
shift
slot=slot-1; depth=8192; maxt=64; keep=0; need_override=""
while [ $# -gt 0 ]; do
  case $1 in
    --slot) slot=$2; shift 2 ;;
    --depth) depth=$2; shift 2 ;;
    --max-tokens) maxt=$2; shift 2 ;;
    --keep) keep=1; shift ;;
    --need-gib) need_override=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
GW_BIN="$REPO/target/release/gw-server"
[ -x "$GW_BIN" ] || { echo "REFUSE: no gateway binary at $GW_BIN (cargo build --release -p gw-server)"; exit 1; }
require_profile "$profile" || exit 1

need=$(pf "$profile" memory)
assert_no_backend || exit 1
[ -n "$need_override" ] && need=$need_override
ladder "${need:-0}" || exit 1
assert_ports_free || exit 1
payload "$(pf "$profile" profile)" "$depth" "$maxt" "$DATA/payload-$profile.json" || exit 1

log="$LOGS/gw-$profile.log"
echo "== gateway on $GPORT, backends $LLM_PORT/$EMB_PORT (log $log) =="
arm_trap
timeout_gw=$((T_GW-60))
setsid timeout -k 10 "$timeout_gw" "$GW_BIN" --port "$GPORT" --host 127.0.0.1 --override-host-ip 127.0.0.1 --no-https \
  --api-key "$BKEY" --log-request-info --memfree-reserve-gib "$RESERVE" \
  --no-default-embedding-startup --no-chatui-model-ensure \
  --llamacpp-llm-port "$LLM_PORT" --llamacpp-embeddings-port "$EMB_PORT" > "$log" 2>&1 &
CHILD_PGID=$!; own "$CHILD_PGID"

body="$DATA/req-$profile.json"
jq --arg m "$(pf "$profile" profile)" '.model=$m' "$DATA/payload-$profile.json" > "$body"
# the gateway needs a moment to bind; a refused connection is not an answer
for _ in $(seq 1 60); do
  code_probe=$(curl -s -o /dev/null --max-time 2 -w '%{http_code}' "http://127.0.0.1:$GPORT/health" 2>/dev/null)
  [ -n "$code_probe" ] && [ "$code_probe" != 000 ] && break
  kill -0 "$CHILD_PGID" 2>/dev/null || { echo "REFUSE: the gateway exited during startup (log $(printf %s "$log"))"; tail -5 "$log"; sweep; exit 1; }
  sleep 1
done
echo "== request to /$slot/api/v1/chat/completions =="
code=$(curl -s --compressed --retry 3 --retry-connrefused --retry-delay 2 --max-time ${REQ_TIMEOUT:-$((T_GW-120))} -o "$DATA/resp-$profile.json" -w '%{http_code}' \
  -H "Authorization: Bearer $BKEY" -H 'Content-Type: application/json' -d @"$body" \
  "http://127.0.0.1:$GPORT/$slot/api/v1/chat/completions")
echo "http $code"
if [ "$code" = 200 ]; then
  jq -r '"model=" + (.model // "?") + "  completion=" + ((.usage.completion_tokens // 0)|tostring) +
        "  prompt=" + ((.usage.prompt_tokens // 0)|tostring) +
        "  total_tps=" + ((.timings.tps // 0) | tostring)' "$DATA/resp-$profile.json" 2>/dev/null \
    || head -c 200 "$DATA/resp-$profile.json"
  got=$(jq -r '.model // ""' "$DATA/resp-$profile.json" 2>/dev/null)
  [ -n "$got" ] && [ "$got" != "$(pf "$profile" profile)" ] && [ "$got" != "$(pf "$profile" aliases | cut -d, -f1)" ] && echo "NOTE: the answer says model=$got, not $profile - the slot route is alias-driven (a slot is a KV identity, not a model selector), so the alias did not resolve to this profile."
else
  head -c 300 "$DATA/resp-$profile.json"; echo
  echo "503 = the memory guard refused (its reason is in the body); 404 = no such slot/profile."
fi
echo "== gateway log lines =="
grep -E "model loaded|Loaded model|KV cache|refus|503|ERROR|memory" "$log" | head -12
exe=$(pf "$profile" executable); bid=$(build_id "$exe" 2>/dev/null)
csv_row "$profile" gateway "acceptance $slot" "$exe" "$bid" \
  "$(pf "$profile" load-mode)" "$(pf "$profile" ctx)" "$(pf "$profile" ctk)" "$(pf "$profile" ctv)" "$depth" \
  "" "" "" "" "" "" "" "$(mem)" "http $code"
if [ "$keep" = 1 ]; then echo "--keep: gateway left running on $GPORT (kill the pgid $CHILD_PGID yourself)"; exit 0; fi
sweep
echo "VERDICT: http 200 with a non-zero completion count = the adopted profile serves on this build."
