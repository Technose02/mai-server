#!/bin/bash
# Load gate: can the new build load this profile at all, and what does it declare?
# Spawns the CAPTURED production argv with a different binary (+ optional variant flags) on the
# spare arm port - no gateway, so no KV claims and no catalogue edits.
#   1. prepare:    spawns, prints the load lines, exits (the arm server stays up for step 3)
#   2. measure:    talks to the server prepared by step 1 (tokenize + a completion), then sweeps
#   3. once:       prepare + measure + sweep in one call (a bounded job, nothing left running)
# Usage: probe-load.sh <profile|alias> [--executable <path>] [--variant "<flags>"] [--depth 24576]
#        probe-load.sh <profile|alias> --stage prepare|measure|once [same options]
# Needs: data/argv_<profile>.txt (captured by ab.sh --capture, which costs one gateway load).
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_PROBE" "$@"

profile=${1:?usage: probe-load.sh <profile> [--executable p] [--variant "<flags>"] [--depth n] [--stage prepare|measure|once]}
shift
exe=""; variant=""; depth=24576; stage=once; need_override=""; ctx=""
while [ $# -gt 0 ]; do
  case $1 in
    --executable) exe=$2; shift 2 ;;
    --variant) variant=$2; shift 2 ;;
    --depth) depth=$2; shift 2 ;;
    --stage) stage=$2; shift 2 ;;
    --need-gib) need_override=$2; shift 2 ;;
    --ctx) ctx=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
arm_log() { echo "$LOGS/arm-$profile-${stage/measure/prepare}.log"; }   # measure reads the log prepare wrote

require_profile "$profile" || exit 1
argv_file="$DATA/argv_$profile.txt"
[ -f "$argv_file" ] || { echo "REFUSE: no captured argv ($argv_file). Run: ab.sh $profile --capture"; exit 1; }
declare -a A
read -r -a A < "$argv_file"
[ -n "$exe" ] && A[0]="$exe"
for i in "${!A[@]}"; do [ "${A[$i]}" = "--port" ] && A[$((i+1))]="$ARM_PORT"; done
if [ -n "$ctx" ]; then          # rewrite the captured --ctx-size in place (a duplicate flag would be ambiguous)
  for i in "${!A[@]}"; do [ "${A[$i]}" = "--ctx-size" ] && A[$((i+1))]="$ctx"; done
fi
[ -n "$variant" ] && read -r -a V <<< "$variant" && A+=("${V[@]}")
[ "${VERBOSE:-1}" = 1 ] && A+=("--verbose")     # the buffer/device lines only exist at full verbosity

need=$(pf "$profile" memory)
[ -n "$need_override" ] && echo "NOTE: ladder need overridden to ${need_override} GiB (declared $need is for ctx $(pf "$profile" ctx); a reduced-ctx variant consumes less)" && need="$need_override"
if [ "$stage" = measure ]; then
  # measuring against a server this script prepared: the gates were already passed at prepare
  curl -s --max-time 3 "http://127.0.0.1:$ARM_PORT/health" | grep -q '"status":"ok"' \
    || { echo "REFUSE: nothing healthy on $ARM_PORT to measure against (prepare stage first, or it timed out)"; exit 1; }
else
  assert_no_backend || exit 1
  ladder "${need:-0}" || exit 1
fi

key=""; alias_name=""
for i in "${!A[@]}"; do [ "${A[$i]}" = "--api-key" ] && key="${A[$((i+1))]}"; [ "${A[$i]}" = "--alias" ] && alias_name="${A[$((i+1))]}"; done
auth=(); [ -n "$key" ] && auth=(-H "Authorization: Bearer $key")

if [ "$stage" != measure ]; then
  assert_ports_free || exit 1
  echo "== prepare: ${A[*]:0:3} … (log $(arm_log)) =="
  arm_trap
  setsid timeout -k 10 "${SERVER_TIMEOUT:-600}" "${A[@]}" > "$(arm_log)" 2>&1 &
  CHILD_PGID=$!; own "$CHILD_PGID"
  for _ in $(seq 1 1200); do
    curl -s --max-time 3 "${auth[@]}" "http://127.0.0.1:$ARM_PORT/health" | grep -q '"status":"ok"' && break
    kill -0 "$CHILD_PGID" 2>/dev/null || { echo "DIED during load"; break; }
    sleep 1
  done
  echo "== load lines =="
  grep -E "load_tensors: loading model tensors|offloaded [0-9]+/[0-9]+ layers|model buffer size|llama_context: flash_attn|initializing, n_slots|kv_unified|loaded multimodal|cache_reuse is not|model loaded|GGML_ASSERT|ERROR|not enough memory|device lost" "$(arm_log)" \
    | grep -vE "tensor\[|kv  [0-9]|metadata" | head -22
  echo "== device =="
  grep -E "using device |Vulkan0 : |ROCm : |system_info: " "$(arm_log)" | head -4
  echo "== memory consumed =="
  echo "MemAvailable now $(mem) GiB (was measured before the spawn by the ladder line above)"
  if [ "$stage" = prepare ]; then
    trap - EXIT INT TERM   # deliberately leave it up: it dies after ${SERVER_TIMEOUT:-600}s, or clean-sweep.sh now
    echo "VERDICT: prepared on port $ARM_PORT (pgid $CHILD_PGID, dies by itself after ${SERVER_TIMEOUT:-600}s). Next: probe-load.sh $profile --stage measure"
    exit 0
  fi
fi

if [ "$stage" != prepare ]; then
  prompt_text "$depth" "$DATA/prompt-$profile.txt"
  jq -Rs '{prompt: ., temperature: 0, max_tokens: 128, ignore_eos: true, cache_prompt: false, stream: false}' "$DATA/prompt-$profile.txt" > "$DATA/req-$profile.json"
  # /tokenize wants "content" (server-context.cpp:6404), /completion wants "prompt"
  jq -Rs '{content: ., add_special: true}' "$DATA/prompt-$profile.txt" > "$DATA/tok-$profile.json"
  echo "== tokenize (server /tokenize, content field) =="
  curl -s --max-time 60 "${auth[@]}" -H 'Content-Type: application/json' -d @"$DATA/tok-$profile.json" \
    "http://127.0.0.1:$ARM_PORT/tokenize" | jq -c 'if has("tokens") then {tokens: (.tokens|length)} else . end' 2>/dev/null | head -c 120; echo
  echo "== completion (128 tokens, temp 0) =="
  curl -s --max-time ${REQ_TIMEOUT:-600} "${auth[@]}" -H 'Content-Type: application/json' -d @"$DATA/req-$profile.json" \
    "http://127.0.0.1:$ARM_PORT/completion" | head -c 300; echo
  echo "== errors in the log =="
  grep -icE "device_lost|ErrorDeviceLost|Not enough memory|amdgpu_vm_validate|out of memory|std::bad_alloc|assert" "$(arm_log)"
  if [ "$stage" = measure ]; then echo "VERDICT: measured. Now sweep: clean-sweep.sh"; exit 0; fi
fi

sweep
echo "VERDICT: see the load lines above. model buffer = Vulkan0 (robust) or CPU_Mapped (fragile on Vulkan);"
echo "         zero device lines = load gate passed. Record memory-gib = the MemAvailable delta."
