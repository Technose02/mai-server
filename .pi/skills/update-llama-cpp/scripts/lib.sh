#!/bin/bash
# Shared helpers for the update-llama-cpp skill. Source it:  . "$(dirname "$0")/lib.sh"
# Everything here is shell + jq; nothing loads weights.
set -uo pipefail

REPO=${REPO:-/data0/dev/rust/mai-server-vibe}
LLAMA=${LLAMA:-/data0/inference/llama.cpp}
EXAM=${EXAM:-/data0/dev/qwen38_flash_next_examination}
CATALOGUE="$REPO/staticmodelconfig/static_config_files"
LEDGER="$LLAMA/builds.csv"
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA=${SKILL_DATA:-$SKILL_DIR/data}
LOGS="$DATA/logs"
# Trees proven unreferenced are MOVED here, never deleted (the maintainer removes them later). Nothing
# in the catalogue or in data/forks.tsv may point into this directory.
ARCHIVE=${ARCHIVE:-$LLAMA/../llama.cpp-archive}
FORKS=${FORKS:-$DATA/forks.tsv}
SKILL_CSV="$DATA/bench-log.csv"
mkdir -p "$LOGS" 2>/dev/null

# Default important-profile list. inventory.sh keeps data/targets.tsv in sync with the catalogue,
# and that file wins over this default.
TARGETS_DEFAULT="bge-m3 flint-q8-cq8 inkling-2-mini-gsq-rco-iq3-cq8 inkling-2-mini-ud-q8-k-xl-cq8 inkling-2-mini-uncensored-ad-q4-k-cq8 kolibri-1.1-q8-cq8 muse-glimmer-1.5-30b-ud-q4-k-xl-262k-cq8 muse-glimmer-1.5-30b-ud-q4-k-xl-1m-cq8 muse-glimmer-1.5-30b-q8-0-1m-cq8 muse-glimmer-1.5-30b-uncensored-ud-q4-k-xl-262k-cq8 muse-glimmer-1.5-30b-uncensored-ud-q4-k-xl-1m-cq8 muse-glimmer-1.5-30b-uncensored-q8-0-1m-cq8 nemochonk-nano-95b-ud-q4-k-xl-1m-cq8 nemochonk-nano-95b-ud-q4-k-xl-262k-cq8 nemochonk-nano-95b-ud-q8-k-xl-1m-cq8 qwen3.8-27b-byteshaped-cq8 qwen3.8-27b-gsq-rco-iq3-cq8 qwen3.8-27b-swift15-gsq-rco-iq3-cq8 qwen3.8-27b-ud-q4-k-xl-cq8 qwen3.8-27b-ud-q4-k-xl qwen3.8-27b-ud-q8-k-xl qwen3.8-27b-uncensored-q4-k-p-cq8 qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 qwen3-embedding-8B qwen4-35b-a3b-gsq-rco-iq3-xxs-cq8 qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8 ternary-bonsai-2.5-27b-q2-0-mtp"
targets() {
  if [ -f "$DATA/targets.tsv" ]; then
    awk -F'\t' '$2 ~ /IN-CATALOGUE|NOT-IN-CATALOGUE/ {print $1}' "$DATA/targets.tsv"
  else
    echo $TARGETS_DEFAULT
  fi
}

# Probe identity: never the production ports (a gateway reaps orphans by binary + backend port).
GPORT=${GPORT:-18443}; LLM_PORT=${LLM_PORT:-11999}; EMB_PORT=${EMB_PORT:-11988}; ARM_PORT=${ARM_PORT:-11443}
BKEY=${BKEY:-probe}; RESERVE=${RESERVE:-6}

# Every script re-execs itself under `timeout`, so no step can run unbounded even
# when the caller forgets. SKILL_TIMEOUT overrides the cap; exit 124 means it fired.
T_READ=120; T_SELF=600; T_BUILD=1800; T_AB=1500; T_PROBE=900; T_BENCH=600; T_GW=900
guard_self() {                 # guard_self <cap-seconds> "$@"   (call before parsing args)
  local cap=${SKILL_TIMEOUT:-$1} exe
  shift
  if [ "${SKILL_TIMEOUT_APPLIED:-0}" != 1 ]; then
    exe=$(readlink -f "$0"); export SKILL_TIMEOUT_APPLIED=1
    exec timeout -k 15 "$cap" bash "$exe" "$@"
  fi
}
run_timeout() {                # run_timeout <cap> <cmd...> - 124 is reported, never swallowed
  local cap=$1; shift
  timeout -k 10 "$cap" "$@"
}
arm_trap() { trap 'sweep' EXIT INT TERM; }

mem() { awk '/^MemAvailable/{printf "%.2f", $2/1048576}' /proc/meminfo; }
swap_pct() { awk 'NR==3{if($2>0) printf "%.0f", ($3-$4)/$2*100; else print 0}' /proc/meminfo; }

# The memory ladder. Refuses a weights-loading step that cannot fit; compiling is never refused.
ladder() {
  local need=${1:-0} av sp
  av=$(mem); sp=$(swap_pct)
  echo "MemAvailable ${av} GiB, swap ${sp}% used"
  if awk "BEGIN{exit !($sp>=90)}"; then echo "LADDER: refuse - swap ${sp}% used"; return 1; fi
  if awk "BEGIN{exit !($av<12)}"; then echo "LADDER: refuse - under 12 GiB available, load nothing"; return 1; fi
  if awk "BEGIN{exit !($av < $need + 10)}"; then
    echo "LADDER: refuse - this load needs ~${need} GiB of declaration plus margin; only ${av} GiB available"
    return 1
  fi
  echo "LADDER: ok"; return 0
}

# One GPU stack at a time: nothing serving weights while a probe loads.
assert_no_backend() {
  if pgrep -x llama-server >/dev/null; then
    if [ "${ALLOW_CONCURRENT:-0}" = "1" ]; then
      echo "WARN: llama-server is running and ALLOW_CONCURRENT=1 - the measured device-loss shape:"
      pgrep -a -x llama-server | cut -c1-140; return 0
    fi
    echo "REFUSE: a llama-server is serving. Stop it (the operator starts/stops services), or set"
    echo "        ALLOW_CONCURRENT=1 only for a probe whose GPU footprint is tiny."
    pgrep -a -x llama-server | cut -c1-140; return 1
  fi
  echo "one-GPU-stack: clear"
}

port_free() { ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$1\$"; }
assert_ports_free() {
  local p
  for p in "$GPORT" "$LLM_PORT" "$EMB_PORT" "$ARM_PORT"; do
    port_free "$p" || { echo "REFUSE: port $p is in use - pick another (never 11440/11441/8443)"; return 1; }
  done
  echo "ports free: $GPORT $LLM_PORT $EMB_PORT $ARM_PORT"
}

# Teardown. Only kills what this skill started: the recorded process group/pids, and anything
# listening on the probe ports. Never a blanket `pkill -f` (that matches this script's own command
# line), and never a process on a production port (11440/11441/8443) - the operator's gateway
# could be running with no model loaded, and killing it would be invisible damage.
OWNED="$DATA/owned.txt"
own() { mkdir -p "$DATA"; echo "$*" >> "$OWNED"; echo "owned pid $*"; }
listening_on() { ss -ltnp 2>/dev/null | grep -oE "pid=[0-9]+" | grep -oE '[0-9]+' | sort -u; }
kill_probe_listeners() {
  local pid cmd
  for pid in $(listening_on); do
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    case $cmd in
      *llama-server*|*gw-server*)
        case $cmd in *"--port $ARM_PORT"*|*"--port $LLM_PORT"*|*"--port $EMB_PORT"*|*"--port $GPORT"*)
          kill -9 "$pid" 2>/dev/null ;;
        esac ;;
    esac
  done
}
sweep() {
  [ -n "${CHILD_PGID:-}" ] && kill -- -"$CHILD_PGID" 2>/dev/null
  if [ -f "$OWNED" ]; then
    while read -r p; do [ -n "$p" ] && { kill -- -"$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; }; done < "$OWNED"
    rm -f "$OWNED"
  fi
  kill_probe_listeners
  pkill -9 -x llama-bench 2>/dev/null
  sleep 2
  kill_probe_listeners
  sleep 1
  local left=0 pid cmd
  for pid in $(listening_on); do
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    case $cmd in *llama-server*|*gw-server*) case $cmd in *"--port $ARM_PORT"*|*"--port $LLM_PORT"*|*"--port $EMB_PORT"*|*"--port $GPORT"*) left=1 ;; esac ;; esac
  done
  pgrep -x llama-bench >/dev/null && left=1
  if [ "$left" = 1 ]; then
    echo "NOT CLEAN"; pgrep -a -x llama-server 2>/dev/null | cut -c1-140; pgrep -a -x gw-server 2>/dev/null | cut -c1-140
    return 1
  fi
  echo "CLEAN"; return 0
}

require_profile() {           # require_profile <key|alias>  - the guard every per-profile step starts with
  local f; f=$(catalog_file "$1")
  [ -n "$f" ] || { echo "REFUSE: '$1' is not in the catalogue - run inventory.sh and check data/inventory.tsv"; return 1; }
}

catalog_file() {            # catalog_file <profile-key|alias|file-stem>
  local name=$1
  [ -f "$CATALOGUE/$name.json" ] && { echo "$CATALOGUE/$name.json"; return 0; }
  jq -l --arg n "$name" 'select(.profile==$n or ((.aliases // []) | index($n) != null))' \
    "$CATALOGUE"/*.json 2>/dev/null | head -1
}

pf() {                      # pf <profile|alias> <field>
  local f=${2:-}
  local q
  case $f in
    model)     q='.model["model-path"] // (if (.model|type)=="string" then .model else "" end)' ;;
    mmproj)    q='.model["mmproj-path"] // ""' ;;
    draft)     q='.model["model-draft"] // ""' ;;
    lora)      q='.model["lora-path"] // ""' ;;
    lora-scale) q='.model["lora-scale"] // "1.0"' ;;
    executable) q='.backend.config.executable // ""' ;;
    build)     q='(.backend.config.executable // "" | split("/") | .[-3] // "")' ;;
    backend)   q='((.backend.config.executable // "") | ascii_downcase | if test("rocm") then "rocm" else "vulkan" end)' ;;
    ctx)       q='.runtime["ctx-size"] // 262144' ;;
    load-mode) q='.runtime["load-mode"] // "mlock"' ;;
    ctk)       q='.runtime["cache-type-k"] // "q8_0"' ;;
    ctv)       q='.runtime["cache-type-v"] // "q8_0"' ;;
    ngl)       q='.runtime["n-gpu-layers"] // 99' ;;
    b)         q='.runtime["batch-size"] // 2048' ;;
    ub)        q='.runtime["ubatch-size"] // 512' ;;
    spec)      q='.runtime["spec-type"] // ""' ;;
    spec-n)    q='.runtime["spec-draft-n-max"] // ""' ;;
    memory)    q='.runtime["memory-gib"] // 0' ;;
    aliases)   q='(.aliases // []) | map(.name) | join(",")' ;;
    alias-n)   q='(.aliases // []) | length' ;;
    caps)      q='(.capabilities // []) | join(",")' ;;
    cpu-moe)   q='.runtime."cpu-moe" // false' ;;
    cache-ram) q='.runtime."cache-ram" // ""' ;;
    nctx-shift) q='.runtime."no-context-shift" // false' ;;
    tensor-overrides) q='(.runtime."tensor-overrides" // []) | if type=="array" then length else 1 end' ;;
    prio)      q='.runtime.prio // ""' ;;
    embeddings) q='.runtime.embeddings // false' ;;
    vocab-type) q='."vocab-type" // ""' ;;
    temp)      q='."request-defaults".temperature // ""' ;;
    top-k)     q='."request-defaults"."top-k" // ""' ;;
    top-p)     q='."request-defaults"."top-p" // ""' ;;
    reasoning) q='."request-defaults".reasoning // ""' ;;
    profile)   q='.profile // ""' ;;
    *) echo "pf: unknown field $f"; return 1 ;;
  esac
  local file; file=$(catalog_file "$1") || { echo "profile not in catalogue: $1"; return 1; }
  [ -n "$file" ] || { echo "profile not in catalogue: $1"; return 1; }
  jq -r "$q" "$file"
}

sha10_of() { basename "$1" | sed -E 's/.*-([0-9a-f]{10})$/\1/'; }
build_id() { "$1" --version 2>&1 | tr '\n' ' ' | sed -E 's/.*(build ([0-9]+), commit ([0-9a-f]+)).*/b\2-\3/'; }

# A tree is usable only if it is complete AND self-contained (a stale tree resolves libllama
# into a deleted sibling build, which is a silent wrong-library run).
tree_ok() {                 # tree_ok <path>/bin/llama-server
  local exe=$1 d l out=0
  [ -x "$exe" ] || { echo "incomplete tree (no executable): $exe"; return 2; }
  d=$(dirname "$(dirname "$exe")")
  for l in $(ldd "$exe" 2>/dev/null | awk '/lib(llama|ggml|mtmd)/{print $3}'); do
    case "$l" in "$d"*) ;; *) echo "NOT self-contained: $l resolves outside $d"; out=1 ;; esac
  done
  [ "$out" = 0 ] || return 3
  echo "tree ok: $d ($(build_id "$d/bin/llama-server"))"
}

shard_gib() {               # shard_gib <model-path>  (a split GGUF's shard 1 is ~10 MB - size the whole set)
  local m=$1 dir base bytes
  [ -n "$m" ] && [ -f "$m" ] || { echo "?"; return 1; }
  dir=$(dirname "$m"); base=$(basename "$m")
  # A split GGUF names its shards "<stem>-00001-of-00004.gguf": drop the index so the glob
  # catches the whole set (shard 1 alone is ~10 MB and would read as a tiny model).
  stem=$(printf '%s' "${base%.gguf*}" | sed -E 's/-[0-9]{3,6}-of-[0-9]{3,6}$//')
  bytes=$(find "$dir" -maxdepth 1 \( -name "$base" -o -name "$stem"*.gguf* \) -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')
  awk "BEGIN{printf \"%.1f\", $bytes/1073741824}"
}

# Chat body as a FILE: inlining a big body through -d "$(…)" truncates it (the gateway then answers
# "error deserializing payload … trailing characters").
prompt_text() {              # prompt_text <approx-tokens> <out.txt>  - for /tokenize and /completion
  local depth=$1 out=$2
  jq -rn --argjson n "$depth" '"Explain in detail how a unified-memory APU schedules mixture-of-experts inference, keeps the KV cache resident, and survives concurrent desktop workloads. " * (($n/25)|floor)' > "$out"
}

payload() {                 # payload <model-id> <depth-tokens> <max-tokens> <out.json>
  jq -n --arg model "$1" --argjson depth "${2:-24576}" --argjson maxt "${3:-128}" '{
    model: $model,
    messages: [{role:"user", content:
      ( ([range(0; ($depth/24|floor))] | map("Explain in detail how a unified-memory APU schedules mixture-of-experts inference: bandwidth, kernel occupancy, page residency and prefill behaviour. ") | join(""))
      + "\n\nSummarise the answer in five bullet points.") }],
    max_tokens: $maxt, temperature: 0, stream: false
  }' > "$4" && echo "payload $1 depth~$2 -> $4"
}

csv_init() {
  [ -f "$SKILL_CSV" ] || echo 'date,profile,kind,change,executable,build,load_mode,ctx,ctk,ctv,depth,pp512,pp2048,pp8192,tg128,decode_prose,decode_structured,prefill_tps,mem_gib_used,note' > "$SKILL_CSV"
}
# Positional, 20 fields, in the header's order. Never pass a comma-joined string.
csv_row() {
  csv_init
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$(date +%F)" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" \
    "${10}" "${11}" "${12}" "${13}" "${14}" "${15}" "${16}" "${17}" "${18}" "${19}" >> "$SKILL_CSV"
}
