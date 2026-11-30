#!/bin/bash
# Config-level measurement: llama-bench through the established harness
# (/data0/dev/rust/mai-server-vibe/tools/probes/bench-build.sh) - one variable per run, flags
# defaulting to the profile's own config so the bare run IS the production shape (the baseline row).
# Usage: bench.sh <profile|alias> [--executable <path>] [--tag <name>] [--set KEY=VALUE ...]
#   KEY is a harness knob: NGL FA B UB CTK CTV THREADS DEPTH PP NG TIMEOUT LOGDIR
#   e.g. bench.sh flint-q8-cq8 --set CTK=q4_0 --set CTV=q4_0   (one difference per row)
# Bounded: the harness carries its own timeout and teardown; prints CLEAN.
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_BENCH" "$@"

profile=${1:?usage: bench.sh <profile> [--executable p] [--tag t] [--set KEY=VALUE ...]}
shift
exe=""; tag=""; sets=(); need_override=""
while [ $# -gt 0 ]; do
  case $1 in
    --executable) exe=$2; shift 2 ;;
    --tag) tag=$2; shift 2 ;;
    --set) sets+=("$2"); shift 2 ;;
    --need-gib) need_override=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
require_profile "$profile" || exit 1
[ -n "$exe" ] || exe=$(pf "$profile" executable)
tree=$(dirname "$(dirname "$exe")")
tree_ok "$exe" || exit 1
BIN="$tree/bin/llama-bench"; [ -x "$BIN" ] || { echo "no llama-bench in $tree"; exit 1; }
harness="$REPO/tools/probes/bench-build.sh"; [ -x "$harness" ] || { echo "REFUSE: $harness missing"; exit 1; }

model=$(pf "$profile" model); lm=$(pf "$profile" load-mode); ngl=$(pf "$profile" ngl)
g=$(shard_gib "$model")
if [ "$lm" = mmap ] && [ "${ngl:-99}" != 0 ] && awk "BEGIN{exit !(${g:-0}>60)}" 2>/dev/null; then
  echo "REFUSE: mmap + GPU experts on a ${g} GiB model - refused shape (D60 on Vulkan, fatal on ROCm)"
  exit 1
fi
assert_no_backend || exit 1
need=$(pf "$profile" memory)
if [ -n "$need_override" ]; then
  echo "NOTE: ladder need overridden to ${need_override} GiB (the declared $need is for ctx $(pf "$profile" ctx); this run's ctx is smaller)"
  need=$need_override
fi
ladder "$need" || exit 1

# knobs from the profile, then the caller's --set overrides (one variable at a time)
export NGL="$ngl" FA="${FA:-on}" B="$(pf "$profile" b)" UB="$(pf "$profile" ub)" \
       CTK="$(pf "$profile" ctk)" CTV="$(pf "$profile" ctv)" THREADS="${THREADS:-16}" \
       DEPTH="${DEPTH:-24576}" PP="${PP:-512,2048,8192}" NG="${NG:-128}" \
       TIMEOUT="${TIMEOUT:-600}" LOGDIR="$LOGS"
for kv in "${sets[@]}"; do export "${kv?}"; done
change=$(IFS=/; echo "${sets[*]:-production-shape}")

out="$LOGS/bench-$profile-${tag:-base}.txt"
"$harness" "$BIN" "$model" "$lm" "${tag:-base}" > "$out" 2>&1
rc=$?
echo "== $profile  exe=$(basename "$tree")  lm=$lm  ngl=$ngl ${CTK}/${CTV} depth=$DEPTH  change=$change  rc=$rc =="
grep -E "^tag=|^MemAvailable|^=== device|uma:|rebar:|fp16|bf16|fp4|CLEAN|NOT CLEAN" "$out" | head -10
echo "== errors (want none) =="
grep -nE "ERROR|Error|not enough|Unsupported|assert|out of memory|DeviceLost" "$out" | head -6
echo "== table =="
grep -E '^\| ' "$out" | head -10

# pp512@24576 style rows: take the last "N ± N" number of each row whose test column matches
# test column looks like `pp512 @ d24576`; strip spaces/@ so the pattern is ^pp512d24576$
val() { awk -v pat="$1" 'BEGIN{FS="|"} /^\| /{ for (i=1; i<=NF; i++) { f=$i; gsub(/[ @]/, "", f); if (f ~ pat) { l=$(NF-1); if (match(l, /[0-9]+\.[0-9]+/)) { print substr(l, RSTART, RLENGTH); break } } } }' "$out" | head -1; }
suf=""; [ "${DEPTH:-0}" != 0 ] && suf="d$DEPTH"
pp512=$(val "^pp512${suf}\$"); pp2048=$(val "^pp2048${suf}\$"); pp8192=$(val "^pp8192${suf}\$")
tg=$(val "^tg${NG}${suf}\$")
printf 'pp512 %s  pp2048 %s  pp8192 %s  tg%s %s\n' "${pp512:-?}" "${pp2048:-?}" "${pp8192:-?}" "${NG}" "${tg:-?}"
if [ -z "$pp512$pp2048$pp8192$tg" ]; then
  echo "NOT LOGGED: the run produced no measurement (rc=$rc) - see $out. A Vulkan tree can lose the"
  echo "            device mid-run (vk::DeviceLostError) when one llama-bench invocation runs SEVERAL"
  echo "            tests (each test re-creates its context); re-run with a single PP value."
  exit 1
fi
csv_row "$profile" bench "$change" "$exe" "$(build_id "$exe")" "$lm" "$(pf "$profile" ctx)" \
  "$(pf "$profile" ctk)" "$(pf "$profile" ctv)" "$DEPTH" "${pp512:-}" "${pp2048:-}" "${pp8192:-}" "${tg:-}" \
  "" "" "" "$(mem)" "${tag:-}"
echo "logged -> $SKILL_CSV"
pgrep -x llama-bench >/dev/null && { echo "NOT CLEAN: llama-bench still running"; clean_sweep_hint=1; } || echo CLEAN
echo "VERDICT: compare against the earlier rows of the same profile in $SKILL_CSV (same depth, same"
echo "         backend). Decode is the metric that decides; prefill wins ROCm on the 104 GiB shape only."
