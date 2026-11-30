#!/bin/bash
# Production-shape A/B: same profile, two llama-server builds, flags copied verbatim from the
# captured production argv, measured at ~24.5 k depth (decode is the metric; a shallow probe is a
# different test). Uses the established harness in /data0/dev/qwen38_flash_next_examination.
# Usage: ab.sh <profile|alias> --capture                       (one gateway load to save the argv)
#        ab.sh <profile|alias> --old <exe> --new <exe> [--arm none|ngram-simple|draft-mtp]
#                  [--gate] [--max-regression 5]
# bench.sh is for config variants; this is for build-vs-build (and the --gate acceptance check).
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_AB" "$@"

profile=${1:?usage: ab.sh <profile> --capture | --old exe --new exe [--arm a] [--gate]}
shift
mode=""; old=""; new=""; arm=""; gate=0; maxreg=5; need_override=""
while [ $# -gt 0 ]; do
  case $1 in
    --capture) mode=capture; shift ;;
    --old) old=$2; shift 2 ;;
    --new) new=$2; shift 2 ;;
    --arm) arm=$2; shift 2 ;;
    --gate) gate=1; shift ;;
    --max-regression) maxreg=$2; shift 2 ;;
    --need-gib) need_override=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
require_profile "$profile" || exit 1
arm_trap
harness="$EXAM/bench_profiles.py"
[ -f "$harness" ] || { echo "REFUSE: $harness not found. Use bench.sh (llama-bench) for build A/B instead."; exit 1; }

need=$(pf "$profile" memory)
[ -n "$need_override" ] && echo "NOTE: ladder need overridden to ${need_override} GiB (declared $need is for ctx $(pf "$profile" ctx))" && need="$need_override"
assert_no_backend || exit 1
ladder "${need:-0}" || exit 1
assert_ports_free || exit 1
cd "$EXAM" || exit 1

if [ "$mode" = capture ]; then
  echo "== capture the production argv (costs ONE gateway load, spare ports, model stays resident) =="
  timeout ${TIMEOUT:-$((T_AB-60))} python3 "$harness" --profile "$profile" --capture
  cp -f "$EXAM/archive/evidence/argv_$profile.txt" "$DATA/argv_$profile.txt" 2>/dev/null \
    && echo "copied -> $DATA/argv_$profile.txt (probe-load.sh reads this)"
  sweep
  exit 0
fi

[ -n "$old" ] && [ -n "$new" ] || { echo "need --old <exe> --new <exe> (or --capture)"; exit 2; }
tree_ok "$(dirname "$(dirname "$old")")/bin/llama-server" || exit 1
tree_ok "$(dirname "$(dirname "$new")")/bin/llama-server" || exit 1

before=$(wc -l < "$EXAM/archive/evidence/bench.csv" 2>/dev/null || echo 0)
run() {
  local exe=$1 label=$2
  local args=(--profile "$profile" --executable "$exe")
  [ -n "$arm" ] && args+=(--arm "$arm")
  [ "$gate" = 1 ] && args+=(--gate --max-regression "$maxreg")
  echo "== $label: $(build_id "$exe") =="
  timeout ${TIMEOUT:-$((T_AB-60))} python3 "$harness" "${args[@]}"
  echo "MemAvailable after: $(mem) GiB"
  sweep || exit 1
}
run "$old" "old"
run "$new" "new"

echo "== the two rows just appended (the harness refuses to compare across backends) =="
tail -n +$((before + 1)) "$EXAM/archive/evidence/bench.csv" | sed 's/^/  /'
tail -n +$((before + 1)) "$EXAM/archive/evidence/bench.csv" | while IFS=, read -r d build exe prof ar dp ds pp note; do
  csv_row "$profile" ab "build-change $ar" "$exe" "$build" "$(pf "$profile" load-mode)" "$(pf "$profile" ctx)" \
    "$(pf "$profile" ctk)" "$(pf "$profile" ctv)" "24576" "" "" "" "" "${dp:-}" "${ds:-}" "${pp:-}" \
    "$(mem)" "$note"
done
echo "== gate semantics: FAIL = decode-prose dropped more than ${maxreg}% against the newest earlier"
echo "   row for the SAME (profile, arm, backend). FAIL stops this build from being adopted."
echo "VERDICT: put the two decode numbers side by side. Adopt (adopt.sh) only if no FAIL and the gate"
echo "         arm (ngram/simple) is re-run for any profile that already ships a speculative arm."
