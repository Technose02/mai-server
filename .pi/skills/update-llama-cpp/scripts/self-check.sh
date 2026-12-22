#!/bin/bash
# Does this skill still describe reality? Checks the paths, harnesses and tools it depends on,
# refreshes the profile inventory, and prints the actions the skill needs. Read-only except that it
# may run inventory.sh (which only writes the skill's own data/).
# Usage: self-check.sh [--no-inventory] [--inventory-max-age-days 7]
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_SELF" "$@"

fails=0; warns=0
say() { printf '%-6s %s\n' "$1" "$2"; }
chk_path() { if [ -e "$1" ]; then say PASS "$2: $1"; else say FAIL "$2: missing $1"; fails=$((fails+1)); fi; }
chk_exec() { if [ -x "$1" ]; then say PASS "$2: $1"; else say FAIL "$2: not executable $1"; fails=$((fails+1)); fi; }
need_tool() { if command -v "$1" >/dev/null 2>&1; then say PASS "tool: $1 ($(command -v "$1"))"; else say WARN "tool: $1 not on PATH"; warns=$((warns+1)); fi; }

chk_path "$REPO" "repo"
chk_path "$LLAMA" "llama.cpp checkout"
chk_path "$CATALOGUE" "profile catalogue"
chk_path "$LEDGER" "builds ledger"
chk_exec "$LLAMA/build_vulkan_versioned.sh" "build script (vulkan)"
chk_exec "$LLAMA/build_rocm_versioned.sh" "build script (rocm)"
chk_exec "$REPO/target/release/gw-server" "gateway binary (needed by probe-load.sh)"
chk_path "$EXAM/bench_profiles.py" "gateway-spawned A/B harness"
chk_path "$EXAM/archive/evidence/bench.csv" "bench ledger (regression baseline)"
chk_exec "$REPO/tools/probes/bench-build.sh" "llama-bench wrapper"
chk_path "$REPO/tools/probes/mkpayload.py" "payload writer (its validation is useful)"
chk_path "$EXAM/adopt_build.py" "catalogue re-pointer"
need_tool jq; need_tool git; need_tool cmake; need_tool ninja; need_tool hipconfig; need_tool rocm-smi
need_tool python3; need_tool cargo; need_tool ss; need_tool timeout

rows=$(awk 'NR>1' "$LEDGER" 2>/dev/null | grep -c .)
say PASS "builds ledger rows: $rows"
cut -f2 "$LEDGER" 2>/dev/null | sort -u | sed 's/^/       /'

# Every deterministic step is a file in scripts/ and every script named in SKILL.md must exist,
# be executable and parse. A step that only exists as prose in SKILL.md is a step someone will
# improvise at 3 a.m. - so this check fails loudly instead.
here=$(dirname "${BASH_SOURCE[0]}")
say PASS "scripts present: $(ls "$here"/*.sh 2>/dev/null | wc -l)"
for s in "$here"/*.sh; do
  bash -n "$s" 2>/dev/null || { say FAIL "syntax: $s"; fails=$((fails+1)); }
  [ -x "$s" ] || { say FAIL "not executable: $s"; fails=$((fails+1)); }
done
for want in $(grep -oE '`[a-z-]+\.sh' "$SKILL_DIR/SKILL.md" | tr -d '`' | sort -u); do
  [ -f "$here/$want" ] || { say FAIL "SKILL.md names $want, but scripts/$want is missing"; fails=$((fails+1)); }
done
say PASS "SKILL.md-referenced scripts all exist"

# Inventory: refresh if missing or older than the threshold.
age_days=7; [ "${1:-}" = "--inventory-max-age-days" ] && age_days=${2:-7}
if [ "${1:-}" != "--no-inventory" ]; then
  if [ ! -f "$DATA/inventory.tsv" ] || [ $(( $(date +%s) - $(stat -c %Y "$DATA/inventory.tsv") )) -gt $((age_days*86400)) ]; then
    say WARN "inventory missing or older than ${age_days}d - refreshing"
    "$(dirname "${BASH_SOURCE[0]}")/inventory.sh" || { say FAIL "inventory.sh failed"; fails=$((fails+1)); }
  else
    n=$(($(wc -l < "$DATA/inventory.tsv") - 1))
    say PASS "inventory current ($n profiles, $DATA/inventory.tsv)"
  fi
fi

if [ -f "$DATA/inventory.tsv" ]; then
  drift=$(awk -F'\t' 'NR>1 && $22!="ok" {print "       drift: `" $1 "` - " $22}' "$DATA/inventory.tsv")
  [ -n "$drift" ] && { say WARN "catalogue drift:"; echo "$drift"; warns=$((warns+1)); }
  for t in $(targets); do
    st=$(awk -F'\t' -v p="$t" '$1==p {print $2}' "$DATA/targets.tsv" 2>/dev/null)
    case "$st" in
      IN-CATALOGUE*) say PASS "target $t: in catalogue" ;;
      *) say WARN "target $t: NOT in catalogue - a new config must be added (or the target is blocked; see references/kolibri.md)"; warns=$((warns+1)) ;;
    esac
  done
  cand=$(awk -F'\t' '$2 ~ /^CANDIDATE/ {print "       candidate: " $1 " " $2}' "$DATA/targets.tsv" 2>/dev/null)
  [ -n "$cand" ] && { say WARN "active catalogue profiles not on the named-target list (still IN SCOPE every cycle):"; echo "$cand"; warns=$((warns+1)); }
  missing_exe=$(awk -F'\t' 'NR>1 && $15=="" {print "       no executable: `" $1 "`"}' "$DATA/inventory.tsv")
  [ -n "$missing_exe" ] && { echo "$missing_exe"; warns=$((warns+1)); }
fi

# Which active catalogue profiles have no speed history yet? (all active profiles are in scope)
if [ -f "$DATA/inventory.tsv" ]; then
  history_scope=$(cut -f1 "$DATA/inventory.tsv" | tail -n +2)
else
  history_scope=$(targets)
fi
for t in $history_scope; do
  esc=$(sed 's/[.[\*^$]/\\&/g' <<<"$t")
  abhist=0; [ -f "$EXAM/archive/evidence/bench.csv" ] && grep -qE "^[^,]*,[^,]*,[^,]*,$esc," "$EXAM/archive/evidence/bench.csv" 2>/dev/null && abhist=1
  [ "$abhist" = 0 ] && grep -qE "^[^,]*,${esc},bench," "$SKILL_CSV" 2>/dev/null && abhist=2
  case $abhist in
    0) say WARN "active profile $t has no bench rows - it is in scope every cycle; capture the current build's numbers before any A/B"; warns=$((warns+1)) ;;
    1) say PASS "profile $t: has an A/B baseline in the examination ledger" ;;
    2) say PASS "profile $t: has a llama-bench row in data/bench-log.csv (no A/B baseline yet)" ;;
  esac
done

# Pinned trees: complete and self-contained?
if [ "${DEEP:-0}" = "1" ] && [ -f "$DATA/inventory.tsv" ]; then
  cut -f2 "$DATA/inventory.tsv" | tail -n +2 | sort -u | while read -r b; do
    [ -n "$b" ] && tree_ok "$LLAMA/$b/bin/llama-server" || warns=$((warns+1))
  done
fi

echo
echo "self-check: $fails FAIL, $warns WARN"
if [ "$fails" -gt 0 ]; then
  echo "SKILL UPDATE NEEDED: a path this skill names has moved - fix the constant in scripts/lib.sh or SKILL.md."
  exit 1
fi
echo "Actions worth acting on (from the WARN lines): refresh inventory after a catalogue change, add a config for a NOT-IN-CATALOGUE target, capture baselines for targets with no bench rows."
