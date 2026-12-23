#!/bin/bash
# Step 0: what is the state, and which branch do we take? Read-only, ~free -g + git + jq.
# Prints the state block and the last VERDICT line the agent must act on.
# Usage: preflight.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"

echo "== memory =="
free -g | awk 'NR==2{a=$7} NR==3{printf "available %d GiB, swap used %d/%d GiB\n", a, $3-$4, $2}'
echo "MemAvailable $(mem) GiB, swap $(swap_pct)% used"

echo "== backends / ports =="
pgrep -a -x llama-server | cut -c1-140 || echo "no llama-server running"
ss -ltnp 2>/dev/null | grep -E ':(8443|11434|11440|11441|11999|11988|11443|18443)\b' || echo "no gateway/backend ports bound"

echo "== checkout and tip =="
git -C "$LLAMA" fetch --quiet origin || echo "WARN: git fetch failed (network?)"
git -C "$LLAMA" status --short | head -5
tip=$(git -C "$LLAMA" rev-parse --short=10 origin/master)
echo "origin/master tip = $tip"
echo "checkout HEAD     = $(git -C "$LLAMA" rev-parse --short=10 HEAD)  ($(git -C "$LLAMA" log -1 --format='%s' | cut -c1-70))"
echo "behind: $(git -C "$LLAMA" rev-list --count HEAD..origin/master) commits"

echo "== builds ledger =="
tail -6 "$LEDGER"

echo "== what the catalogue pins =="
if [ ! -f "$DATA/inventory.tsv" ]; then "$(dirname "${BASH_SOURCE[0]}")/inventory.sh" >/dev/null; fi
cut -f2 "$DATA/inventory.tsv" 2>/dev/null | tail -n +2 | sort | uniq -c | sort -rn | sed 's/^/  /'
echo "active profiles: $(active_profiles | wc -l) (from $CATALOGUE/*.json)"

echo "== the tip's trees =="
tip_sha=${tip:0:10}
tv="$LLAMA/build-vulkan-$tip_sha"; tr_="$LLAMA/build-rocm-$tip_sha"
tree_ok "$tv/bin/llama-server" || echo "  no usable Vulkan tree for $tip_sha"
tree_ok "$tr_/bin/llama-server" || echo "  no usable ROCm tree for $tip_sha"

newest=$(awk -F, 'NR>1 && $2!="" {print $2}' "$LEDGER" 2>/dev/null | tail -1)
pinned=$(cut -f2 "$DATA/inventory.tsv" 2>/dev/null | tail -n +2 | grep -oE '[0-9a-f]{10}' | sort -u | tr '\n' ' ')
echo "newest built sha = ${newest:-none}; catalogue pins = ${pinned:-none}"

echo "== fork pins (profiles whose support lives on an open PR) =="
if [ -f "$FORKS" ] && awk '!/^#/ && NF>2' "$FORKS" | grep -q .; then
  awk -F'\t' '!/^#/ && NF>2 {printf "  %-22s %s @ %s  (%s)\n", $1, $4, substr($5,1,10), $6}' "$FORKS"
  echo "  run fork-check.sh FIRST: a fork build must be migrated to mainline the moment it carries the support"
else
  echo "  none"
fi

echo "== build trees (lifecycle) =="
if [ -f "$DATA/build-status.tsv" ]; then
  awk -F'\t' 'NR>1 {printf "  %-32s %-6s %-20s %s\n", $1, $4, $6, $5}' "$DATA/build-status.tsv" | sed 's|/data0/inference/llama.cpp/||' | head -14
  unref=$(awk -F'\t' 'NR>1 && $6 ~ /^ARCHIVE-CANDIDATE/ {n++} END{print n+0}' "$DATA/build-status.tsv")
  age=$(( ( $(date +%s) - $(stat -c %Y "$DATA/build-status.tsv") ) / 86400 ))
  [ "$age" -ge 1 ] && echo "  WARN: this listing is ${age}d old - re-run builds-audit.sh before trusting it"
  [ "${unref:-0}" -gt 0 ] && echo "  NOTICE: $unref tree(s) unreferenced -> builds-audit.sh --archive (moves them out of reach, never deletes)"
else
  echo "  no data/build-status.tsv yet - run builds-audit.sh"
fi

echo "== verdict =="
case " $pinned " in
  *" $tip_sha "*)
    if [ -x "$tv/bin/llama-server" ] || [ -x "$tr_/bin/llama-server" ]; then
      echo "VERDICT: ALREADY-LATEST - the catalogue already pins the tip ($tip_sha) and a tree for it exists."
      echo "VERDICT: do NOT build. Go to Branch A: ask the operator which profiles to optimise, then A/B configs against the CURRENT executable."
      exit 0
    fi
    echo "VERDICT: NEWER-BUILD-NOT-PINNED - a tree for the tip exists but no profile pins it yet."
    echo "VERDICT: run build.sh (completes the missing backend), then load-gate + A/B before adopting."
    exit 0 ;;
esac
if [ "$newest" = "$tip_sha" ]; then
  echo "VERDICT: NEWER-BUILD-NOT-PINNED - the tip is built ($tip_sha) but the catalogue still pins older builds."
  echo "VERDICT: skip the build, go to the load gate on a target that pins the tip, then A/B."
  exit 0
fi
echo "VERDICT: UPDATE-AVAILABLE - tip $tip_sha is newer than every built sha ($newest)."
echo "VERDICT: Branch B - build.sh $tip_sha, then diff-screen, load gate, A/B, tuning, adoption."
exit 0
