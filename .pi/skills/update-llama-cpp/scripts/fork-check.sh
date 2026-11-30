#!/bin/bash
# The fork-pin watchdog: has mainline caught up with a profile that runs on a PR build?
# Read-only, free. Run it every cycle and BEFORE anything else if a profile is fork-pinned.
# Usage: fork-check.sh [--quiet]
# A profile is repoint-able when EITHER the fork commit is an ancestor of origin/master OR
# origin/master's copy of the marker file contains the marker string (the merge may be a rewrite).
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"
quiet=0; [ "${1:-}" = "--quiet" ] && quiet=1

git -C "$LLAMA" fetch --quiet origin 2>/dev/null || echo "WARN: git fetch failed (offline) - origin/master may be stale"
tip=$(git -C "$LLAMA" rev-parse --short=10 origin/master 2>/dev/null)
echo "origin/master tip = ${tip:-?}"
[ -f "$FORKS" ] || { echo "VERDICT: no fork-pinned profile"; exit 0; }
n=$(awk '!/^#/ && NF>2' "$FORKS" | grep -c .)
[ "$n" = 0 ] && { echo "VERDICT: no fork-pinned profile"; exit 0; }

ready=0; still=0
while IFS=$'\t' read -r profile repo branch ref commit why marker; do
  case "$profile" in ''|'#'*) continue ;; esac
  file=${marker%%:*}; pat=${marker#*:}
  printf '\n== %s\n' "$profile"
  printf '   fork   %s %s @ %s\n' "${repo##*/}" "$branch" "${commit:0:10}"
  printf '   why    %s\n' "$why"
  if git -C "$LLAMA" merge-base --is-ancestor "$commit" origin/master 2>/dev/null; then
    echo "   mainline: the fork commit ITSELF is in origin/master"; landed=1
  elif git -C "$LLAMA" grep -q "$pat" "origin/master" -- "$file" 2>/dev/null; then
    echo "   mainline: $file contains '$pat' (merged, possibly rewritten)"; landed=1
  else
    echo "   mainline: NOT there ($file lacks '$pat')"; landed=0
  fi
  pinned=$(pf "$profile" executable 2>/dev/null)
  buildsha=$(basename "$(dirname "$(dirname "$pinned")")" 2>/dev/null | sed 's/.*-//')
  echo "   catalogue pins: ${pinned:-<not in catalogue>}"
  for be in vulkan rocm; do
    t="$LLAMA/build-$be-${commit:0:10}"
    if tree_ok "$t/bin/llama-server" >/dev/null 2>&1; then
      echo "   fork tree: $t  [$(awk -F, -v s="${commit:0:10}" '$2==s {sub(/.*\(/,"",$5); sub(/\).*/,"",$5); print $5}' "$LEDGER" | tail -1)]"
    fi
  done
  if [ "$landed" = 1 ]; then
    echo "   ACTION: repoint $profile to a MAINLINE tree now - adopt.sh --profiles \"$profile\" --new-vulkan <tip tree>"
    echo "           then delete its row from data/forks.tsv and archive build-*-${commit:0:10} (builds-audit.sh)."
    ready=$((ready+1))
  else
    echo "   ACTION: keep it as is; re-check next cycle (do not migrate for a build number)."
    still=$((still+1))
  fi
done < "$FORKS"

echo
if [ "$ready" -gt 0 ]; then
  echo "VERDICT: MAINLINE-READY for $ready fork-pinned profile(s) - migrate them off the fork build before"
  echo "         doing anything else this cycle; a fork build must not outlive its reason."
  exit 3
fi
echo "VERDICT: $still fork-pinned profile(s) still need the fork; nothing to migrate."
exit 0