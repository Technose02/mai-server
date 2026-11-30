#!/bin/bash
# Fork builds: a profile whose engine support exists only on an open PR is pinned to a build of the
# PR's head commit, built here as its own versioned tree. Nothing is merged, nothing is pulled, the
# checkout's HEAD is never moved, and no other model is affected.
# Usage: fork-build.sh <profile> [vulkan|rocm|both] [--dry-run]
#        fork-build.sh --list
# Reads data/forks.tsv:  profile  repo  branch  ref  commit  why  mainline-marker(file:grep)
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_BUILD" "$@"

[ -f "$FORKS" ] || { echo "no $FORKS (nothing fork-pinned)"; exit 0; }
if [ "${1:-}" = "--list" ]; then
  awk -F'\t' '!/^#/ && NF>2 {printf "%-22s %-10s %s  (%s)\n", $1, substr($5,1,10), $7, $6}' "$FORKS"
  exit 0
fi
profile=${1:?usage: fork-build.sh <profile> [vulkan|rocm|both] [--dry-run]}; shift
backend=${1:-both}; case $backend in --*) backend=both ;; *) shift ;; esac
extra="$*"
row=$(awk -F'\t' -v p="$profile" '!/^#/ && $1==p' "$FORKS")
[ -n "$row" ] || { echo "REFUSE: $profile is not in $FORKS - a fork build is only for a profile whose support lives on an open PR"; exit 1; }
repo=$(echo "$row" | cut -f2); branch=$(echo "$row" | cut -f3); ref=$(echo "$row" | cut -f4)
want=$(echo "$row" | cut -f5); why=$(echo "$row" | cut -f6)

echo "== $profile -> $repo $branch"
echo "   wanted commit $want"
echo "   $why"

# Fetch the branch into a private ref namespace: creates no branch, moves no HEAD, changes no file.
have=$(git -C "$LLAMA" rev-parse "$ref" 2>/dev/null)
if [ "$have" != "$want" ]; then
  echo ".. fetching $branch into $ref (read-only for the working tree)"
  git -C "$LLAMA" fetch --no-tags "$repo" "$branch:$ref" >>"$LOGS/fork-fetch.log" 2>&1 \
    || { echo "FAIL: fetch failed (log $LOGS/fork-fetch.log)"; exit 1; }
  have=$(git -C "$LLAMA" rev-parse "$ref" 2>/dev/null)
fi
[ "$have" = "$want" ] || { echo "FAIL: $ref is $have, expected $want - update data/forks.tsv if the PR was force-pushed"; exit 1; }
sha=$(git -C "$LLAMA" rev-parse --short=10 "$ref")
head=$(git -C "$LLAMA" rev-parse --short=10 HEAD)
[ "$sha" = "$head" ] && echo "WARN: the fork commit IS the checkout's HEAD - the versioned build script will use it as-is"
echo "   local ref $ref = $sha"
git -C "$LLAMA" log --oneline -1 "$ref" | sed 's/^/   /'

echo "== build $backend"
"$(dirname "${BASH_SOURCE[0]}")/build.sh" "$sha" "$backend" $extra
rc=$?
echo
echo "NOTE: this tree serves ONLY $profile. Never point another profile at it (see SKILL.md, rails):"
echo "      a fork build is an exception with a named owner, not a general build upgrade."
echo "NOTICE: $profile stays FORK-PINNED until mainline carries the support - fork-check.sh says when."
exit $rc