#!/bin/bash
# Step B2: build versioned trees. Never in-place, never upstream build_vulkan.sh/build_rocm.sh.
# Compiling is never the memory constraint, so no ladder gate here.
# Usage: build.sh <sha10> [vulkan|rocm|both] [--dry-run] [--no-fetch]
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_BUILD" "$@"

sha=${1:?usage: build.sh <sha10> [vulkan|rocm|both] [--dry-run] [--no-fetch]}
backends=${2:-both}
extra=""
shift 2 2>/dev/null || true
for a in "$@"; do case $a in --dry-run|--no-fetch) extra="$extra $a" ;; esac; done
timeout_build=${BUILD_TIMEOUT:-1500}

build_one() {
  local be=$1
  local tree="$LLAMA/build-$be-$sha"
  echo "== $be / $sha =="
  if tree_ok "$tree/bin/llama-server"; then
    echo "SKIP: complete and self-contained already. Idempotent - do NOT rebuild in place."
    return 0
  fi
  local log="$LOGS/build-$be-$sha.log"
  # The versioned script refuses to touch a tree that exists without bin/llama-server (exit 2) and
  # tells you to rm -rf it. Do that for it - but only when nothing is compiling into it and only for
  # a tree that has no executable (a complete tree is never deleted).
  if [ -d "$tree" ] && [ ! -x "$tree/bin/llama-server" ]; then
    if pgrep -f "build-$be-$sha" >/dev/null 2>&1; then
      echo "FAIL: $tree is incomplete AND something is still building into it (pgrep build-$be-$sha) - let it finish or stop it, then re-run"; return 1
    fi
    echo ".. removing incomplete tree (no bin/llama-server): $tree"
    rm -rf "$tree"
  fi
  # shellcheck disable=SC2086
  timeout "$timeout_build" "$LLAMA/build_${be}_versioned.sh" $extra "$sha" > "$log" 2>&1
  local rc=$?
  tail -25 "$log"
  if echo "$extra" | grep -q -- '--dry-run'; then echo "dry run - nothing was built (the cmake lines above are what would run)"; return 0; fi
  [ "$rc" = 124 ] && { echo "TIMEOUT after ${timeout_build}s (log $log) - re-run the same command (it resumes into the same tree name)"; return 1; }
  tree_ok "$tree/bin/llama-server" || { echo "FAIL: tree unusable (exit 2 = deleted, re-run the script)"; return 1; }
  awk -F, -v s="$sha" '$2==s' "$LEDGER" | tail -1
  return 0
}

rc=0
case $backends in
  vulkan) build_one vulkan || rc=1 ;;
  rocm)   build_one rocm   || rc=1 ;;
  both)   build_one vulkan || rc=1; build_one rocm || rc=1 ;;
  *) echo "unknown backend $backends"; exit 2 ;;
esac
if [ "$rc" = 0 ]; then echo "VERDICT: trees ready for $sha -> run diff-screen.sh then probe-load.sh"; else echo "VERDICT: a build failed - fix it before the load gate (log in $LOGS)"; fi
exit $rc
