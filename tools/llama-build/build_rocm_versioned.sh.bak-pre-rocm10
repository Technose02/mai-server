#!/bin/bash
# Build ONE versioned llama.cpp ROCm tree:   build-rocm-<sha10>/
#
# Why a directory per commit: `bin/llama-server` is a ~17 kB stub that NEEDS
# `libllama-server-impl.so` plus ~29 sibling ggml/llama libs, and the RUNPATH baked into the
# stub is the ABSOLUTE build directory. So "keep the good binary" means "keep the directory";
# copying the stub alone would silently load whatever libs sit at the original path.
#
# This script never touches the checkout's working tree (it builds from a detached `git
# worktree`), never rebuilds in place, and never deletes an existing tree.
#
#   ./build_rocm_versioned.sh              # build the current HEAD
#   ./build_rocm_versioned.sh <ref>        # build any commit/tag/branch
#   ./build_rocm_versioned.sh --dry-run <ref>       # print the plan, build nothing
#   ./build_rocm_versioned.sh --no-fetch <ref>      # offline: use refs already fetched
#
# Canonical copy lives in the mai-server-vibe repo under tools/llama-build/.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-16}"
DRY=0
NO_FETCH=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --dry-run)  DRY=1 ;;
        --no-fetch) NO_FETCH=1 ;;
        *)          POSITIONAL+=("$arg") ;;
    esac
done
REF="${POSITIONAL[0]:-HEAD}"

cd "$REPO"
# fetch is read-only for the working tree (it only updates remote-tracking refs); `pull` would move
# the operator's checkout, which is exactly what this script must not do. Pass --no-fetch for an
# offline build of an already-fetched ref.
if [ "$DRY" = 0 ] && [ "$NO_FETCH" = 0 ]; then
    echo "==> git fetch --tags --prune origin"
    git fetch --tags --prune origin
fi
SHA="$(git rev-parse --short=10 "$REF")"
BACKEND=rocm
OUT="$REPO/build-rocm-$SHA"

if [ -d "$OUT" ]; then
    if [ -x "$OUT/bin/llama-server" ]; then
        echo "==> $OUT already exists and looks complete - nothing to do (a tree is never rebuilt in place)"
        exit 0
    fi
    echo "!! $OUT exists but has no bin/llama-server - an earlier build stopped part-way."
    echo "   Remove it and re-run (this script never deletes a tree):  rm -rf $OUT"
    exit 2
fi

WORKTREE="$(mktemp -d /tmp/llama-rk-$SHA.XXXXXX)"
cleanup() { git -C "$REPO" worktree remove --force "$WORKTREE" 2>/dev/null || rm -rf "$WORKTREE"; }
trap cleanup EXIT

# The two flags the old build_rocm.sh passed are gone upstream (verified 2026-11-19: no
# `option()` and no source reference for VULKAN_AMD_COMPAT / GGML_HIP_ROCWMMA_FATTN), so they are
# dropped rather than silently ignored. HIP_LAUNCH_BLOCKING=1 is a debug switch that serialises
# kernels; it has no place in a build that produces speed numbers.
# ROCm 10.2 supports gfx1151 natively; do not set HSA_OVERRIDE_GFX_VERSION (old 7.2.4 workaround).

CMAKE_ARGS=(
    -G Ninja
    -DGGML_HIP=ON
    -DAMDGPU_TARGETS=gfx1151
    -DGGML_AVX512=ON
    -DGGML_NATIVE=ON
    -DCMAKE_BUILD_TYPE=Release
    # the server embeds the upstream web UI, which our /chat route proxies; without assets the
    # build fails on "missing required asset(s)"
    -DLLAMA_BUILD_UI=ON
    # explicit, so a future upstream default change cannot silently turn this into a static build
    -DBUILD_SHARED_LIBS=ON
)

if [ "$DRY" = 1 ]; then
    echo "dry-run: git worktree add --detach $WORKTREE $SHA"
    echo "dry-run: cmake -S $WORKTREE -B $OUT ${CMAKE_ARGS[*]}"
    echo "dry-run: cmake --build $OUT --config Release -j $JOBS"
    exit 0
fi

echo "==> llama.cpp $SHA -> $OUT"
git worktree add --detach "$WORKTREE" "$SHA" >/dev/null

# The embedded web UI (which our /chat route proxies) comes from tools/ui/dist - a *gitignored*
# build artefact. A fresh worktree therefore has none, and CMake fails with "missing required
# asset(s)". Two ways to provide it: reuse a sibling tree's dist (fast, offline, the bundle may be
# from another commit - harmless, it is only the upstream UI), or let CMake build it via npm
# (LLAMA_BUILD_UI=ON, per-commit correct). We do the first when possible and always pass
# LLAMA_BUILD_UI=ON so a missing dist is built rather than fatal.
if [ ! -d "$WORKTREE/tools/ui/dist" ] || [ -z "$(ls -A "$WORKTREE/tools/ui/dist" 2>/dev/null)" ]; then
    # `|| true`: with `set -o pipefail` a non-matching glob would make `ls` exit non-zero and
    # kill the script via `set -e` (it did, silently, before this line was written this way).
    SIBLING="$({ ls -1dt "$REPO"/build-${BACKEND}-*/tools/ui/dist \
                      "$REPO"/build-${BACKEND}/tools/ui/dist 2>/dev/null || true; } | head -1)"
    if [ -n "${SIBLING:-}" ] && [ -n "$(ls -A "$SIBLING" 2>/dev/null)" ]; then
        echo "==> UI assets: reusing $SIBLING"
        mkdir -p "$WORKTREE/tools/ui/dist"
        cp -a "$SIBLING"/. "$WORKTREE/tools/ui/dist"/
    else
        echo "==> UI assets: none available, letting CMake build them (npm)"
    fi
fi

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S "$WORKTREE" -B "$OUT" "${CMAKE_ARGS[@]}"
cmake --build "$OUT" --config Release -j "$JOBS"

# --- guard: the tree must be self-contained for llama/ggml/mtmd libs -------------------------
echo "==> checking that no llama/ggml/mtmd library resolves outside $OUT"
outside=0
while read -r lib; do
    case "$lib" in
        "$OUT"/*) ;;
        *) echo "    FATAL: $lib resolves outside $OUT"; outside=1 ;;
    esac
done < <(cd "$OUT" && ldd bin/llama-server | awk '$3 ~ /lib(llama|ggml|mtmd)/ {print $3}')
if [ "$outside" != 0 ]; then
    echo "!! the tree is not self-contained - do not pin it (leaving it in place for inspection)"
    exit 1
fi

# --- identity + ledger ------------------------------------------------------------------------
VERSION_LINE="$(cd "$OUT" && ./bin/llama-server --version 2>&1 | head -1 || true)"
BYTES="$(du -sk "$OUT/bin" | cut -f1)"
printf '%s,%s,rocm,%s,"%s",%s\n' \
    "$(date -u +%Y-%m-%d)" "$SHA" "$OUT" "$VERSION_LINE" "$((BYTES * 1024))" \
    >> "$REPO/builds.csv"
echo "==> built: $VERSION_LINE"
echo "==> $OUT ($((BYTES / 1024)) MB in bin/)"
echo "==> ledger: $REPO/builds.csv"
echo
echo "Next: bench it WITHOUT changing a profile:"
echo "    python3 <examination>/bench_profiles.py --argv-file <argv.txt> --executable $OUT/bin/llama-server"
echo "Then, if it is not worse, pin it:"
echo "    python3 <examination>/apply_profile_configs.py --executable $OUT/bin/llama-server"