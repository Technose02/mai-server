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
#   ./build_rocm_versioned.sh --dry-run <ref>
#
# Canonical copy lives in the mai-server-vibe repo under tools/llama-build/.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-16}"
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
REF="${1:-HEAD}"

cd "$REPO"
SHA="$(git rev-parse --short=10 "$REF")"
OUT="$REPO/build-rocm-$SHA"

if [ -d "$OUT" ]; then
    echo "==> $OUT already exists - nothing to do (a tree is never rebuilt in place)"
    exit 0
fi

WORKTREE="$(mktemp -d /tmp/llama-rk-$SHA.XXXXXX)"
cleanup() { git -C "$REPO" worktree remove --force "$WORKTREE" 2>/dev/null || rm -rf "$WORKTREE"; }
trap cleanup EXIT

# The two flags the old build_rocm.sh passed are gone upstream (verified 2026-11-19: no
# `option()` and no source reference for VULKAN_AMD_COMPAT / GGML_HIP_ROCWMMA_FATTN), so they are
# dropped rather than silently ignored. HIP_LAUNCH_BLOCKING=1 is a debug switch that serialises
# kernels; it has no place in a build that produces speed numbers.
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.5.1}"

CMAKE_ARGS=(
    -G Ninja
    -DGGML_HIP=ON
    -DAMDGPU_TARGETS=gfx1151
    -DGGML_AVX512=ON
    -DGGML_NATIVE=ON
    -DCMAKE_BUILD_TYPE=Release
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