#!/bin/bash
# Step B3: screen the diff before trusting a new build. Read-only, ~seconds.
# Usage: diff-screen.sh <old-sha10> <new-sha10>     (or pass paths as extra args)
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"

old=${1:?usage: diff-screen.sh <old-sha> <new-sha> [paths…]}
new=${2:?usage: diff-screen.sh <old-sha> <new-sha> [paths…]}
shift 2
paths=${*:-"ggml/src/ggml-vulkan ggml/src/ggml-cuda ggml/src/ggml-alloc.c ggml/src/ggml-backend.cpp src/llama-model.cpp src/llama-model-loader.cpp src/llama-quant.cpp src/models tools/quantize src/server src/llama.cpp src/llama-sampling.cpp"}

echo "== commits $(git -C "$LLAMA" rev-list --count $old..$new 2>/dev/null) between $old and $new =="
git -C "$LLAMA" log --oneline "$old..$new" 2>/dev/null | head -60 | cut -c1-90 | sed 's/^/  /'

echo "== what the backends and the loader did =="
# shellcheck disable=SC2086
git -C "$LLAMA" diff --stat "$old" "$new" -- $paths 2>/dev/null | tail -25 | sed 's/^/  /'
# shellcheck disable=SC2086
git -C "$LLAMA" diff --numstat "$old" "$new" -- $paths 2>/dev/null | sort -rn | head -15 | sed 's/^/  /'

echo "== commits that touch the shapes this box depends on =="
for kw in vulkan rocm cuda mmap quant speculative slot cache moe fp4 kolibri; do
  n=$(git -C "$LLAMA" log --oneline --regexp-ignore-case --grep="$kw" "$old..$new" 2>/dev/null | grep -c .)
  printf '  %-12s %s\n' "$kw" "$n"
done

echo "== read these before the load gate =="
for kw in vulkan rocm cuda mmap quant speculative kolibri; do
  git -C "$LLAMA" log --oneline --regexp-ignore-case --grep="$kw" "$old..$new" 2>/dev/null | head -6 | sed 's/^/  /'
done

echo "== risk lines in the backend diff =="
# shellcheck disable=SC2086
git -C "$LLAMA" diff "$old" "$new" -- ggml/src/ggml-vulkan ggml/src/ggml-cuda 2>/dev/null \
  | grep -E '^[-+].*(GGML_ASSERT|assert\(|not supported|unsupported|throw |VMM|userptr|rebar|coopmat|fp4)' \
  | head -30 | sed 's/^/  /'

echo "VERDICT: if the loader/quant lines above change tensor layout or the mmap path, expect the load gate"
echo "         to fail or memory-gib to move - re-measure it, do not carry the old declaration."
