#!/bin/bash
# Kolibri 1.1 readiness. Read-only. It cannot be served until upstream merges the dense-leading-layer
# fix for the kv_gate_shards split (PLAN D83) - this says whether that has happened.
# Usage: kolibri-check.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"

GG=/model_data/huggingface/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q8_0.gguf
f=$(catalog_file kolibri-1.1-q8); [ -n "$f" ] || f=$(catalog_file kolibri-1.1)
echo "catalogue: $([ -n "$f" ] && echo "kolibri-1.1 config EXISTS ($f)" || echo "no kolibri-1.1 config yet")"
echo "weights:   $GG ($(du -BG "$GG" 2>/dev/null | cut -f1 || echo missing))"

echo "== upstream fix =="
if git -C "$LLAMA" grep -l 'leading_dense_block_count' origin/master -- src/models 2>/dev/null | grep -q kolibri; then
  echo "FIX MERGED - kolibri1.cpp now emits ffn_gate_inp only for MoE layers"
  merged=1
else
  echo "not merged in origin/master (grep: $(git -C "$LLAMA" grep -l leading_dense_block_count origin/master -- src/models 2>/dev/null | tr '\n' ' '))"
  merged=0
fi
git -C "$LLAMA" log --oneline -6 origin/master -- src/models/kolibri1.cpp src/gguf-parser.cpp 2>/dev/null | sed 's/^/  /'

echo "== fork pin =="
if [ -f "$FORKS" ] && awk -F'\t' '$1 ~ /^kolibri-1\.1/' "$FORKS" | grep -q .; then
  "$(dirname "${BASH_SOURCE[0]}")/fork-check.sh" --quiet | sed -n '/== kolibri-1.1/,/ACTION/p'
else
  echo "no fork row in $FORKS"
fi

echo "== next step =="
if [ "$merged" != 1 ] && [ -n "$f" ]; then
  echo "VERDICT: KOLIBRI-SERVED-BY-FORK - kolibri-1.1 is in the catalogue on build-*-${commit:-5f4d222898},"
  echo "         which is a PR build. fork-check.sh decides when to move it to mainline; nothing to do until then."
  exit 0
fi
if [ "$merged" = 1 ]; then
  echo "VERDICT: build the tip Vulkan tree, header-check the file, then a bounded load probe to measure"
  echo "         memory-gib, and add $CATALOGUE/kolibri-1.1-q8.json (name must not end in -<digits>,"
  echo "         -max/-min/-small: the ctx suffix is parsed). vocab-type 2, text-only, temp 1.0/top-p 0.99/top-k 128."
  echo "VERDICT: KOLIBRI-READY"
else
  echo "VERDICT: KOLIBRI-BLOCKED - it costs a crash at tensor init. Keep it listed as NOT-IN-CATALOGUE;"
  echo "         re-run this script each cycle. Do not build a config for it."
fi
