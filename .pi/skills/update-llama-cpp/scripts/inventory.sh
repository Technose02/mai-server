#!/bin/bash
# Self-check of what is servable here: refreshes the skill's own knowledge from the catalogue.
# Read-only w.r.t. the repo and the models. Writes  data/inventory.tsv  data/inventory.md
#   inventory.tsv  one row per profile: build pinned, backend, load-mode, ctx, KV types, spec,
#                  declared memory-gib, real shard-set GiB, model/executable presence, capabilities,
#                  LoRA adapter / draft model paths
#   inventory.md   the human summary + drift list
# Usage: inventory.sh     (discovers every profile implicitly from static_config_files/*.json)
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"

mkdir -p "$DATA"

known_builds=$(awk -F, 'NR>1 && $4 ~ /build-(vulkan|rocm)-/ {gsub(/[ \t].*/,"",$4); print $4}' "$LEDGER" 2>/dev/null | sort -u)

rows="$DATA/inventory.tsv.tmp"
printf 'profile\tbuild\tbackend\tload_mode\tctx\tctk\tctv\tspec\tspec_n\tmemory_gib\tshards_gib\tcaps\tmmproj\tmodel\texecutable\taliases\tcpu_moe\tcache_ram\tvocab_type\ttemp\treasoning\tstatus\tlora\tlora_scale\tdraft\n' > "$rows"

for f in "$CATALOGUE"/*.json; do
  stem=$(basename "$f" .json)
  exe=$(jq -r '.backend.config.executable // ""' "$f")
  model=$(jq -r '.model["model-path"] // (if (.model|type)=="string" then .model else "" end)' "$f")
  mmproj=$(jq -r '.model["mmproj-path"] // ""' "$f")
  lora=$(jq -r '.model["lora-path"] // ""' "$f")
  lora_scale=$(jq -r '.model["lora-scale"] // ""' "$f")
  draft=$(jq -r '.model["model-draft"] // ""' "$f")
  ctx=$(jq -r '.runtime["ctx-size"] // 262144' "$f")
  lm=$(jq -r '.runtime["load-mode"] // "mlock"' "$f")
  ctk=$(jq -r '.runtime["cache-type-k"] // "q8_0"' "$f")
  ctv=$(jq -r '.runtime["cache-type-v"] // "q8_0"' "$f")
  spec=$(jq -r '.runtime["spec-type"] // ""' "$f")
  specn=$(jq -r '.runtime["spec-draft-n-max"] // ""' "$f")
  decl=$(jq -r '.runtime["memory-gib"] // 0' "$f")
  ngl=$(jq -r '.runtime["n-gpu-layers"] // 99' "$f")
  caps=$(jq -r '(.capabilities // []) | join(",")' "$f")
  aliases=$(jq -r '(.aliases // []) | map(.name) | join(",")' "$f")
  cpu_moe=$(jq -r '.runtime."cpu-moe" // false' "$f")
  cache_ram=$(jq -r '.runtime."cache-ram" // ""' "$f")
  vocab=$(jq -r '."vocab-type" // ""' "$f")
  temp=$(jq -r '."request-defaults".temperature // ""' "$f")
  reasoning=$(jq -r '."request-defaults".reasoning // ""' "$f")
  build=$(basename "$(dirname "$(dirname "$exe")")" 2>/dev/null)
  tree=$(dirname "$(dirname "$exe")" 2>/dev/null)
  backend=vulkan; case $exe in *rocm*) backend=rocm ;; esac
  gib=$(shard_gib "$model" 2>/dev/null || echo "?")

  status=()
  [ -z "$model" ] || [ ! -f "$model" ] && status+=("model file MISSING")
  [ -z "$exe" ] || [ ! -x "$exe" ] && status+=("executable MISSING")
  [ -n "$lora" ] && [ ! -f "$lora" ] && status+=("lora file MISSING")
  [ -n "$draft" ] && [ ! -f "$draft" ] && status+=("draft file MISSING")
  if [ -n "$known_builds" ] && [ -n "$exe" ] && ! echo "$known_builds" | grep -qxF "$tree"; then
    status+=("build not in builds.csv")
  fi
  # cpu-moe shapes read the file pages on purpose (mmap + experts in a pinned cache), so the refused
  # shape and the "declared < weights" rule apply to GPU-offloaded mlock slots only.
  if [ "$lm" = mmap ] && [ "$cpu_moe" != true ] && [ "${ngl:-0}" != 0 ] && awk "BEGIN{exit !(${gib:-0}>60)}" 2>/dev/null; then
    status+=("mmap + GPU experts >60 GiB (refused shape)")
  fi
  if [ "$lm" = mlock ] && [ "$cpu_moe" != true ] && awk "BEGIN{exit !(${gib:-0}>0 && ${decl:-0}>0 && ${decl:-0} < ${gib:-0})}" 2>/dev/null; then
    status+=("memory-gib ${decl} < shard set ${gib} GiB")
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$stem" "$build" "$backend" "$lm" "$ctx" "$ctk" "$ctv" "$spec" "$specn" "$decl" "$gib" \
    "$caps" "$mmproj" "$model" "$exe" "$aliases" "$cpu_moe" "$cache_ram" "$vocab" "$temp" "$reasoning" \
    "$(IFS='; '; echo "${status[*]:-ok}")" "$lora" "$lora_scale" "$draft" >> "$rows"
done
mv "$rows" "$DATA/inventory.tsv"

n=$(($(wc -l < "$DATA/inventory.tsv") - 1))
drift=$(awk -F'\t' 'NR>1 && $22!="ok" {print "- `" $1 "`: " $22}' "$DATA/inventory.tsv")
{
  echo "# Inventory scan $(date '+%Y-%m-%d %H:%M')"
  echo
  echo "$n profiles in $CATALOGUE; builds seen in $LEDGER: $(echo "$known_builds" | grep -c . )"
  echo
  echo "## drift"
  echo
  echo "${drift:-- none}"
  echo
  echo "## pinned builds (profile count)"
  echo
  cut -f2 "$DATA/inventory.tsv" | tail -n +2 | sort | uniq -c | sort -rn | sed 's/^/ - /'
  echo
  echo "## backend x load-mode"
  echo
  awk -F'\t' 'NR>1{print $3" " $4}' "$DATA/inventory.tsv" | sort | uniq -c | sort -rn | sed 's/^/ - /'
  echo
  echo "## profiles (all active, discovered implicitly from $CATALOGUE)"
  echo
  cut -f1 "$DATA/inventory.tsv" | tail -n +2 | sed 's/^/ - /'
} > "$DATA/inventory.md"

echo "inventory: $n profiles -> $DATA/inventory.tsv"
[ -n "$drift" ] && { echo "drift:"; echo "$drift"; }
