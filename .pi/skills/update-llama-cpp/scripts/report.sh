#!/bin/bash
# The deliverable: a markdown verdict table, built from data/bench-log.csv + the inventory.
# Usage: report.sh [--since YYYY-MM-DD]
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"
csv_init
since=${1:-}
[ "$since" = "--since" ] && since=${2:-}

{
  echo "# llama.cpp cycle report $(date '+%Y-%m-%d %H:%M')"
  echo
  echo "tip: $(git -C "$LLAMA" rev-parse --short=10 origin/master 2>/dev/null) · catalogue pins: $(cut -f2 "$DATA/inventory.tsv" 2>/dev/null | tail -n +2 | sort -u | tr '\n' ' ')"
  echo "MemAvailable $(mem) GiB · swap $(swap_pct)% · llama-server: $(pgrep -x llama-server >/dev/null && echo running || echo none)"
  echo
  echo "| profile | build | backend | load | ctx | KV | depth | pp512 | pp8192 | tg128 | decode prose/struct | note |"
  echo "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
  awk -F, -v since="${since:-0000-00-00}" 'NR>1 && $1>=since {
    be = ($5 ~ /rocm/) ? "rocm" : "vulkan";
    printf "| %s | %s | %s | %s | %s | %s/%s | %s | %s | %s | %s | %s/%s | %s |\n", $2, $6, be, $7, $8, $9, $10, $11, $12, $14, $15, $16, $17, $20
  }' "$SKILL_CSV" | tail -40
  echo
  echo "## drift (from the inventory scan)"
  echo
  awk -F'\t' 'NR>1 && $22!="ok" {print "- `" $1 "`: " $22}' "$DATA/inventory.tsv" 2>/dev/null || echo "- none"
  echo
  echo "## fork-pinned profiles (support lives on an open PR)"
  echo
  if [ -f "$FORKS" ] && awk '!/^#/ && NF>2' "$FORKS" | grep -q .; then
    echo "| profile | fork commit | reason | migrate to mainline |"
    echo "| --- | --- | --- | --- |"
    awk -F'\t' '!/^#/ && NF>2 {printf "| %s | %s | %s | the moment mainline carries it (fork-check.sh) |\n", $1, substr($5,1,10), $6}' "$FORKS"
  else
    echo "none"
  fi
  echo
  echo "## build tree lifecycle"
  echo
  if [ -f "$DATA/build-status.tsv" ]; then
    echo "| tree | build | size | status | pinned by |"
    echo "| --- | --- | --- | --- | --- |"
    awk -F'\t' 'NR>1 {printf "| %s | %s | %s | %s | %s |\n", $1, $2, $4, $6, $5}' "$DATA/build-status.tsv"
  else
    echo "no data/build-status.tsv - run builds-audit.sh"
  fi
  if [ -s "$DATA/build-archive.tsv" ]; then
    echo
    echo "moved out of reach (NOT deleted - the maintainer removes them):"
    awk -F'\t' '{printf "- %s  %s  (%s, %s)\n", $1, $2, $4, $5}' "$DATA/build-archive.tsv"
  fi
  echo
  echo "## active profiles"
  echo
  active_profiles | sed 's/^/- /'
  echo
  echo "## the four questions, per profile"
  echo
  echo "For each target state: works (load gate + device lines clean) / better (newest build's tg128 or"
  echo "decode-prose beats its previous row) / best config (the winning variant row from bench-log.csv)"
  echo "/ backend (Vulkan unless decode loses on the 104 GiB shape)."
  echo
  echo "### better? decode, consecutive ab rows of the same backend"
  echo
  echo "| profile | build step | decode prose old -> new | structured old -> new | prefill new | delta |"
  echo "| --- | --- | --- | --- | --- | --- |"
  awk -F, 'NR>1 && $3=="ab" && $16!="" {
    p=$2
    if (p in lastd) {
      d = (lastd[p]>0) ? ($16-lastd[p])/lastd[p]*100 : 0
      printf "| %s | %s -> %s | %.2f -> %.2f | %.2f -> %.2f | %s | %+.1f%% |\n", p, lastb[p], $6, lastd[p], $16, lasts[p], $17, $18, d
    }
    lastd[p]=$16; lasts[p]=$17; lastb[p]=$6
  }' "$SKILL_CSV"
  echo
  echo "### better? llama-bench rows (compare only within one depth)"
  echo
  echo "| profile | build | depth | pp512 | tg | note |"
  echo "| --- | --- | --- | --- | --- | --- |"
  awk -F, 'NR>1 && $3=="bench" { printf "| %s | %s | %s | %s | %s | %s |\n", $2, $6, $11, $12, $15, $20 }' "$SKILL_CSV" | tail -20
  echo
  echo "### what production would spawn right now"
  echo
  echo "| profile | pinned build | declared GiB | last gateway check |"
  echo "| --- | --- | --- | --- |"
  for t in $(active_profiles); do
    f=$(catalog_file "$t"); [ -n "$f" ] || { echo "| $t | - | - | not in catalogue |"; continue; }
    gate=$(awk -F, -v p="$t" '$2==p && $3=="gateway" {g=$20} END{print (g==""?"-":g)}' "$SKILL_CSV")
    b=$(jq -r '.backend.config.executable // "-"' "$f" | sed 's|.*/build-[a-z]*-||;s|/bin.*||')
    echo "| $t | $b | $(pf "$t" memory) | $gate |"
  done
} 
echo "raw log: $SKILL_CSV"
