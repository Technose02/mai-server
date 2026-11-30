#!/bin/bash
# Build lifecycle: which versioned trees are still referenced, and which are proven dead weight.
# It never deletes. `--archive` MOVES unreferenced trees to an isolated directory no profile can
# reach ($LLAMA/../llama.cpp-archive) and records it in data/build-archive.tsv; the maintainer
# removes them later. Usage: builds-audit.sh [--archive] [--min-age-days N]
#   referenced = pinned by a catalogue executable · named in data/forks.tsv · running process
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"
archive=0; min_age=0
while [ $# -gt 0 ]; do case $1 in
  --archive) archive=1; shift ;;
  --min-age-days) min_age=${2:-0}; shift 2 ;;
  *) echo "unknown option $1"; exit 2 ;;
esac; done

pins=$(grep -hoE '/data0/[^"]*build-(vulkan|rocm)-[0-9a-f]{10}' "$CATALOGUE"/*.json 2>/dev/null | sed 's|/bin/llama-server$||' | sort -u)
forks=$(awk -F'\t' '!/^#/ && NF>2 {print $5}' "$FORKS" 2>/dev/null | cut -c1-10)
out="$DATA/build-status.tsv"; : > "$out"
printf 'tree\tbuild\tbackend\tsize_gib\tpinned_by\tstatus\n' >> "$out"

echo "== pin sources =="
echo "  catalogue executables: $(echo "$pins" | grep -c . ) distinct trees"
echo "$pins" | sed 's/^/    /'
[ -n "$forks" ] && printf '  fork commits: %s\n' "$(echo $forks)"

cand=0; used=0
for t in "$LLAMA"/build-vulkan-* "$LLAMA"/build-rocm-*; do
  [ -d "$t" ] || continue
  be=$(basename "$t" | cut -d- -f2); sha=$(basename "$t" | cut -d- -f3)
  bid=$(basename "$t" | sed 's/^build-[a-z]*-//')
  size=$(du -sh "$t" 2>/dev/null | cut -f1)
  who=$(for p in $(echo "$pins"); do [ "$p" = "$t" ] && basename "$t" >/dev/null; done; \
        grep -l "\"$t/bin/llama-server\"" "$CATALOGUE"/*.json 2>/dev/null | xargs -r -n1 basename | sed 's/\.json$//' | paste -sd, -)
  [ -z "$who" ] && echo "$forks" | grep -q "^$sha$" && who="fork:$(awk -F'\t' -v s="$sha" '!/^#/ && index($5,s)==1 {print $1}' "$FORKS" | paste -sd, -)"
  running=0
  for p in $(pgrep -x llama-server 2>/dev/null); do tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | grep -q "^$t/bin/llama-server$" && running=1; done
  [ "$running" = 1 ] && who="${who:-}RUNNING"
  age_days=$(( ( $(date +%s) - $(stat -c %Y "$t") ) / 86400 ))
  if [ -n "$who" ]; then
    status="IN-USE"; used=$((used+1))
  elif [ "$age_days" -lt "$min_age" ]; then
    status="YOUNG(${age_days}d)"; cand=$((cand+1))
  else
    status="ARCHIVE-CANDIDATE(${age_days}d)"; cand=$((cand+1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "$bid" "$be" "$size" "${who:--}" "$status" >> "$out"
  printf '  %-46s %-9s %-8s %-24s %s\n' "$(basename "$t")" "$size" "$be" "$status" "${who:--}"
done

echo
echo "  in use: $used   candidates: $cand   ledger: $out"

if [ "$archive" = 1 ]; then
  moved=0
  while IFS=$'\t' read -r t bid be size who status; do
    case "$status" in ARCHIVE-CANDIDATE*) ;; *) continue ;; esac
    for p in $(pgrep -x llama-server 2>/dev/null); do tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | grep -q "^$t/" && { echo "  SKIP $t (a running backend uses it)"; continue 2; }; done
    if grep -rqF "\"$t/bin/llama-server\"" "$CATALOGUE"/*.json 2>/dev/null; then echo "  REFUSE $t (a catalogue profile points at it)"; continue; fi
    mkdir -p "$ARCHIVE"
    dst="$ARCHIVE/$(basename "$t")"
    if [ -e "$dst" ]; then echo "  SKIP $(basename "$t") (already in $ARCHIVE)"; continue; fi
    echo "  moving $t -> $dst"
    mv "$t" "$dst" || { echo "  FAIL: move failed - left in place"; continue; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %H:%M')" "$(basename "$t")" "$bid" "$be" "$size" "unreferenced: no catalogue profile, no fork pin, no running backend" >> "$DATA/build-archive.tsv"
    moved=$((moved+1))
  done < "$out"
  echo
  if [ "$moved" -gt 0 ]; then
    echo "NOTICE: $moved tree(s) moved to $ARCHIVE - nothing points there, so no profile and no KV blob"
    echo "        depends on them. They were NOT deleted: the maintainer removes them when he is ready"
    echo "        (record in data/build-archive.tsv)."
  else
    echo "NOTICE: nothing to archive."
  fi
fi

# After a move the status file is stale: regenerate it once (guarded against recursion).
if [ "$archive" = 1 ] && [ -z "${BUILDS_AUDIT_RESCAN:-}" ]; then
  BUILDS_AUDIT_RESCAN=1 SKILL_TIMEOUT="${SKILL_TIMEOUT:-120}" exec "$0" --min-age-days "$min_age"
fi

echo
echo "VERDICT: $( [ "$cand" -gt 0 ] && echo "$cand tree(s) are unreferenced - run: builds-audit.sh --archive (moves, never deletes)" || echo "every tree is referenced" )"