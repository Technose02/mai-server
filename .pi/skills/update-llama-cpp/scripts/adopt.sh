#!/bin/bash
# Adoption: repoint the catalogue's backend.config.executable, per profile, keeping each profile's
# own backend choice. Backs up every file it touches into data/adopt-backup-<date>/.
# Usage: adopt.sh --new-vulkan <tree> --new-rocm <tree>            (every active catalogue profile, discovered implicitly)
#   adopt.sh --new-vulkan <tree> --new-rocm <tree> --all   (same, kept for compatibility)
#   adopt.sh --new-vulkan <tree> --profiles "a b c" [--dry-run]
# The KV consequence is stated, not hidden: blobs carry the llama build identity and the startup
# sweep deletes what no pinned build matches, so the first start after adoption loses saved KV.
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"

newv=""; newr=""; profiles=""; dry=0; all=0
while [ $# -gt 0 ]; do
  case $1 in
    --new-vulkan) newv=$2; shift 2 ;;
    --new-rocm) newr=$2; shift 2 ;;
    --profiles) profiles=$2; shift 2 ;;
    --all) all=1; shift ;;
    --dry-run) dry=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -n "$newv" ] || [ -n "$newr" ] || { echo "need --new-vulkan <tree> and/or --new-rocm <tree>"; exit 2; }
[ -n "$newv" ] && tree_ok "$newv/bin/llama-server" && newv_exe="$newv/bin/llama-server" || newv_exe=""
[ -n "$newr" ] && tree_ok "$newr/bin/llama-server" && newr_exe="$newr/bin/llama-server" || newr_exe=""
[ -n "$newv_exe$newr_exe" ] || { echo "REFUSE: no usable tree to adopt"; exit 1; }

[ -n "$profiles" ] || { if [ "$all" = 1 ]; then profiles=$(cut -f1 "$DATA/inventory.tsv" | tail -n +2); else profiles=$(active_profiles); fi; }
backup="$DATA/adopt-backup-$(date +%F-%H%M)"
changed=0; skipped=()
for p in $profiles; do
  f=$(catalog_file "$p"); [ -n "$f" ] || { skipped+=("$p: not in catalogue"); continue; }
  old=$(jq -r '.backend.config.executable // ""' "$f")
  case $old in *rocm*) want=$newr_exe ;; *) want=$newv_exe ;; esac
  if [ -z "$want" ]; then skipped+=("$p: no ${old##*build-} replacement offered"); continue; fi
  if [ "$old" = "$want" ]; then skipped+=("$p: already pinned"); continue; fi
  echo "  $p: $old  ->  $want"
  changed=$((changed+1))
  [ "$dry" = 1 ] && continue
  mkdir -p "$backup"; cp -a "$f" "$backup/"
  # jq always ends its output with a newline; a diff that only adds "\ No newline at end of file"
  # noise hides the one line that actually changed, so restore the original's trailing-newline state.
  had_nl=1; [ "$(od -An -tx1 -j $(( $(stat -c %s "$f") - 1 )) -N1 "$f" | tr -d ' \n')" = 0a ] || had_nl=0
  tmp="$f.tmp.$$"
  jq --arg exe "$want" '.backend.config.executable = $exe' "$f" > "$tmp" && jq -e . "$tmp" >/dev/null && mv "$tmp" "$f" \
    || { rm -f "$tmp"; echo "FAIL: $f not rewritten (invalid json)"; exit 1; }
  [ "$had_nl" = 1 ] || truncate -s -1 "$f"
done
echo "changed: $changed   skipped: ${#skipped[@]}"
printf '  %s\n' "${skipped[@]:-none}"
[ "$dry" = 1 ] && { echo "dry run - nothing written"; exit 0; }

echo "== verify the whole catalogue still parses and every exe exists =="
bad=0
for f in "$CATALOGUE"/*.json; do
  jq -e . "$f" >/dev/null || { echo "  INVALID JSON: $f"; bad=1; }
  e=$(jq -r '.backend.config.executable // ""' "$f")
  [ -n "$e" ] && [ ! -x "$e" ] && { echo "  MISSING EXE: $f -> $e"; bad=1; }
done
[ "$bad" = 1 ] && { echo "FIX BEFORE STARTING THE GATEWAY"; exit 1; }

echo "backups: $backup"
echo
echo "Next, and only the operator does these:"
echo "  1. No rebuild is needed for a catalogue edit: the DIRECTORY is resolved at compile time"
echo "     (gw-server/src/main.rs:495-496 + :913, env!(\"CARGO_MANIFEST_DIR\")) but the JSON is read at"
echo "     RUN time by staticmodelconfig::load_profiles - verified 2026-11-30, a gateway built hours"
echo "     earlier spawned the newly pinned tree. Rebuild only if Rust code changed; gates are then"
echo "     cargo fmt --all --check && cargo test --release --workspace -- --test-threads=1."
echo "  2. ./run.sh  - restarts the gateway and both backends (or gateway-check.sh to prove it first)"
echo "  3. Expect the KV sweep to delete saved slot blobs on that first start: a blob carries the"
echo "     llama build identity and is removed when no pinned build matches it. Sessions lose their"
echo "     saved context - say so in the report."
echo "VERDICT: catalogue pinned to the new trees; report.sh writes the verdict table."
