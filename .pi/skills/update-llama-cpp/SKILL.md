---
name: update-llama-cpp
description: Update llama.cpp on the Ryzen AI MAX+ 395 box and decide, per model profile, whether the new build works and is faster - and whether the config or backend should change. Use when asked to update/rebuild llama.cpp (vulkan and/or rocm), to check EVERY active catalogue profile (all non-archived files in staticmodelconfig/static_config_files/, including newly added profiles and CANDIDATE rows - not just the named targets), to compare builds, or to tune a profile's backend / load-mode / KV types / ctx / speculative decoding / LoRA or draft-model wiring. Everything deterministic is a shell script in scripts/; read-only scripts may run freely, anything that loads weights needs the memory gate.
compatibility: Linux box with /data0/inference/llama.cpp (build_*_versioned.sh, builds.csv), jq, hipconfig, rocm-smi, and the mai-server-vibe gateway; AMD gfx1151 unified memory, no separate VRAM.
---

# Update llama.cpp, then judge the profiles

Answers four questions per profile: **works** on the new build, **better** than the previous build,
**best config** for it, **best backend**. The steps are shell scripts — run them, read the printed
verdict lines, do not re-derive them by hand.

`scripts/lib.sh` is sourced by every script; the constants live there (override with env:
`REPO`, `LLAMA`, `EXAM`, `SKILL_DATA`, `GPORT`, `LLM_PORT`, `EMB_PORT`, `ARM_PORT`).

## What is servable here — the skill refreshes this itself

`scripts/inventory.sh` scans `staticmodelconfig/static_config_files/*.json` and writes the skill's
own knowledge: `data/inventory.tsv` (every profile: pinned build, backend, load-mode, ctx, KV types,
spec, declared `memory-gib`, real shard-set GiB, model/executable existence, LoRA/draft paths, drift flags),
`data/targets.tsv` (the important-profile list kept in sync: `IN-CATALOGUE`, `NOT-IN-CATALOGUE`,
plus `CANDIDATE` profiles ≥ 10 GiB that are not in the list yet), and `data/inventory.md`.

Run it at the start of every cycle, and after any catalogue change. `scripts/self-check.sh` runs it
when the scan is older than 7 days and reports what the skill needs: a path that moved (fix the
constant), a target with no config, a new profile worth adding, a target with no speed history.
Read `data/inventory.md` before naming profiles — the names in the description above are the
defaults, not a promise that they exist.

**Scope — EVERY active catalogue profile, not just the targets list.** The scope of a cycle is every
JSON directly in `staticmodelconfig/static_config_files/*.json` (the `archived/` subfolder is
excluded). `data/targets.tsv` is a history list, not the scope: an active profile the inventory
calls `CANDIDATE` — especially a model added since the last cycle — is in scope and MUST get the
same load gate, A/B and (if adopted) gateway acceptance as the named targets. Never declare a cycle
done while any active profile has not been checked on the new build; the summary table must list
all active profiles, marking any fork-pinned or unchanged one explicitly.

## Step 0 — state, then branch

```bash
scripts/self-check.sh && scripts/preflight.sh
```

`preflight.sh` prints memory, running backends, the checkout tip, the build ledger, what the
catalogue pins, and a `VERDICT:` line: `ALREADY-LATEST`, `NEWER-BUILD-NOT-PINNED`, `UPDATE-AVAILABLE`.

**Branch A — `ALREADY-LATEST`.** There is nothing to update. Do **not** build. Ask the operator, in
one question, which profiles to optimise and how far to go: *"the catalogue already pins the tip
(<sha>); which profiles do you want optimised, and do you want me to test config changes (KV types,
ctx, load-mode, threads, speculative decoding, backend) or only compare against the current
config?"* Then go to the tuning grid (step 5) with the **current** executable as both sides of the
A/B, and never change a profile's config without its measured row.

**Branch B — `UPDATE-AVAILABLE` / `NEWER-BUILD-NOT-PINNED`.** Steps 1-7 below.

## Branch B

**0. Fork pins come first.** If `data/forks.tsv` has a row, run `scripts/fork-check.sh` **before**
anything else. Exit 3 (`VERDICT: MAINLINE-READY`) means mainline now carries the support for that
profile: repoint it to a mainline tree (`adopt.sh --profiles <p> --new-vulkan <tip tree>`), delete its
row from `forks.tsv`, archive the fork trees (`builds-audit.sh --archive`), and only then continue.
A fork build must not outlive its reason — it is an exception with a named owner, not a build upgrade.
Exit 0 means it still needs the PR; say so in the report and carry on, but never repoint a fork-pinned
profile to a mainline build "because it is newer": that profile exists only on the PR.

**1. Screen the update.** `scripts/diff-screen.sh <pinned-sha> <tip-sha>` — commits, per-file churn
in the backends/loader/quant, commits matching vulkan/rocm/mmap/quant/speculative/kolibri, and the
risk lines (`GGML_ASSERT`, `not supported`, `VMM`, `userptr`, `coopmat`, `fp4`). Read it: a loader or
quant change means `memory-gib` moves and the load gate must be re-measured, not carried over.
`git fetch origin` only — never `git pull`, never `build_vulkan.sh`/`build_rocm.sh` (they pull and
`rm -rf` the trees).

**2. Build.** `scripts/build.sh <sha10> [vulkan|rocm|both]` — detached worktree per sha into
`build-vulkan-<sha10>` / `build-rocm-<sha10>`, never in place, never deleted, idempotent (an
existing complete tree is skipped). It verifies `bin/llama-server` exists **and** that every
`libllama/libggml/libmtmd` resolves inside that tree (a stale tree silently loads a deleted sibling's
library). Compiling is never the memory constraint. On this box ROCm is 10.2.0 with native gfx1151:
`build_rocm_versioned.sh` must **not** set `HSA_OVERRIDE_GFX_VERSION` (the old 7.2.4 workaround);
remove it in both `/data0/inference/llama.cpp/` and `tools/llama-build/` before a ROCm build.

**3. Load gate, per active profile.** `scripts/probe-load.sh <profile> --executable <new tree>/bin/llama-server`
spawns the captured production argv on the spare arm port and prints the load lines, the device
lines (`model buffer` = `Vulkan0` robust / `CPU_Mapped` fragile, `UMA`, `ReBAR`, `VMM`, `fp4`,
`gfx1151`) and the error count. Needs `data/argv_<profile>.txt` — capture it once per profile with
`scripts/ab.sh <profile> --capture` (costs one gateway load, and that harness also starts the
embeddings backend, so budget for it). A profile that fails to load on the new build is reported,
not tuned.

**4. Build-vs-build speed, per active profile.** `scripts/ab.sh <profile> --old <pinned exe> --new <new exe> [--gate]`
runs the established gateway-spawned harness: same profile, flags copied verbatim from the captured
argv, prose + structured decode at ~24.5 k depth, appended to the examination bench ledger with a
regression gate against the newest earlier row of the **same (profile, arm, backend)**. Decode is
the metric that decides. Re-run `--gate` (ngram/simple) for any profile that already ships a
speculative arm.

**5. Tuning grid, per profile.** `scripts/bench.sh <profile> --variant "<flags>" --tag <name>` —
llama-bench with the profile's own knobs, one variant per call, every row appended to
`data/bench-log.csv`. Walk only what can plausibly move the result (see `references/measure.md`):
backend, `--mlock/--mmap/--no-mmap`, `--cache-type-k/v`, ctx via the alias suffix, `--n-gpu-layers`,
`-t`, `--spec-type/--spec-draft-n-max`, `--cache-reuse`, prefill split. Keep one variable per row.
`bench.sh` drives llama-bench, which has no `--lora`/`--mmproj`/draft flags: a profile with a
`lora-path` / `lora-scale` (the Muse Glimmer uncensored variants ship `lora-scale: 1.1`; at the
default 1.0 the adapter loads but the model still refuses) or a multimodal projector / draft model must be
measured through `ab.sh --capture`, `probe-load.sh` or `gateway-check.sh` (they copy the production
argv from the gateway), never by eyeballing a llama-bench row that silently left the LoRA out.

**6. Adopt.** `scripts/adopt.sh --new-vulkan <tree> --new-rocm <tree> [--all|--profiles …] [--dry-run]`
repoints each profile's `backend.config.executable` to the tree **of its own backend**, validates the
JSON, backs up what it touched. **Adoption rule (operator, D94 2026-12-07, updated 2026-12-17): prefer
the new build unless it measured worse** — the 5 % regression gate is a floor, not a licence: flat/tie
or better decode means adopt the new build; keep the old pin ONLY if the new build measured worse, and
report it. Never `--all` when `forks.tsv` has a row without
checking the dry run first — it repoints fork-pinned profiles too, which is forbidden. Say plainly in
the report: the first gateway start after adoption
deletes saved KV blobs, because a blob carries the llama build identity and the startup sweep removes
what no pinned build matches. The operator rebuilds (`cargo test --release --workspace`) and restarts
`./run.sh`.

**7. Acceptance and report.** `scripts/gateway-check.sh <profile> [--slot slot-N]` starts the gateway on
the probe ports and sends one real request through `/{slot}/api/v1/chat/completions`, printing the HTTP
code, the answer's `model`, the token counts and the timings, then sweeps. **No rebuild is needed after
`adopt.sh`**: the catalogue *directory* is a compile-time constant (`gw-server/src/main.rs`), but
`staticmodelconfig::load_profiles` reads the JSON files at run time — measured 2026-11-30: the
pre-existing binary spawned the newly pinned tree. Then `scripts/report.sh` prints the verdict table:

```
| profile | works | better | best config | backend | evidence |
```

**Required final summary table (operator, 2026-12-22).** The answer to the operator MUST contain a
clear markdown table covering **every active catalogue profile** (all non-archived
`static_config_files/*.json`, not only the 7 targets), with at least: profile | old pin | new pin |
load gate (device buffer / buffer MiB / errors) | decode prose old → new (Δ %) | structured old →
new | prefill old → new | decision (adopted / kept / fork-pinned) | gateway acceptance. Follow it
with a second table of actions taken and results (profiles repointed, trees archived, commits,
gates/tests). Prose alone is not an acceptable report; a newly added model omitted from the table
is an error (2026-12-22: the three NemoChonk-Nano-95B profiles were missed because they were only
`CANDIDATE` rows in `targets.tsv`).

**8. Build lifecycle — book-keep, then move out of reach (never delete).**
`scripts/builds-audit.sh` writes `data/build-status.tsv` and classifies every
`/data0/inference/llama.cpp/build-{vulkan,rocm}-*` tree as `IN-USE` (a catalogue profile's executable
points into it, or `forks.tsv` names its commit, or a running backend uses it) or
`YOUNG(<age>d)` / `ARCHIVE-CANDIDATE(<age>d)`. `scripts/builds-audit.sh --archive [--min-age-days N]`
**moves** the candidates to `/data0/inference/llama.cpp-archive/` (a sibling directory no profile can
reach: every catalogue path is `/data0/inference/llama.cpp/build-*`), appends `data/build-archive.tsv`
(date, tree, build, backend, size, why) and rescans. It refuses trees that are running or referenced and
it never removes anything — the maintainer does that later, which is why the ledger exists. **Report the
moved trees and the remaining candidates in every cycle's report** (`report.sh` prints both tables).
Reasons to keep a tree: it is the rollback target for a profile you just repointed (keep one cycle, one
of each backend), or it is the baseline a bench row still cites.

## Branch C — a profile needs engine support mainline does not have

Rare and deliberate: a profile whose model architecture landed upstream only inside an open PR.
Add a row to `data/forks.tsv` (profile, repo, branch, ref `refs/forks/<user>/<branch>`, expected commit,
reason, mainline marker `file:string`), then `fork-build.sh <profile> both`. Rules:

- the fork tree serves **only** that profile; no other catalogue file may point at it;
- the fetch is `git fetch <repo> <branch>:refs/forks/…` — it creates no branch, moves no HEAD, and the
  checkout's `master` stays where the operator left it;
- `fork-check.sh` runs first in every later cycle, and the profile is repointed to mainline the day the
  support merges (`MAINLINE-READY`, exit 3) — that is the whole point of recording the marker string;
- the report calls the profile FORK-PINNED and names the migration condition.

## Rails (every one is measured, not stylistic)

- `scripts/safety.sh <declared memory-gib>` before anything that loads weights: one GPU stack
  (`assert_no_backend`), probe ports free, and the ladder (refuse under 12 GiB available, swap ≥ 90 %,
  or less than declaration + 10 GiB). Never trust `MemFree`; `free` cannot see the ~115 GiB GTT pool.
- Probe identity only: gateway 18443, backends 11999/11988, arm 11443. A gateway reaps orphaned
  backends by binary + port — using 11440/11441 **kills the live backend** whatever the memory looks like.
- Bounded jobs: `probe-load.sh`/`bench.sh` are one call with a `timeout` and end by printing
  `CLEAN` from `sweep()`. `sweep` kills only what the skill started (recorded pids + probe-port
  listeners) and never `pkill -f`.
- Chat bodies go through `payload()` into a file; an inline `-d "$(…)"` truncates and the gateway
  answers `error deserializing payload … trailing characters`.
- `mlock` is the default; `mmap` + GPU experts is a refused shape (> 60 GiB on Vulkan), and the
  ROCm refusal/hang observations were measured on ROCm 7.2.4 — re-measure them on ROCm 10.2 before
  changing this rule. Size a model by its whole shard set — shard 1 of a split GGUF is ~10 MB.
- Vulkan serves LLMs; ROCm keeps only the `-lm none` fast path (best prefill, 111 GiB resident) and
  wins decode only on the 104 GiB MoE shape — these are ROCm 7.2.4 numbers, not a ROCm 10.2 verdict.
- A profile's declared `memory-gib` is what a start *consumes*; re-measure it whenever the build or
  the load-mode changes, never carry the old number.

## kolibri-1.1 — served by a fork build, MUST move to mainline as soon as it lands

`scripts/kolibri-check.sh` and `scripts/fork-check.sh` decide each cycle. Status 2026-12-15: **servable,
but only on the PR build** — mainline still lacks `leading_dense_block_count`, so the model creates
`blk.0.ffn_gate_inp.weight` for a layer that is dense and the load dies at tensor init. The profile
`kolibri-1.1-q8-cq8` therefore pins `build-vulkan-d7461c9a3e` (= PR #32891 head, updated 2026-12-15;
previously `build-vulkan-5f4d222898`, archived). Upstream moved under it twice since 2026-11-30:
`a9760f820` "model : rename Kolibri to Bienenelfe (#34301)"; PR #32891 was renamed "model : add
Bienenelfe-1.1 support" and rebased onto that rename (head `d7461c9a3e`, updated 2026-12-11,
still open). This cycle's A/B (fork head vs `5f4d222898`, idle box): decode 35.65 → 35.47 (−0.5 %,
flat, gate passed), structured 34.85 → 34.88, prefill 266.4 → 263.4; load gate clean (51/51 layers,
Vulkan0 75912 MiB, 78 GiB declared stands); gateway acceptance http 200.
Fingerprint to check every cycle, first thing:
`git -C /data0/inference/llama.cpp grep -c n_layer_dense_lead origin/master -- src/models/bienenelfe1.cpp`
→ non-zero (or `merge-base --is-ancestor <PR head> origin/master`) means **patch the profile to
mainline now**: build the tip, load gate, `adopt.sh --profiles kolibri-1.1-q8-cq8 --new-vulkan <tip tree>`,
then `builds-audit.sh --archive` and drop the `forks.tsv` row. Fork builds of a PR are a stop-gap with a
named owner; leaving one pinned after the merge is the failure this section exists to prevent. The
`forks.tsv` marker must name the file as it exists on **master** — after the rename that is
`src/models/bienenelfe1.cpp`, not the fork's `src/models/kolibri1.cpp`, or the merge check can never
match.

Vulkan, not ROCm, for this one: measured on the fork build, prefill parity but decode 37.28 vs 29.96 t/s
at depth 0 and 34.42 vs 28.57 at 2048 — and the PR adds no ggml-vulkan code, so the Vulkan build is the
plain upstream Vulkan stack.

Recipe and numbers: `references/kolibri.md`. A `PR` build is the only exception to "a profile pins a
tree the update cycle produced" — write it in the report as FORK-PINNED, never as an upgrade.

## The scripts (each one prints its own `VERDICT:` line)

| script | what it does | loads weights |
| --- | --- | --- |
| `lib.sh` | sourced by all: paths, ports, `mem/ladder/assert_no_backend/assert_ports_free`, `sweep`, `pf <profile> <field>`, `shard_gib`, `payload`, `csv_row`, `require_profile` | no |
| `inventory.sh [--min-gib 10]` | refresh `data/inventory.tsv|md` + `data/targets.tsv` (IN-CATALOGUE / NOT-IN-CATALOGUE / CANDIDATE) | no |
| `self-check.sh [--no-inventory]` | does the skill still match reality (paths, harnesses, tools, drift, missing baselines); `DEEP=1` also checks every pinned tree is complete + self-contained | no |
| `preflight.sh` | memory, running backends, tip vs built shas vs pins → `VERDICT: ALREADY-LATEST / NEWER-BUILD-NOT-PINNED / UPDATE-AVAILABLE` | no |
| `kolibri-check.sh` | is kolibri-1.1 servable yet (`leading_dense_block_count` merged?) | no |
| `fork-check.sh [--quiet]` | per `data/forks.tsv` row: is mainline carrying the fix yet? → `VERDICT: MAINLINE-READY` (exit 3) / still needed | no |
| `fork-build.sh <profile> [vulkan|rocm|both]` | build a PR head that is pinned for exactly one profile (fetches into `refs/forks/…`, moves no HEAD, builds versioned trees) | no |
| `builds-audit.sh [--archive] [--min-age-days N]` | classify every build tree IN-USE / YOUNG / ARCHIVE-CANDIDATE, `--archive` moves the dead ones to `llama.cpp-archive/` and records them | no |
| `diff-screen.sh <old> <new>` | commits, churn in the backends/loader/quant, risk lines | no |
| `build.sh <sha10> [vulkan|rocm|both] [--dry-run]` | versioned detached-worktree builds, idempotent, self-containment check | no |
| `safety.sh <memory-gib>` | the gate a load step must pass (one GPU stack, ports, ladder) | no |
| `ab.sh <profile> --capture [--need-gib n]` / `--old <exe> --new <exe> [--gate] [--arm a]` | capture the production argv; build-vs-build decode at ~24.5 k depth with the regression gate | yes |
| `probe-load.sh <profile> [--executable] [--variant] [--ctx n] [--need-gib n] [--depth] [--stage prepare|measure|once]` | the load gate on the arm port: buffer/device lines, `/tokenize` + `/completion`, error count | yes |
| `bench.sh <profile> [--executable p] [--tag t] [--need-gib n] [--set KEY=VALUE …]` | llama-bench grid row through `tools/probes/bench-build.sh` (NGL FA B UB CTK CTV THREADS DEPTH PP NG), appended to `data/bench-log.csv`; does NOT carry `--lora`/`--mmproj`/draft — use `ab.sh`/`probe-load.sh`/`gateway-check.sh` for those profiles | yes |
| `gateway-check.sh <profile> [--slot slot-N] [--depth n] [--max-tokens n] [--keep] [--need-gib n]` | one real request through the gateway on probe ports (polls `/health` first) | yes |
| `adopt.sh --new-vulkan <tree> [--new-rocm <tree>] [--all|--profiles …] [--dry-run]` | repoint the catalogue per profile, keep each profile's backend, validate JSON, back up | no |
| `report.sh [--since YYYY-MM-DD]` | the verdict table + drift + targets | no |
| `clean-sweep.sh` | teardown of what the skill started (recorded pids + probe-port listeners only) | no |

## Why every step is a file

The deterministic work — gates, argv rewriting, port sweeps, payload shapes, ledger rows — lives in
`scripts/`, and `self-check.sh` fails if a script named in this file is missing, not executable or does
not parse. Nothing above is "run this snippet by hand": a step you improvise is a step that will be
improvised differently next time. The model reads the scripts only to pick the next one and to
interpret their `VERDICT:` lines.

`guard_self` re-execs every script under `timeout -k`, so no step can run unbounded even when the
caller forgets; `SKILL_TIMEOUT` overrides, exit `124` means the cap fired.

## More detail

- `references/measure.md` — the load-line table, the tuning grid with the measured numbers, the
  failure-shape table (device loss, `check_tensor_dims`, pinned-allocation failure, ctx init spin),
  the per-target cost table, and the operator decisions this skill must not re-open.
- `references/kolibri.md` — kolibri-1.1: the blocker, the PR, the fork build, the config recipe and the
  measured numbers.
