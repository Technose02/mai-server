# HANDOVER — read this before touching `mai-server`

Written 2026-11-14 at the end of a long session that started as "run the 104 GiB model faster" and ended
up changing the memory guard, the load modes, the backend policy, the embeddings lifecycle and all 98
agent configs. Everything below is measured on this box unless it says "estimated".

**Read in this order:** §0 (what you are holding) → §1 (what changed and why) → §2 (the rules, as code)
→ §3 (the shipped configurations) → §4 (what to review) → §5 (the merge) → §6 (open work) → §7 (traps)
→ §8 (verify in two minutes). The knowledge behind it is in `../LLAMA_STRIX_HALO_KB.md`
(§3 the decode law, §12.2 every measured configuration, §20 the incident log).

---

## 0. What you are holding

| | |
|---|---|
| branch | **`branch-for-research-only`**, tip **`4335d3d`** (then merged into `chat-model-tracking`), 38 commits ahead of **`chat-model-tracking`**, which is an **ancestor** → the merge is a **fast-forward**, no conflicts |
| tests | `cargo test --release --workspace -- --test-threads=1` → **152 + 13 + 43 + 24 (+1 ignored) + 13**, all green (the review session's five guard tests, P5.4's eight, D68's four and P6.1's five are in those numbers) |
| binary | `target/release/gw-server`, built from this tree — **rebuild it after a move of the checkout** (§7.11) |
| configs | **51 files** (folded from 99 on 2026-11-16, D73) → 46 identities → **106 names** / **591 ids** — unchanged names/ids, proved by two oracles. The review session corrected 13 of them: `…-cq8` 113 → **108** GiB and the twelve gemma-12b files 60/69 → **16/26** (§4a) |
| backends | **ROCm is the desktop default** (`./run_rocm.sh`), Vulkan stays for the full-GPU profile and the `mmap` agents (`./run_vulkan.sh`) |
| box state | nothing running; `MemAvailable` ~121 GiB; **8 GiB of swap still held from the crash residue** (a `swapoff/swapon` or reboot returns it) |

Nothing of the operator's work is uncommitted except `Cargo.lock` (the `libc` dependency added for the
page-cache drop) — commit it with your first commit if it is still dirty.

---

## 1. What changed, and why (one row per decision)

The full text of each is in `docs/PLAN.md` §2 (D56–D67). The reason each exists is a measurement:

| id | change | the measurement that forced it |
|---|---|---|
| **D56** | `group_key()` is the canonical form of the argv: `cache_ram`/`fit` canonicalised, the seven sampling flags **removed from the spawn line** (they are per-request and the gateway injects them at the one `apply_request_defaults` site) | two configs with identical argv sat in different groups; the seven flags were baked into the first spawner's process while the key ignored them |
| **D57** | guard reserve 24 → **8 GiB** (operator directive) | 24 refused a correct start; history: the 06:35 freeze happened *with* 8 GiB, and 24 was chosen afterwards to make that shape impossible |
| **D58** | the gateway **drops the target model's page cache** (`posix_fadvise DONTNEED`, whole shard set + mmproj + draft) right before the guard reads meminfo, only for agents over ⅓ of RAM, only after the previous backend is stopped | `MemFree` 36.2 GiB next to `MemAvailable` 118.5: 80.9 GiB of the box's own GGUF cache made a correct start look impossible. `llama_serve.sh` always did this as preflight; the gateway never inherited it |
| **D59** | every agent is **gated on `MemAvailable`**; the `MemFree` tier is gone as a gate (being over ⅓ RAM now only decides "drop the cache first" + "warn") | three correct starts refused in one night (36.2, 83.4, 94.9 GiB free), the last **by 1.1 GiB** while 24 GiB was reclaimable; and the `MemFree` tier never predicted the failure it proxied (device lost at 115 GiB free) |
| **D60** | Vulkan: `load-mode: mmap` **without `cpu-moe`** above 60 GiB is **refused** (`ALLOW_LARGE_MMAP=1` is the cold-box override) | the shape that signed the desktop out three times |
| **D61** | first answer to "run it on a desktop": `mlock` at ctx 65536 → 21.8 t/s, 110 GiB | 21.87/21.68/21.82 t/s measured; the 65536 cut was later shown unnecessary (see D63/D67) |
| **D62** | (a) **aliases can only shrink** the window (`ctx_for()` clamps to the configured `ctx-size`); (b) a **fully resident** agent declaring **less than its GGUF shard-set size** is refused | the hole that let this session ship `memory-gib: 82` under a 104 GiB model |
| **D63** | **ROCm `cpu-moe` is the 262144-window path**: 16 GiB cache → 14.68 t/s / 32.6 GiB; 32 GiB → 15.32; 48 GiB → 13.24 (Vulkan cannot do it: `failed to allocate Vulkan0 buffer` above an 8 GiB cache) | measured four-arm table, KB §12.2 |
| **D64** | **ROCm is the desktop default**; the shape ROCm *hangs* on (`mmap` + GPU experts) is refused with a message naming `mlock`/`cpu-moe`/`run_vulkan.sh` | ROCm 27B (`mlock`) 19.73 t/s vs ~18.2 Vulkan; swift15 20.89; kolibri 29.67 |
| **D65** | **embeddings are a lazy, evicted tenant**: no embeddings backend at boot (`--eager-embeddings` restores the old behaviour), lazy load on the first `/api/v1/embeddings`, and **every LLM activation stops them before the memory guard runs** | the operator's requirement; verified live (port closed → open → closed, `died, restarting` = 0) |
| **D66** | **all 98 configs re-derived from the model files** (`audit_agent_configs.py` + `apply_agent_configs.py`): 96 `mlock`, 2 `cpu-moe`, **zero `mmap` + GPU-experts**; no name or id lost | KV from tensor shapes (validated against llama.cpp's own log lines), not from `block_count` |
| **D67** | **`memory-gib` is the `MemAvailable` a start *consumes***, not the footprint it holds: 111 not 116 for the 104 GiB agent; `run_rocm.sh` passes `--memfree-reserve-gib 6` | the agent declaring 116 could **never** start (124 needed, even a fresh boot gives ~121); measured consumption 110.7 (119.7 → 9.0) |

Also in this session, unrelated to serving: **D56 fixed a deterministically failing test** that the
previous handoff's "green" recipe had missed (`staticmodelconfig`'s legacy/nested equivalence — the
legacy reader did not apply P1.5's serde defaults, so a legacy file and an equivalent nested file
produced different `group_key`s), and the **pre-existing `kv_state_tests` parallel flake** was root-caused
and fixed (`temp_model_file()` created a path every test shares with a check-then-write; siblings
truncated it under another test's manifest check — 4/6 parallel runs red before, 0/10 after).

---

## 2. The rules as they are now implemented

### 2.1 Memory guard (`inference-backends/src/llamacpp/mod.rs`, `run_backend_process`)

Order matters and is load-bearing — each step was added to fix an observed failure:

1. **port bind check** (a bound port means an orphan; say so instead of a mystery exit 1);
2. **D64** `rocm_hang_shape(cmd, load_mode, cpu_moe)` → refuse when the backend is ROCm and the agent is
   `mmap` without `cpu-moe` (it spins at ctx init);
3. **D60** `mmap` without `cpu-moe` above 60 GiB → refuse unless `ALLOW_LARGE_MMAP=1` (Vulkan device loss);
   below that size: warn only;
4. **D62** `footprint_below_weights(...)` → for `mlock`/`none` agents, a declaration below the GGUF
   shard-set size is refused (the weights cannot be streamed in those modes);
5. **D58** drop the target's model page cache (only for agents over ⅓ of RAM);
6. **D59** gate: `memory_gib + reserve ≤ MemAvailable` (reserve from `--memfree-reserve-gib`, default 8;
   `run_rocm.sh` passes 6 so the 104 GiB agent fits).

`memory_gib` semantics (D67): **the `MemAvailable` the start consumes**. Measured anchors: 104 GiB MoE
`mlock` 262144 = 111 (holds 115.9); 27B = 30; `cpu-moe` 16 GiB cache = 34; `cpu-moe` 8 GiB = 25.

### 2.2 Load modes — which shape is allowed where

| mode | weights live in | safe on a live desktop? | use for |
|---|---|---|---|
| `mlock` | anonymous memory / `Vulkan0` device buffer | **yes** (measured repeatedly) | anything that fits resident (≤ ~114 GiB) |
| `cpu-moe` (+`mmap`) | experts read by the CPU from the page cache | **yes** (no userptr bulk) | MoE too big to pin; the 262144 window |
| `mmap` (GPU experts) | `CPU_Mapped` userptr pages | **no** — device loss (Vulkan) / hang (ROCm) | nothing except a genuine cold box with `ALLOW_LARGE_MMAP=1` |
| `dio` | direct I/O, no page cache | yes, but lazy dies → +33 GiB resident | not shipped |
| `mmap+mlock` | mmap + pin | looks like the middle ground, **is not** | `VmLck` 0.6 GiB measured: the pin never takes on this build |

### 2.3 Backend policy

- **ROCm (`./run_rocm.sh`) = desktop default.** Verified: 27B `mlock` 19.73 t/s (17.45 through the
  gateway), swift15 20.89, kolibri 29.67, `cpu-moe` 262144 14.68–15.32.
- **Vulkan (`./run_vulkan.sh`) = full-GPU profile and the `mmap` agents.** Vulkan reaches 21.5–22.4 t/s
  for the 104 GiB model but only from an essentially empty box, and 22 t/s at ctx 65536 with `mlock`.
- The switch is **process-wide** (`--rocm` / `--vulkan`), so an agent's config cannot choose it. Both
  launchers exist for that reason; `run_rocm.sh` carries `--memfree-reserve-gib 6`.

### 2.4 Embeddings (D65)

Lazy by default; the first `/api/v1/embeddings` starts `bge-m3`; **every LLM activation stops it first**
(`stop_embeddings_for_llm()`, called at the top of `ensure_requested_languagemodel_is_served`, before the
activation lock so the memory is free when the guard reads meminfo); a deliberate stop never restarts it.
Cost: ~0.5 s reload per embeddings request that follows a chat turn.

### 2.5 Catalogue tooling (project root, parent repo)

- `audit_agent_configs.py` — header-only audit (no model load, cached): weights per shard set, projector,
  **KV from tensor shapes** (`blk.N.attn_k/v` width = `shape[1]`; only layers that own a cache count —
  `block_count` over-estimates hybrid archs 4–8×), compute = `max(3, 7 % of weights)`.
- `apply_agent_configs.py` — applies the rules and rewrites **only `runtime`**. `MEASURED` table protects
  hand-measured agents from being recomputed. Reads the operator's original ctx from `/tmp/cfg_before`
  so a re-run can *raise* a window it lowered. **Re-run it after any model file is added/updated.**
- Both validated against llama.cpp's own log lines: `qwen4exp` 262144/q8_0 = 3.19 GiB (log 3264 MiB),
  `qwen35` 27B = 9.03 (log 8704); gemma4 from three real loads (17.0 / 25.9 / 55.7 GiB) because its
  header is unreadable for some quants and its hybrid attention defeats the shape-based KV.

---

## 3. The shipped configurations for the 104 GiB model (all measured)

| agent | mode | ctx | t/s | resident | needs `MemAvailable` |
|---|---|---|---|---|---|
| `…-ud-q4-k-xl-cq8-262k` | `mlock` | 262144 | **18.12** (18.65/17.58) | 115.9 GiB held, 111 consumed | 117 (reserve 6) |
| `…-ud-q4-k-xl-cq8` | `mlock` | 65536 | **21.82** (D61, standalone; **15.5-15.7** through the gateway on ROCm 2026-11-14 — see §4a/F6) | 110 GiB held, **107.7 consumed** | 114 (reserve 6) / 116 (reserve 8) |
| `…-ud-q4-k-xl-cpu-moe-262k` | `cpu-moe` 16 GiB cache | 262144 | **14.68** | 34 GiB + ~82 GiB cache | ~42 |
| `…-ud-q4-k-xl-lowram-cq8` | `cpu-moe` 8 GiB cache | 262144 | **9.06** | 25 GiB + cache | ~33 |
| 27B default (`…-27b-thinking-ud-q4-k-xl-cq8`) | `mlock` + MTP | 262144 | 19.73 (17.45 via gateway) | 30 GiB | ~38 |

Prefill, from the same runs: 236.8 (mlock 262k), 176 (mlock 65536), 72.7 (`cpu-moe` 16 GiB), 49.5 (32 GiB),
211 (27B). **The `cpu-moe` cache is a decode/prefill trade**: bigger cache = faster decode, much slower
prefill, more RAM.

**Read the GiB correctly** (this cost an operator round-trip): `cpu-moe`'s "34 GiB" is *unreclaimable
memory*; the expert bytes sit in the **page cache** (~82 GiB, reclaimable) and are mapped into the
process, so `ps`/desktop monitors report ~115 GB used. Total occupancy of this model is ~115 GiB in every
fast configuration — the difference is only device-vs-cache.

---

## 4. What you must review (in this order)

1. **The guard rewrite** (`inference-backends/src/llamacpp/mod.rs`, ~120 lines around the spawn): four
   refusals stacked (D64, D60, D62, page-cache drop) plus the `MemAvailable` gate. Check the ordering
   still matches §2.1 and that each refusal returns via `ProcessFinished(None)`.
2. **`memory-gib` semantics changed** (D67): every declaration in the catalogue is now an
   *available-consumed* number, not a footprint. If you tighten or loosen the reserve, re-verify the two
   biggest agents (`…-cq8-262k` 111, `kolibri-1-q8` 108) — `run_rocm.sh`'s `--memfree-reserve-gib 6` is
   what makes the first one start.
3. **The catalogue diff** (`git diff 341a8c5..HEAD -- staticmodelconfig/`): 98 files, only `runtime`
   fields. Confirm no name/alias/request-default/capability changed (they did not) and that
   `qwen3.8-flash-next-thinking-ud-q4-k-xl-cpu-moe-262k` kept `moe-cache-mib: 16384` (it is hand-measured).
4. **The two new refusal paths are behaviour changes**: `mmap` + GPU experts now fails fast on both
   backends. If any workflow depended on it (a cold-box batch run), it needs `ALLOW_LARGE_MMAP=1` **and**
   the Vulkan launcher.
5. **`docs/unreviewed-areas.md` §31** (written for you): what is *not* verified.
6. **The tests added**: `equivalent_spawns_are_one_group`, `per_request_fields_do_not_reach_the_process_argv`,
   `a_large_mmap_agent_without_cpu_moe_needs_an_explicit_opt_in`,
   `a_fully_resident_agent_must_declare_its_weights`, `the_resident_floor_sums_the_whole_shard_set`,
   `the_rocm_hang_shape_is_refused_only_on_rocm`,
   `an_llm_activation_stops_the_embeddings_backend_and_never_restarts_it`,
   `an_embeddings_request_still_starts_the_backend_lazily`.

### 4a. The review that was asked for — done 2026-11-14, findings in `docs/unreviewed-areas.md` §32

The review ran the §8 recipe plus live probes for both refusals and for the flagship agent. Five
defects, all fixed in the commits that carry this file; the rest of D56–D67 held up.

| | what was wrong | now |
|---|---|---|
| **F1** | `run_backend_process` dropped the target's page cache **before** the D64/D60/D62 refusals, so a refused start evicted the whole shard set and paid for it again on each of the 4 retries | drop moved to just before the `MemAvailable` gate (the order §2.1 always described); refusals cost nothing |
| **F2** | `…-cq8` declared **113** GiB (a footprint, under D67's old semantics), demanding 119–121 GiB available | declared **108** (measured 121.2 → 13.5 = 107.7 consumed) |
| **F3** | `apply_agent_configs.py`'s `MEASURED` table still said `mem=116`, so a re-run would have undone D67 | 111; `--dry-run` is 0 changes over 99 configs |
| **F4** | the gemma measured-KV override was keyed `gemma-4-12B` while the directory is `gemma-4-12b-it-GGUF` → 12 files at 60/69 GiB for a model measured at 17.0 | case-insensitive match; files now **16/26** |
| **F5** | both catalogue scripts pointed at `/data0/dev/qwen38_flash_next_examination/mai-server-vibe` (gone) and reported `configs 0` as success | path resolved via `MAI_VIBE_CFG`/old/new location; an empty catalogue is a hard error |

After the review, two following items landed in the same session: **P5.4** (`/model` readout, local
replies, `docs/unreviewed-areas.md` §33) and **D68** (refusals reported once with their reason, §34).

Still open from the review (**F6**): the ctx-65536 flagship measured **15.5–15.7 t/s** through the
gateway on ROCm against D61's **21.82** standalone. Two short samples (73–74 tokens), so it is a flag
and not a defect — but do not quote 21.8 t/s for that configuration without re-measuring it the way
§12.2 does (long generation, recorded box state).

---

## 5. The merge (it is a fast-forward)

```bash
cd mai-server-vibe
git status                                   # expect: only Cargo.lock dirty → commit it first
cargo test --release --workspace -- --test-threads=1     # 141+13+37+22(+1)+13
git checkout chat-model-tracking
git merge --ff-only branch-for-research-only  # chat-model-tracking is an ancestor: no conflicts
git log --oneline -3                          # tip must be 4335d3d + the review commits (+ your commits)
```

There is **no conflict to resolve**: `chat-model-tracking` contains `8fd6e54` ("added/fixed some static
model configs"), which is already inside this branch, and those files were re-derived in D66 on top of it.
`chat-model-tracking` exists only locally (not on `origin`).

Then continue the project's own progression (P5 is complete — see `docs/PLAN.md` and `AGENTS.md` §5):
the next planned items are P5.4 (`/model` with no argument answers locally — **not implemented**; a
command-only `/model X` currently still forwards an empty prompt, reproduced live 2026-11-14: the model
received a blank prompt and answered "The prompt shows only a blank?"), then §6.1 (the refusal retry),
then P6.1 (SD pool borrow; parked on D40), and the parked `slots.count` / S>1 (analysis in
`agentic-state/SLOTS_VS_PROFILES.md`).

---

## 6. Open work, in priority order

1. ~~**A guard refusal retries 4× then fails generically**~~ — **done 2026-11-14 (D68)**: a refusal is
   now `ProcessProtocol::ProcessRefused { reason, retryable }`; a *structural* one (port, D60, D64, D62)
   stops the waiter at once, a *transient* one (`MemAvailable` short, e.g. the previous backend's pages
   still on their way back) is retried inside the 4-attempt budget, and either way the client gets
   `503` + `{"error":{"code":"model_refused","message":<the guard's sentence>}}`. Both classes verified
   live, including the flagship agent loading through a transient refusal. Two traps are in §34:
   refusing *everything* permanently breaks a normal model switch, and a refusal must be **taken**, not
   remembered.
2. ~~**`/model X` as a sole message gets no local reply** (P5.4/D50)~~ — **done 2026-11-14**: bare
   `/model` answers locally (`chat model · serving · profile · kv`, no load), a command-only `/model X`
   switches and then answers with the state, and both honour `stream`. Verified live on spare ports.
3. **Stale page cache across models**: `cpu-moe`/`mmap` runs leave their GGUF pages behind (measured: 78
   GiB reclaimed by one `./dropfile`). D58 drops only the *target* model's pages. A sweep over the whole
   catalogue before a big start is ~10 lines and was offered but not built.
4. **P3.3's deferred arm** — `ngram-simple` on the 104 GiB agent, needs a cold box (≥112 GiB
   `MemFree`). Prediction: prose unchanged ~21 t/s, structured 45–60.
5. **R5 / PLAN §8-5** — real blob size per agent with SWA checkpoints (`kolibri` is the subject;
   `--slot-save-path` + `POST /slots/0?action=save`, then `--ctx-checkpoints 0`).
6. **Stream-key isolation registry** — still needs an operator decision (slot vs profile vs
   `X-Conversation-Id`) before code.
7. ~~**Alias folding (D66 proposal)**~~ — **done 2026-11-16 (D73)**: 99 → **51 files**, 48 folded as
   aliases, 106 names / 591 `/v1/models` entries unchanged (two oracles), `fold_alias_configs.py` in
   the project root re-runs as a no-op. Original text for reference: 98 files collapse to 46 identities;
   52 files differ only in
   `request-defaults` and should become aliases. Not executed.
8. **Swap residue** — 8 GiB held from the 2026-11-13/14 crashes; `swapoff -a && swapon -a` or a reboot.

---

## 7. Traps that cost sessions (do not re-learn)

1. **`mmap` + GPU experts is not a preference, it is a fault.** Three desktop sign-outs. Vulkan: device
   lost. ROCm: spins at ctx init. `mlock` and `cpu-moe` are the only desktop-safe modes, and they are now
   the only ones the gateway will start.
2. **A warning is not a gate.** The session's worst regression came from replacing a hard stop with a
   `WARN`; the sign-out happened with the warning printed on every line. If a shape is dangerous, refuse it.
3. **`MemFree`, `MemAvailable`, `Cached` and `RSS` are four different numbers.** `MemFree`+`Cached` looked
   "full" while 24 GiB was reclaimable; a `cpu-moe` process shows 77 GiB RSS of *mapped file pages*. Gate
   on `MemAvailable`, price with measurements, and never quote "RAM used" without saying which number.
4. **KV is not `block_count` × heads.** Only layers with `blk.N.attn_k/v` own a cache (`qwen4exp` 12 of
   48; `qwen35` 16–17 of 65). Guessing here made 262144 look impossible and cost the operator a window cut.
5. **The silence of `mlock` failures**: `mmap+mlock` reported `VmLck` 0.6 GiB — the pin never took. Always
   check `VmLck`/`Unevictable` before believing a mode is doing what its name says.
6. **The guard must be evaluated after the stop and before the spawn.** Stopping a backend later frees
   memory too late to matter (embeddings D65, page cache D58).
7. **Shells here are `dash`**: `source .env` fails silently and leaves `$MAI_SERVER_APIKEY` empty, which
   looks like "the gateway will not start". Use `bash -c 'set -a; . ./.env; set +a; …'`.
8. **Long runs must be detached** (`setsid nohup … &`) and polled — a foreground run is killed at the
   tool timeout, and a watchdog that scans `journalctl --since -5min` counts *stale* device errors from a
   previous crash (that "test" fired at second 0 and proved nothing). Anchor the journal baseline on the
   start epoch.
9. **`agentic-state/` is gitignored** — `git add -f` for anything there that must travel with the repo.
10. **Archive nothing on taste.** Every config in the catalogue fits at least one honest state; the
    numbers (not opinions) decide, and they are all in `audit_agent_configs.py`.
11. **A moved checkout needs a rebuild, and `cargo build` will not notice.** `env!("CARGO_MANIFEST_DIR")`
    is baked into the binary, so `target/release/gw-server` from the old location found no agent
    catalogue and panicked at `main.rs:770` with a bare `IoError(NotFound)` — no message about paths.
    `touch gw-server/src/main.rs && cargo build --release -p gw-server` (otherwise the fingerprints are
    unchanged and the build reports "Finished" in 0.1 s without relinking).
12. **`/model <name>` parses a trailing `-<digits>`/`-small`/`-min`/`-max` as a ctx suffix** (D19/D62),
    so an agent named `probe-mmap-90` resolves as agent `probe-mmap` — which looks like "no
    agent-configuration found". Name test agents without a numeric tail.
13. **A refusal is retried 4x**, and every attempt re-enters `run_backend_process`, so anything the guard
    does before its refusal check happens four times per client request (§6.1, still open).

---

## 8. Verify the state in two minutes

```bash
cd mai-server-vibe
cargo test --release --workspace -- --test-threads=1   # 141+13+37+22(+1)+13, ALL lines green
cargo test --release -p gw-server --lib                # parallel is green too (flake fixed)
./run_rocm.sh &                                        # ROCm, reserve 6, lazy embeddings
curl -s --compressed -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8443/chat/     # 200
journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate                            # 0
# what is actually loaded (one line, always true):
pgrep -a llama-server | grep -- --alias
```

To reproduce the flagship numbers, ask for the agent through the chat route (`/model …-cq8-262k`) and
watch the log for `needs 111 GiB + 6 GiB reserve; MemAvailable … - ok`; expect ~18 t/s and `MemAvailable`
~9 GiB while it runs.

## 9. Where the evidence is

| what | where |
|---|---|
| every measured configuration | **`../LLAMA_STRIX_HALO_KB.md` §12.2** |
| the incident log (§20, 6 entries) + 7 lessons | KB §20 |
| decode law / active bytes / E per access pattern | KB §3 |
| the four-arm tables (mmap / mmap+mlock / dio / mlock), cpu-moe cache matrix | `archive/evidence/*.csv`, `plan §2` D61/D63/D67 |
| the failed arms and why | KB §4.6, PLAN D60/D63/D64 |
| the catalogue run | `audit_agent_configs.py`, `apply_agent_configs.py` (project root) |
| this session's per-step log | `agentic-state/SESSION-LOG.md` (last row), PLAN D56–D67 |