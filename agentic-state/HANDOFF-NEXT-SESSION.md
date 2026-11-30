# HANDOVER — read this before touching `mai-server`

Rewritten **2026-11-20** at the end of the session that finished the vocabulary rename, the slot
table, the per-profile engine binding (A0/A1/A2a-c/A5) and adopted a newer llama.cpp. Everything here
is measured on this box unless it says "planned".

## Update 2026-11-30 (latest session — supersedes the table below where they differ)

| | |
|---|---|
| tip | `6fd8193` (D84) ← `91f5f31` (SW fix) ← `46a4536` (D83) on `vibed` |
| default chat model | **`ternary-bonsai-2.5-27b-q2-0-mtp-max`** — `.env` DEFAULT_LLM + `chat_model.json` agree (D84); reasoning model (answers in `reasoning_content`), 28 GiB footprint, guard ok at reserve 6 |
| llama.cpp | new build `build-vulkan-9a278b02b8` (12855); only Ternary Bonsai + flash-next use it, swift15 stays on 12557 (measured no gain) |
| chat UI | `/chat/service-worker.js` now gets the kill switch — fixes the "loading model" loop caused by the stale precached document (unreviewed §44). **Open: operator has not yet confirmed recovery in the real browser** — if it still loops after a hard reload, investigate from the log |
| open tasks | Kolibri 1.1 (blocked on PR #32891, recipe in `PROGRESS.md`); catalogue-wide build-adoption pass (queued, operator); §29e second-concurrent-SD item; measure `memory-gib` per profile instead of deriving |
| gates | unchanged: 89 + 16 + 43 + 83 (+1 ignored) + 13, fmt empty, `gw-server --lib` parallel green |
| tree | clean except `agentic-state/` (working state); `tmp/` deleted per operator request (2026-11-30) |

| | |
|---|---|
| branch / tip | **`vibed`** (pinned 2026-11-20 from `chat-model-tracking`; pushed to `origin/vibed`), tip the commit that carries this file |
| gates | `cargo test --release --workspace -- --test-threads=1` → **89 + 16 + 43 + 83 (+1 ignored) + 13**; `cargo fmt --all --check` **empty** (pinned toolchain 1.98.0) |
| workspace | **no untracked files** (cleaned 2026-11-20) |
| catalogue | **50 profiles = 50 process groups**, **110 model ids** (50 names + 60 aliases), **613 `/v1/models` entries**; every file has `"backend": {"kind": "llama-cpp", "config": {"executable": …}}`; **46 Vulkan, 4 ROCm** |
| engine | 49 profiles on llama.cpp **`b94959a64` (build 12557, 1.0.0-dev)** via `build-{vulkan,rocm}-b94959a64d/`; `inkling-2-mini-ud-q8-k-xl-cq8` (added 2026-11-24, D81) pins **`af5c58347f` (build 12679)** in `build-vulkan-af5c58347f/` because its `inkling2_loop` layout needs upstream #32694+#32704. `build-rocm-af5c58347f/` also exists (D82) — built only to measure the backend comparison, **no profile names it**. The previous `dd6b945be` (build 12315) trees and the two original `build-*` dirs are still on disk as rollback |
| box | nothing of the session left running |
| tools | this repo: `tools/llama-build/` (build trees), `tools/probes/` (measurement harnesses). Examination repo: `audit_profile_configs.py`, `apply_profile_configs.py`, `adopt_build.py`, `bench_profiles.py`, `fold_alias_configs.py` |

Read in this order: §1 state → §2 vocabulary → §3 rules as implemented → §4 open work (the order!) →
§5 traps → §6 verify in ten minutes → §7 evidence. The architecture plan is
**`agentic-state/BACKEND_ABSTRACTION_DESIGN.md`** (its §9 is the step list, §9b the decisions).

---

## 1. State: what is done, what is next

**Done (all 2026-11-17…20, each its own commit)**

* **Vocabulary (B)**: a catalogue entry is a **profile**; the KV identity is a **slot**
  (`4f12fce`, `18924b7`). `docs/kv-cache-profiles.md` → `docs/kv-cache-slots.md`.
* **A0 — ten slots, fixed, all routable** (`09948e5`): `slot-4…slot-9` added;
  `DEFAULT_ENABLED_SLOTS`, `Slot::enabled`, `--kv-cache-profiles` and `KV_CACHE_PROFILES` deleted.
  Startup line: `slots=10 table entries (fixed), routed: slot-1, … slot-9`. The five launchers pass no
  slot flag.
* **A1 — `backend` is required and validated** (`54f3cbc`): adjacently tagged
  `{"kind": "llama-cpp", "config": {executable, env}}`; the loader validates/canonicalizes the binary
  like `model-path` (exists, is a file, is executable) and *skips* a profile that fails; a missing
  `backend`/unknown `kind` is a load error. All 49 files stamped: **45 Vulkan, 4 ROCm** (the four
  `qwen3.8-flash-next-ud-q4-k-xl-*` profiles — the operator's measured exception). Since D81 the
  catalogue is 50 files, **46 Vulkan / 4 ROCm**.
* **A2a — the profile's binary and env reach the process** (`93f321a`): `LlamaCppConfigArgs` carries
  `executable` + `env`, **both in `group_key()`**; the spawn uses the configuration's binary; env is
  merged deployment-first, profile-second.
* **A2b — `AcceleratorBackend` deleted** (`cf64c36`): `--rocm`/`--vulkan` are gone (passing one warns),
  the Vulkan env moved into the launchers, the orphan reaper matches binary **name** + our ports.
* **A2c — the build identity is a set** (`11459d7`): `SweepPolicy.current_builds`, set-aware restore
  check, per-binary identity from `catalogue_build_identities()`. *This repaired a persistence outage
  A2b caused* (the identity had been probed from the fallback name → no manifests → no KV restore).
* **A5 — SD's binary is deployment config** (`3b9d56f`): `SD_CLI_EXECUTABLE` (full path, no default);
  unset → the route answers `503` with the reason. SD stays a route+service pair, **not** an engine.
* **D80** (`3ab57af`): `DEFAULT_EMBEDDINGS` (env-else-constant), symmetric with `DEFAULT_LLM`.
* **Engine upgrade**: llama.cpp `b94959a64` adopted in all 49 profiles (`7e0b97f`). Measured before
  adopting, same argv/prompts, median of 2: Flash-Next 262k **ROCm 17.05/16.53 → 18.08/18.22**
  (+6 % decode) and **Vulkan 21.87/21.85 → 23.08/32.71** (+5.5 % / +49.7 %).
* **D81 (2026-11-24): the catalogue gains `inkling-2-mini-ud-q8-k-xl-cq8`** — the first profile on a newer
  engine (`build-vulkan-af5c58347f`, build 12679). Data-only commit: one JSON file plus README/PLAN/
  unreviewed-areas §42. Measured, not derived: `memory-gib: 29` (the `MemAvailable` a start consumes,
  28.54 GiB), served in 4 s through the gateway with vision answering correctly, pp/tg identical at
  131072 and 262144 because 40 of the 48 cache slots are windowed at 1024. Its unverified list is §42 of
  `docs/unreviewed-areas.md` (NVFP4 kernel path, the pinned-memory warning, KV save/restore, effort
  aliases, dspark).
* **D82 (2026-11-24): D81 re-checked, and the onboarding procedure became a document.** The model file was
  renamed `.gguf_file` → `.gguf` (operator: consistency; the loader never reads extensions — the layout is
  `general.architecture: inkling2_loop` + 744 tensors) and the load was re-verified through the gateway
  (613 ids, `n_ctx_slot = 65536`, 200, `CLEAN`). `build-rocm-af5c58347f` was built so the backend choice
  became a **measurement instead of inherited policy**: same flags, live desktop, `-d 24576` → Vulkan
  `mlock` 199.96/200.26/191.12 pp and **15.38 tg**, ROCm `mlock` 133.12/130.16/122.19 and 12.16, ROCm
  `-lm none` 133.84/129.93/121.76 and 11.69 — **Vulkan wins 1.55× pp / 1.27× tg, so D52 holds**; two
  inherited claims shrank (ROCm's `-lm none` fast path is not faster here; D64's ctx-init hang belonged to
  `mmap` + GPU experts at 104 GiB, not to ROCm). Live-desktop `MemAvailable` consumption 26.70 GiB at
  `-large` and 30.10 GiB at `-moderate` (quiet box 28.54) — `memory-gib: 29` stays as the upper side.
  Device limits bound the quants: Vulkan `fp16: dot2 | bf16: 0 | fp4: 0`, ROCm `gfx1151, VMM: no` — the 40
  NVFP4 and 330 BF16 tensors are dequantized on both paths. The procedure + harnesses are
  **`docs/model-onboarding.md`**; dspark drafting was dropped as not relevant.
* **Tooling**: `tools/llama-build/` (versioned `build-<backend>-<sha>` trees from a `git worktree`, an
  `ldd` self-containment guard, `builds.csv`), `tools/probes/` (the measurement harnesses the docs cite:
  the five older ones plus `gateway-load-probe.sh`, `bench-build.sh`, `mkpayload.py` added 2026-11-24 for
  D81/D82).

**Verified live at the end of the session** (the deliverable): `qwen3.8-flash-next-ud-q4-k-xl-262k-cq8`
loaded on its own ROCm tree, answered at **~16.8–18.1 t/s**, and a slot switch produced
`kv-save: wrote 3182 tokens (524254048 bytes)` on both slots and on return
`kv-restore: restored 3182 tokens (524254048 bytes)`.

**Re-verified 2026-11-20 (start of the A-step session)** on a box with nothing running: gates green
(163 + 16 + 43 + 26 [+1] + 13 at that point), `./run_rocm.sh` (then the launcher; now `./run.sh`) starts
and `/chat/` answers **200** in 18 s (the http form answers `000` — no `--no-https` in the launcher), one `llama-server`
with `--alias` (the tracked 262k profile, loaded by the chat-model ensure), **0**
`amdgpu_vm_validate` lines, and `bench_profiles.py --gate` on the ROCm tree measured
**17.21 prose / 16.94 structured / 181.3 prefill**, i.e. **−4.8 % vs 18.08** for `b94959a64` on the
same backend — inside the 5 % gate, but at its edge (the run-to-run spread on this box is ±5 %;
the `mlock` 111 GiB shape is the noisy one).

**A3 + B1a/B1b/B1c re-verified live, end to end** (spare ports, chat route, one 111 GiB load): the
store opens at `~/.cache/mai-server/llama-cpp` and the startup line reads
`using cache_root '~/.cache/mai-server' (kv persistence: on, 64 GiB, 6 days)`; an 8452-token prompt
on slot-1 followed by a slot-2 request produced `kv-save: wrote 8459 tokens (610649092 bytes) to
'p1__b891333b76ac2627.slot' (+ manifest)` — logged by `inference_backends::llamacpp::slotcache::cache`,
i.e. the engine did the work after the gateway asked through the port — and the return produced
`kv-restore: restored 8459 tokens (610649092 bytes)`. The blob and its 497-byte header are in the
new directory. 0 `amdgpu_vm_validate`, 0 OOM lines, nothing left running. B1c's state-dir move was
checked the same way: a chat completion recorded
`{"alias":"qwen3.8-27b-swift15-gsq-rco-iq3-cq8-max"}` at `~/.cache/mai-server/chat_model.json` and
nothing inside `llama-cpp/`.

Two probe lessons, so nobody re-learns them: (1) a second short request on the same slot shrinks
`n_prompt_tokens` to ~57, below `min_tokens`, so a switch probe must switch while the slot still
holds the big context; (2) `/chat/` alone only triggers the **chat-UI ensure** (`ensure_any…`, no
alias recorded) — to exercise the tracked chat model you need a real `/api/v1/chat/completions`.

**Next, in this order** (from the design note §9; do not reorder without reading why there):

1. ~~**A3** — `cache_root`~~ **landed 2026-11-20**: the cache root is the user's
   (`$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server`, `~/Library/Caches/mai-server`,
   `%LOCALAPPDATA%\mai-server\cache`), overridable by `--kv-cache-root` / `MAI_KV_CACHE_ROOT`
   (CLI > env > OS default), and `using cache_root '<path>' (kv persistence: on|off, <cap> GiB,
   <age> days)` is logged on **every** start. The store is `<root>/llama-cpp`; an explicit
   `--kv-cache-persistence-location` still names the directory itself and wins. No derivable root
   (no `HOME`) → warn + persistence off, never a guess (design §9b-5). The *alias-gone* deletion
   rule is **not** in yet — today's `pN__<key>.slot` name has no alias in it; it arrives with
   B1/B3 (`<root>/llama-cpp/<slot>/<alias>.slot`).
2. **B1 — the engine owns the slot cache: COMPLETE 2026-11-20.**
   * **B1a** (`9133f6d`): `KvCacheStore`, the header (`KvCacheManifest`), the config key/naming and
     the `/slots` client **moved** from `gw-server` into
     `inference-backends/src/llamacpp/slotcache` (`store.rs`, `manifest.rs`, `client.rs`). 49 tests
     travelled; the client now takes the api key as a string instead of `SecurityConfig`.
   * **B1b** (`aaa7869`): `LlamaCppSlotCache` (`cache.rs`) — the *protocol*: `save(slot_index)`,
     `restore(slot_index)`, `note_running(cfg)`, `usage()`, `slot_state()`, the §8 manifest-first
     order, the `min_tokens` gate, "a clean slot is never written" (the persisted token count
     replaces the gateway's dirty flag with a fact from `/slots`), the pre-save `statfs` and the
     post-save budget. 8 new tests.
   * **B1c** (this session): `SlotCacheOutPort` in `domain/ports/mod.rs`; `SlotCacheAdapter`
     (`infrastructure/adapter/slotcacheadapter.rs`) maps `Slot` → the engine; the controller adapter
     calls `note_running(args_handle)` on every start, so the cache always describes the running
     process; `DefaultModelsService`'s six `kv_*` fields became one `Option<Arc<dyn SlotCacheOutPort>>`
     plus a `state_dir` for its **own** state; `KvSlotState.dirty` and the 25 service-level
     protocol tests are gone (the protocol is the engine's, and its 49+8 tests live there), replaced
     by 16 port-level tests including the acceptance case
     `an_engine_without_persistence_is_never_asked_and_reports_off`.
   * **Acceptance met**: `rg '\.slot|manifest\.json|config_key_of' gw-server/src` matches only
     *doc comments* about the history and the port's own `slot_cache`/`slot_state` identifiers —
     no file name, no header, no cache key in code.
   * **Note for the next session**: `chat_model.json` moved to `<cache root>/chat_model.json` (the
     gateway's own state dir, one level above the engine's `<root>/llama-cpp`). A deployment
     upgrading across this change forgets its tracked model once.

3. **B3 (policy plumbing, before or with B2)**: `CachePolicy { root, max_bytes, max_age_days,
   min_tokens }` handed to the engine at construction, enforced on start (unknown alias, age, cap),
   `usage()` reported. The **alias** rule needs an on-disk identity that today's naming does not
   have: `pN__<config key>.slot` in one flat directory (kept on purpose in B1 — `--slot-save-path`
   is fixed per process, so per-slot subdirectories as §4 sketches cannot work; the engine passes
   its single store dir to the child). Adding `<slot>__<alias>` to the name, or the alias to the
   header, is a format change for that step.
4. **B2** — `start(target)`/`stop()` replace the §9 case table; the embeddings arm is
   `EngineTarget::Embeddings { alias }` (no slot); `stop()` persists when capable. Deletes
   `KvSlotState.last_known_cfg` / `dirty` / `last_n_prompt_tokens`.
5. **C1** — `EngineLaunch`/`EngineState`: get llama.cpp **types** out of the port signatures.
   Measured blocker: 239 `LlamaCpp*` references in gw-server, two of them in trait signatures.
   Depends on B1 (`config_key` moved with the store — done in B1a).
6. **C2** — rename the remainder; acceptance `rg '\bLlamaCpp' gw-server/src` matches nothing outside
   the loader's `kind` arm.
7. **C3** — a fake engine served through the API routes proves the port is real.

**Open decision** (design note §9b): a bad `executable` path currently *skips the profile* (like a
missing `model-path`); the alternative is failing the whole load. Nothing else is undecided.

**Not started, not scheduled:** the §29e leftover (a *second* concurrent SD request on the same config),
and measuring the whole catalogue's `memory-gib` per profile instead of deriving it.
**Queued by the operator (2026-11-24, D82): the catalogue-wide build-adoption pass.** 49 profiles still
run build 12557 while one runs 12679; the pass is `tools/probes/p33-coldbox.py` to capture each profile's
real argv, then bench that argv on `b94959a64d` vs `af5c58347f` per backend (`tools/probes/bench-build.sh`,
or `/data0/dev/qwen38_flash_next_examination/bench_profiles.py --argv-file …`, which the two build scripts
print as their epilogue), recording pp/tg at a realistic depth **and** the `MemAvailable` delta, and only
then repoint `backend.config.executable` in bulk (`apply_profile_configs.py`, or `adopt_build.py` — a
blanket `--executable` moves the cpu-moe profiles to Vulkan and breaks them). Serial runs only, one
variable per run, and read `bench.csv` before appending. Do **not** fold this into a model-onboarding
step: it is its own measured pass over 49 profiles.

## 2. Vocabulary (one word per concept — do not mix them)

| term | is | is **not** |
|---|---|---|
| **profile** | one catalogue entry: a fixed serving configuration (model + runtime + request-defaults + capabilities + backend), published under one **primary model id** plus aliases. One profile = one process group. | a model file (several profiles may share one GGUF with different runtime), an engine, a slot |
| **model id** | a name a client uses — a profile's primary name or one of its aliases | an internal identity |
| **slot** | the KV identity `p0…p9` ↔ `/slot-0…slot-9`/`default`. The chat slot has no URL (D43) | a llama.cpp `--parallel` slot (S=1, D71) |
| **engine** (≡ backend kind) | the inference implementation (`llama-cpp` today) | a build or a graphics API |
| **executable** | one binary of a kind; **the path is the only thing naming vulkan/rocm** | a flag, an enum |
| **role** | completions (slot-bearing) vs embeddings (alias only) | a kind |
| **route** / **job** | HTTP surfaces (chat, API, SD) / one on-demand execution (the SD render) | a service or engine |

## 3. Rules as implemented (do not re-learn)

* **One `llama-server`** (`--parallel 1`, `id_slot 0`); a model switch is stop + start.
* **`/slot-1…slot-9` all route**; the table is fixed at ten (`--kv-cache-profiles` is gone). API routes
  are `/{slot}/api/v1/…`, the chat route is the bare host (`/api/v1/…`, `/chat…`).
* **The profile names its binary.** `backend.config.executable` is validated at load and canonicalized;
  `group_key()` includes it and the profile's `env`, so two profiles on different builds are two
  processes. There is **no** `--vulkan`/`--rocm`; a launcher that passes one gets a warning only.
* **KV persistence**: saves on switch, restores on return; the manifest's `llama_build` is checked
  against **every** pinned build (A2c), a blob from an unknown build is deleted, blobs of a pinned build
  survive. `min_tokens` (2048) gates the save.
* **The cache lives under the user's cache root** (A3): `$XDG_CACHE_HOME/mai-server` →
  `~/.cache/mai-server` (Linux), `~/Library/Caches/mai-server`, `%LOCALAPPDATA%\mai-server\cache`;
  `--kv-cache-root` / `MAI_KV_CACHE_ROOT` override (CLI > env > OS default), the store is
  `<root>/llama-cpp`, and `using cache_root '…' (kv persistence: on|off, <cap> GiB, <age> days)` is
  **always** logged. `<dir of the executable>/persisted_kv_caches` is dead — no default, no sweep.
* **The slot cache is the engine's** (B1a/B1b/**B1c**, 2026-11-20): the store, the header, the
  `/slots` client and the save/restore protocol live in
  `inference-backends/src/llamacpp/slotcache/` (`store.rs`, `manifest.rs`, `client.rs`,
  `cache.rs`). `gw-server` reaches it only through **`SlotCacheOutPort`** —
  `capability()`, `save(slot)`, `restore(slot)`, `usage()`, `slot_state(slot)` — so the gateway
  contains **no** `.slot` file name, no `manifest.json`, no `config_key_of`. The engine is told which
  configuration is running by the *controller adapter* (`note_running`, B1c), not by the service.
  The flat `pN__<key>.slot` layout stays: `--slot-save-path` is fixed per process.
* **Memory guard** (order): port check → D64 (ROCm `mmap`+experts) → D60 (`mmap`+experts > 60 GiB) →
  D62 (declared < GGUF size) → page-cache drop → `MemAvailable` gate. Refusal = one attempt, reason in
  a `503` body (D68). `memory-gib` = the **MemAvailable a start consumes** (D67).
* **Load modes**: `mlock` and `cpu-moe` only on a desktop; `mmap`+GPU-experts is refused (device loss on
  Vulkan, hang on ROCm); `ALLOW_LARGE_MMAP=1` is the cold-box override. **Vulkan cannot run the 16 GiB
  cpu-moe cache at all** — that profile is ROCm by construction.
* **One GPU stack at a time** (one slot, stop before start). Several build trees on disk are fine.
* **SD borrows the pool** (B3/D78): `stop()`-on-child-exit, one render at a time, lazy restore.
* **Chat is llama.cpp-shaped and leaving**: its own module `application/chat_router.rs`, neutral plumbing
  in `application/completions.rs`, nothing in `openairouter` depends on it. `DEFAULT_LLM` is the
  long-term default model; `DEFAULT_EMBEDDINGS` likewise.
* **`cargo fmt --all --check` is a gate**; never `git add -A`; `agentic-state/` is gitignored except the
  handoff and the design note (`git add -f`).

## 4. Traps that cost sessions (this session's additions marked ★)

1. **A moved checkout needs a rebuild** (`env!("CARGO_MANIFEST_DIR")` is baked in).
2. **`pgrep -f <pattern>` matches your own command line**; kill by the PID you spawned.
3. **A `#` inside a `\`-continued command line ends the command** (`bash -n` does not catch it).
4. **`mmap` + GPU experts is a fault**, not a preference.
5. ★ **Bulk text edits bite twice.** A blanket `profile`→`slot` replace turned *catalogue-entry*
   mentions into "slot" in README/AGENTS (including the JSON example's key), and a later splice mangled
   `kv_cache_store.rs` mid-function. Both had to be repaired. **Edit narrowly, compile between steps,
   and prefer a replayed deterministic script over surgical line surgery.**
6. ★ **`set -o pipefail` + a non-matching glob kills a script silently**: `SIBLING="$(ls dir-*/x | head -1)"`
   exits non-zero when the glob misses and `set -e` aborts with no output. Use `{ ls … || true; } | head -1`.
7. ★ **A fresh `git worktree` has no `tools/ui/dist`** (gitignored) and `LLAMA_BUILD_UI` defaults **OFF**,
   so CMake only *validates* the UI assets and fails with "missing required asset(s)". Reuse a sibling
   tree's dist or pass `-DLLAMA_BUILD_UI=ON`.
8. ★ **`llama-server` is a 17 kB stub** over `libllama-server-impl.so` + 29 sibling libs, `RUNPATH` = the
   absolute build dir. Keeping a "good binary" means keeping the **directory**; copying the stub would
   load whatever libs are at the original path. `ldd | grep -E 'lib(llama|ggml|mtmd)'` must resolve inside
   the tree.
9. ★ **The bench gate must compare like with like**: same profile **and same backend** (Vulkan is ~27 %
   faster than ROCm on the same profile), and it must read the previous row *before* appending its own.
   A captured argv carries `--api-key`, so requests need `Authorization: Bearer <key>`.
10. ★ **Adopting a build needs `adopt_build.py`, not a blanket `--executable`** — the catalogue is split
    by backend, and moving the cpu-moe profiles to Vulkan would break them.
11. Two sessions can commit into this checkout: check `git log` before and after a long edit.
12. A `/model` name ending in `-<digits>`/`-small`/`-min`/`-max` is parsed as a ctx suffix.
13. ★ **Never inline a chat body in a shell `-d`.** `-d "$(python3 -c 'json.dumps(…)')"` truncates and the
    gateway answers `error deserializing payload (expected json object): trailing characters at line 1
    column 54766` — and nothing loads, so `MemAvailable` looks unchanged and you chase the wrong thing.
    Write the body with `tools/probes/mkpayload.py` and send `-d @file`.
14. ★ **`pkill -f llama-bench` kills your own probe script** (its command line contains the pattern) →
    exit 137, no `CLEAN`. Match the exact name: `pkill -x llama-bench`. Same family as trap 2.
15. ★ **A big prompt is not a big context.** pp/tg are identical at equal prompt length on ctx 131072 and
    262144 for this model (SWA window 1024), so "262k is slower" was a prompt-length effect. Record the
    KV depth a bench ran at (`llama-bench -d`): pp512 @ `-d 8192` is 257.57 t/s, @ `-d 24576` is 199.96.
16. ★ **`awk 'NR==2' /proc/meminfo` is `MemFree`, not `MemAvailable`** — the guard and `memory-gib` are
    defined on `MemAvailable`, so measure with `python2/3 psutil` or `free -g` column 7.
17. ★ **An `edit` call is atomic**: one `oldText` that does not match silently reverts the whole call.
    Grep after a multi-edit call.

## 5. Verify in ten minutes

```bash
cd /data0/dev/rust/mai-server-vibe
git log --oneline -3 && git status --short            # clean, no untracked files
cargo test --release --workspace -- --test-threads=1   # 89 + 16 + 43 + 83 (+1) + 13
cargo fmt --all --check                                # empty
./run.sh &                                             # 0.0.0.0:8443, HTTPS, api key, reserve 6
curl -sk --compressed -o /dev/null -w '%{http_code}\n' https://127.0.0.1:8443/chat/  # 200
# (`./run_local.sh` = 127.0.0.1:11434, no TLS, no key. Verify the certificate the gateway serves:
#  openssl s_client -connect 127.0.0.1:8443 -servername w0zteduifhh6rjyc.myfritz.net | openssl x509 -noout -subject -enddate)
journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate                          # 0
pgrep -a llama-server | grep -- --alias                # one line
```

Both launchers pass `--memfree-reserve-gib 6`, and the `/chat/` request itself triggers the chat-model
ensure: it loads the tracked chat profile — that is why the memory drops while it loads. Stop the
gateway before running the bench. Measured 2026-11-20 with `run.sh`: `0.0.0.0:8443` listening,
`https://…:8443/v1/models` **200**, `/chat/` **200**, plain HTTP on 8443 refused (TLS only), the
served certificate `CN=w0zteduifhh6rjyc.myfritz.net` valid to 2026-12-13, and a **hostname-validated**
request (`curl --resolve <domain>:8443:127.0.0.1`, no `-k`) → 200. Over PLAIN the model list answers
without a key while `/api/v1/chat/completions` is **401** without one, 401 wrong, 200 right. The
*profile* chose the binary (`build-vulkan-b94959a64d/bin/llama-server` for the default 27B; the four
`flash-next-ud-q4-k-xl-*` profiles name the ROCm tree).

For the **deliverable** (the Flash-Next profile) use the harness instead of hand-typing:

```bash
cd /data0/dev/qwen38_flash_next_examination
./bench_profiles.py --profile qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 --gate
#   ~3-4 min: loads 111 GiB, prints decode prose/structured + prefill and the delta vs bench.csv
```

For a probe **never** use 8433/11440/11441 or the operator's 8443: spare ports are
`--no-https --port 18443 --llamacpp-llm-port 11999 --llamacpp-embeddings-port 11998`. `tools/probes/`
has the working harnesses (bounded job, captured argv, SSE-drop, P5.0 driver) — read a script's header
before running it; they load real models.

## 6. Where the evidence is

| what | where |
|---|---|
| every measured configuration | `/data0/dev/qwen38_flash_next_examination/LLAMA_STRIX_HALO_KB.md` §12.2 |
| engine upgrade comparison (b94959a64 vs dd6b945be) | `archive/evidence/bench.csv` (examination repo), builds in `/data0/inference/llama.cpp/builds.csv` |
| the abstraction design + steps + decisions | `agentic-state/BACKEND_ABSTRACTION_DESIGN.md` |
| the reviews of recent work | `docs/unreviewed-areas.md` §31–§41 |
| the SD borrow as measured (B3) | `agentic-state/SD_POOL_BORROW_TASK.md` + `docs/unreviewed-areas.md` §35 |
| how to add a model and compare builds/backends | `docs/model-onboarding.md` (harnesses: `tools/probes/gateway-load-probe.sh`, `bench-build.sh`, `mkpayload.py`) |
| inkling 2 Mini: header check, load lines, memory, Vulkan-vs-ROCm table | `docs/unreviewed-areas.md` §42, §42.1; `/data0/inference/llama.cpp/builds.csv` (both `af5c58347f` rows) |
| step history | `agentic-state/SESSION-LOG.md` (2026-11-14 →) |