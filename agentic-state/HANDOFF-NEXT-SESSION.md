# HANDOFF — state at the end of the 2026-11-13 (evening, second) session

Read this first, then the knowledge document (`LLAMA_STRIX_HALO_KB.md`, in the parent directory) — this
file is *state*, that one is *knowledge*. Nothing here supersedes the KB; where they disagree, the KB's
measurements win and this file should be corrected.

## 0. What this session did (all committed)

| area | state |
|---|---|
| **P3.4** | **done** — `--cache-ram` is an **on/off switch, not a graded knob**: ≥ 2048 restores the whole previous prompt (345 of 349 tokens, 1.1 % re-prefilled), `0` restores nothing (100 %). 8192/4096/2048 indistinguishable → keep 4096 machine-wide, 2048 for the big agent. `--no-cache-idle-slots` does **nothing** with `--parallel 1` (S>1 flag → parked with `slots.count`). `--cache-reuse` is **dead on every shipped agent twice over** (multimodal, and a non-shiftable memory), logged at `W`. Details: `agentic-state/P3.4-CACHE-RAM-FINDINGS.md` |
| **workspace was red at session start** | **fixed** — `staticmodelconfig::…::legacy_and_nested_forms_serve_identically` failed deterministically at HEAD (the handoff's own 139+13+37+13 recipe hides it: it names four suites and the failure is in a fifth). Cause: P1.5's serde defaults (`jinja`, `flash-attn`, `batch`, `ubatch`, `cache-reuse`) existed only on the nested `RuntimeParams`, so a legacy flat file and an equivalent nested file produced **different `RuntimeParams`** → different `group_key` and different argv. Fix: the legacy reader (`modelconfiguration.rs`) now borrows the same `pub(crate)` default functions |
| **`kv_state_tests` flake** | **root-caused and fixed** — `temp_model_file()`'s `if !exists() { write }` on a path every test shares: siblings truncated the same file while another test's manifest check read `len`+`mtime`. Reproduced **4/6** parallel runs, **0/10** after making it a locked once-per-process creation. No more `--test-threads=1` requirement |
| **group-key canonicity (the OPEN C6 line)** | **closed (D56)** — the key is now the canonical form of the argv: `cache_ram: null` ≡ `4096` and `fit: null`+`ngl` ≡ `--fit off` hash equal; and the seven sampling flags (`--temp --top-k --top-p --min-p --repeat-penalty --presence-penalty --seed`) are **removed from the spawn line** (per-request by design, injected at the single `apply_request_defaults` call site which every completion route goes through). Net: **equal key ⇔ equal argv** (modulo `--alias`/`--api-key`) |
| **the three reverted operator files** | **re-applied against the code, not guessed** — `docs/preview-v2/host-policy.json` (`mlock`, 2048/512, `reserve-gib` 24, `cache-ram-mib` 4096), `docs/preview-v2/agents/{coder,research}.json` (`spec-type` a **string** — the array form never deserialised; the `kv` block is not a schema field and is now a `_kv_comment`; shard `-00004`; no invented `memory-gib`), `docs/kv-persistence-and-agents.md` (same corrections + why `load-mode` is `mlock`). What the lost text actually said is unknown — `docs/preview-v2/README.md` says exactly that and lists what was re-applied and why |
| **P3.5** | **recommend retiring** (recorded in PLAN, not executed): the backend matrix is D52, and cross-backend restore is forbidden by `allow-cross-backend: false` **by design** — testing it cannot change a decision |

**Verification actually run this session** (all after the changes): `cargo test --release --workspace --
--test-threads=1` → **139 + 13 + 37 + 14 (+1 ignored) + 13** green, and `gw-server --lib` **10/10**
green in *parallel*; gateway on spare ports (`--no-https --port 18443`, backends 11450/11451) →
`GET /chat/` **200** (⚠ **only with `--compressed`** — a plain `curl` gets **415**; that is a
pre-existing header quirk, not a failure), `POST /api/v1/chat/completions` → a real completion from
`qwen3.8-27b-thinking-ud-q4-k-xl-cq8`; spawned argv grep: `--temp` **0 occurrences** (D56 took effect),
`--cache-ram 4096` present; `journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate` → **0**;
nothing left running, ports 8443/11440-11443 free.

## 1. What is open, in order

0a. **Embeddings are a lazy, evicted tenant now (D65, 2026-11-14).** No embeddings backend at boot
   (`--eager-embeddings` restores the old behaviour; `--no-default-embedding-startup` is accepted and is
   now the default), lazy load on the first `/api/v1/embeddings` request, and **every LLM activation stops
   it before the memory guard reads meminfo** — the order matters, otherwise the freed ~3 GiB never reaches
   the number the guard checks. The stop is deliberate (`stop_llamacpp_process`), so nothing restarts it;
   only an embeddings request does. Verified live on ROCm: boot 11451 closed → embeddings 200/port up →
   chat 200/port down + `stopping the embeddings backend before the LLM request` → `died, restarting` = 0.
   Cost: ~0.5 s per embeddings request that follows a chat turn. Tests:
   `an_llm_activation_stops_the_embeddings_backend_and_never_restarts_it`,
   `an_embeddings_request_still_starts_the_backend_lazily`.


0b. **ROCm is now the recommended desktop default (D64, 2026-11-14).** `./run_rocm.sh`; `run_vulkan.sh` stays
   for the full-GPU 22 t/s profile and the `mmap` agents. Verified on ROCm **through the gateway**, 0 kernel
   device errors: 27B default 17.45 t/s / prefill 211 (19.73 standalone), swift15 20.89 / 186.5, kolibri-1-q8
   29.67 / 338.7 (77.4 GiB pinned, converted from `mmap` to `mlock` this session with `memory-gib: 88`), the
   104 GiB `cpu-moe-262k` agent 14.68 / 72.7. The shape ROCm cannot do — `mmap` + GPU experts, which **hangs**
   at ctx init — is refused in `run_backend_process` (`rocm_hang_shape`, keyed on the binary path) with a
   message naming `mlock`/`cpu-moe`/`run_vulkan.sh`; `gpt-oss-120b-f16` exercised it: 503, refusal logged, no
   spin. Left on `mmap` on purpose: `qwen3.8-flash-next-*iq4-xs*` (87.2 GiB) and `gpt-oss-120b-f16` (60.9 GiB)
   — cold-box models that now refuse cleanly on ROCm. **Not yet verified on ROCm:** the remaining ~85 `mlock`
   agents (same code path as the four above; verify the ones you use).


0. **The 262144 window at ~15 t/s exists — on ROCm's `cpu-moe` path (D63, 2026-11-14).** Measured at
   **ctx 262144 with `q8_0` KV** (the operator's requirement), Verdict per arm, 0 device errors in all:
   Vulkan cpu-moe 8 GiB cache = 9.06 t/s (25.7 GiB); Vulkan 16/32/48 GiB cache = **fails** (`failed to
   allocate Vulkan0 buffer` — TTM wants physically free pages, the expert page cache holds them);
   **ROCm cpu-moe 16 GiB = 14.68 t/s, prefill 72.7, 32.6 GiB**; 32 GiB = 15.32 t/s, prefill 49.5, 48.1 GiB;
   48 GiB = 13.24 t/s, prefill 12.8, 65.2 GiB. Shipped agent
   `qwen3.8-flash-next-thinking-ud-q4-k-xl-cpu-moe-262k` (16 GiB cache, `memory-gib: 34`), verified through
   the gateway with `--rocm` (`/chat/` 200, real completion, argv `--ctx-size 262144 --moe-cache-mib 16384`,
   34.7 GiB **unreclaimable**). **Say "unreclaimable", not "RAM used":** with a realistic 5.4k-token prompt
   the same agent reports `Cached` 81.7 GiB, `MemAvailable` 91.5, process `VmRSS` 76.6 GiB and decode
   14.00 → 12.43 t/s, i.e. **~115 GB of the 125 GB box is occupied** (the experts live in the page cache and
   are mapped into the process). That is `cpu-moe`'s design, it is reclaimable, and it is not the crash
   class — but there is no fast configuration of this model that uses much less (KB §3: decode is weight
   traffic; the 72 GiB of experts must be in RAM or on disk at single-digit t/s). **The backend is process-level**, so `--rocm` applies to everything — and the default
   27B (`mlock`) measured **19.73 t/s** there (vs ~18.2 Vulkan), load 14 s, prefill 131, 0 errors, so the
   switch is not a regression. The trade of this profile is prefill (72.7 vs 196 on the full-GPU config) —
   that is the MoE cache's known cost (§4.3), not a bug. Vulkan stays best for the 22 t/s full-GPU config
   (which needs an empty box) and for mlock at 65536.


0. **Max ctx and alias safety (D62, 2026-11-14).** The shipped 104 GiB agent is `ctx-size: 65536`;
   **an alias can only shrink it** — `LoadedAgent::ctx_for()` clamps to the configured maximum, verified
   live by requesting `…-cq8-262144`: the running process had `--ctx-size 65536`, `/chat/` 200, 0 device
   errors. Aliases cannot touch `load-mode`/`memory-gib`/`cpu-moe`, so the crash shape (#2/#4/#6) is
   unreachable through them by construction. New: a **fully resident** agent (`mlock`/`none`, not
   `cpu-moe`) whose `memory-gib` is below the GGUF shard-set size is refused — that is the hole that let
   `memory-gib: 82` sit under a 104 GiB model. Arithmetic ceiling for this box today: resident ≈ 108.8 GiB
   baseline + 51 KiB/token, guard needs `resident + 8 ≤ MemAvailable 120.6` → **~76k tokens**; 262144
   needs ~119 GiB and is cold-box-only (mmap variant + ALLOW_LARGE_MMAP=1). Freeing the 6.7 GiB of swap
   (crash residue) is the cheapest way to raise that ceiling.


0. **DONE: the 104 GiB agent runs at 21.8 t/s on the live desktop — `load-mode: mlock`, ctx 65536 (D61).**
   Four arms measured on the real model (all `-ngl 99`, `-ot per_layer_token_embd=CPU`, q8_0 KV, 0 device
   errors): `mmap` 262144 = 21.5-22.3 t/s but **only from an empty box** (MemFree ~120; the same shape froze
   the session at MemFree 95 and 115); `mmap+mlock` = 22.4 t/s but `VmLck` 0.6 GiB — the pin never took, so it
   is mmap with extra steps; `dio` = 22.1 t/s with **Cached 0.0** but lazy dies without mmap → 119 GiB
   resident; **`mlock` + ctx 65536 = 21.7-21.9 t/s, 110 GiB resident, loads from a *full* box (MemAvailable
   88.5 with 68 GiB of it cache) and has no userptr mapping at all.** Shipped as
   `static_config_files/qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8.json` → `ctx-size: 65536`,
   `load-mode: mlock`, `memory-gib: 110`; verified through the gateway (`/chat/` 200, guard
   `110 + 8 ≤ 119.2`, a real completion). The trade-off is explicit: 65536 ctx instead of 262144, because
   under `mlock` the lazy `ple` table is resident — 262144 needs ~119 GiB and is a cold-box configuration,
   reachable only with `ALLOW_LARGE_MMAP=1` on the mmap variant (D60 refuses that shape by default, and
   that refusal is what stands between the desktop and a fourth sign-out). Lessons recorded: a guard keyed
   on memory keeps being surprised (D60 keys it on the configuration); "warm" and "cold" are not about
   uptime; and `mmap+mlock` is not a working middle ground on this build.
   Still open: a guard refusal retries 4× then fails generically (the number is static; one attempt, and
   the guard's line should reach the client), and a sole-message `/model X` gets no local reply (P5.4/D50).
0b. **The 88 GiB Flash-Next agent measured *reboot-only* — 2026-11-14, before D57, after an operator `/model
   qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8-small` was refused.** The guard needs `88 + 24 = 112` GiB
   on the `MemFree` tier; the best a **live desktop** produces, with `./dropfile` having reclaimed the
   model's own 86.6 GiB of page cache, is **106.2 GiB** → 5.8 GiB short. No flag/ctx suffix closes it
   (weights alone 77 GiB; the `-small` suffix changes the request ctx, not the declared footprint).
   While a desktop is in use, use `qwen3.8-flash-next-thinking-ud-q4-k-xl-lowram-cq8` — verified on the
   same busy box: 37 s load, **9.25 t/s** decode / 28.5 t/s prefill (the operator is running that agent
   as `…-lowram-cq8-max` at the time of writing). Two rough edges seen in that log and
   **not fixed** (they need decisions): a guard refusal is reported as `died, restarting (1/4)` ×4 before
   the request fails (the number is static — one attempt is enough, and the guard's own line should reach
   the client), and a sole-message `/model X` still forwards an empty prompt instead of getting a local
   reply (**P5.4/D50 is unimplemented**).

1. **P3.3's deferred arm** — `ngram-simple` on the **104 GiB Q4_K_XL** agent. Still blocked: it is
   `mmap`-only and needs **≥ 112 GiB `MemFree`** (a cold box). This session's `MemFree` was 17–54 GiB
   with the desktop live, so it was not run — no number, no claim. Prediction stands: prose ~21 t/s
   unchanged, structured 45–60 t/s. It is still the biggest remaining decode lever.
2. **R5 / PLAN §8-5** — real blob size per agent with SWA checkpoints. Not measurable on the 27B
   (`n_swa == 0`). Recipe now written down: `--slot-save-path DIR` + `POST /slots/0?action=save`,
   `ls -l`, then the same with `--ctx-checkpoints 0`, on a kolibri-class agent.
3. **Stream-key isolation registry** — still OPEN, still **needs an operator decision before code**
   (AGENTS.md §5). The question to ask is now precise: *is the isolation key the slot, the profile, or
   the `X-Conversation-Id`?* Every shape changes a client-visible contract (D40/D44/D45).
4. **P6.1** (SD pool borrow) — parked by the operator, fixes a live data-loss bug, waits on D40.
5. **`slots.count` / S>1** — parked. Analysis: `agentic-state/SLOTS_VS_PROFILES.md`. P3.4 adds one fact
   for it: `--cache-idle-slots` only becomes meaningful once S>1 exists.
6. Operator-only leftovers: `/` had ~43 GB free and `/var/log/syslog` was still un-truncated
   (`sudo truncate -s 0 /var/log/syslog`) — check `df` before any build.

## 2. Traps that cost hours today (do not re-learn)

* **`Cache` is not a leak, and `MemFree` is not the whole story — but the guard's big-agent tier needs it to be honest.** Any `mmap`/`cpu-moe` run leaves the GGUF in the page cache (80.9 GiB of 124.9 measured), so `MemAvailable` 118.5 with `MemFree` 36.2 is the *normal* state and a big-agent start used to be refused by its own cache. The gateway drops the target's cache itself since D58; `./dropfile` remains the manual tool, and it must never run while an `mmap` model is live (§7.10).
* **A "green" test claim can be a subset.** The previous handoff's recipe (`… → 139+13+37+13 green`)
  named four suites; the workspace has six and one of them was red at HEAD. Run
  `cargo test --release --workspace -- --test-threads=1` and read **every** `test result:` line.
* **`--load-mode mmap` is a correctness hazard on Vulkan**, not a preference: `CPU_Mapped` **userptr**
  file pages cannot be kept validated under desktop memory pressure → `amdgpu_vm_validate() failed` /
  `vk::Queue::submit: ErrorDeviceLost` → **freeze, session lost** (twice). `mlock` = a `Vulkan0`
  **device** buffer: same speed, stable. Diagnostic: `grep 'model buffer size' <log>`.
* **`--cache-reuse` is not the prefix-saving mechanism** — it is disabled with any projector and on a
  non-shiftable memory (KB §12.3c). Do not attribute a skipped prefill to it; check `predict_per_second`'s
  `cache_n` and the `cache_reuse … will be disabled` line.
* **Do not price anything with `MemFree` in a multi-arm run.** It drifted 17 → 54 GiB at constant
  settings (KB §12.3c). Only a pair read in both orders says anything.
* **Size a model by its whole shard set** (shard 1 is ~10 MB), **never default to a >½-RAM model**, and
  the memory guard is two-tier (`MemAvailable` ≤ ⅓ RAM, `MemFree` above, reserve 24 GiB).
* **`agentic-state/` is gitignored by design** — `git add -f` for anything there that must be versioned.
* **The operator's editor has these files open**; a write can be lost to its next save. Assert your
  anchor, then grep your change back (a *missed anchor* looks exactly like a lost write).
* **Shells here are `dash`, not `bash`**: `source .env` fails silently and leaves `$MAI_SERVER_APIKEY`
  empty, which looks like "the gateway will not start". Use `bash -c 'set -a; . ./.env; set +a; …'`.
* **Start a long run under `nohup … &` and poll the log**; a `ctx_execute` call that waits in the
  foreground is killed at its timeout and takes the run with it.

## 3. How to verify the current state in two minutes

```bash
cd <mai-server checkout>
cargo test --release --workspace -- --test-threads=1     # 139 + 13 + 37 + 14(+1 ign) + 13, ALL green
cargo test --release -p gw-server --lib                  # parallel, must also be green (flake is fixed)
bash -c 'set -a; . ./.env; set +a
  LLAMACPP_LLM_PORT=11450 LLAMACPP_EMBEDDINGS_PORT=11451 ./target/release/gw-server \
    --no-https --port 18443 --vulkan --api-key "$MAI_SERVER_APIKEY" &'   # spare ports only
curl -s --compressed -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18443/chat/   # 200 (415 without --compressed)
curl -s -H "Authorization: Bearer $MAI_SERVER_APIKEY" -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"say ok"}],"max_tokens":8}' \
     http://127.0.0.1:18443/api/v1/chat/completions        # chat route = /api/v1/…, NOT /v1/… (404 by design)
journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate                          # must be 0
grep 'model buffer size' logs/<newest llama log>          # expect Vulkan0 ..., not CPU_Mapped
```