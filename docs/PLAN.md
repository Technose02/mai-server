# PLAN — llama.cpp integration rework

Authoritative plan. Background and evidence:
`docs/llamacpp-runtime-audit.md` (findings, measurements) ·
`docs/kv-persistence-and-agents.md` (agent/group/slot design) ·
`docs/preview-v2/` (target file shape).

Branch: `review/llamacpp-runtime-audit`. Status: **planning complete, nothing implemented.**

---

## 1. Goals and constraints

| | |
| --- | --- |
| Goal 1 | Agents with an arbitrary but **fixed** config (weights, ctx, sampling), each with its own KV context, N configurable (4 → 15+), no hard-coded count |
| Goal 2 | Stop paying a full reload for things that are per-request (thinking, sampling, ctx variant) |
| Goal 3 | Make long-prompt work cheaper (today: 12 k prefill ≈ 58 s, 100 k ≈ 11–14 min) |
| Goal 4 | Remove the memory cliff (11.7 GiB available, 26.8 GiB pinned by `mlock`) |
| Constraint | single user, one request at a time, one resident model; no concurrent batch |
| Constraint | production runs from a **different checkout** (`/data0/dev/rust/mai-server`); no unplanned restart |
| Non-goal | faster model switching (the 57 s weight load is irreducible) |

Baseline captured before any change (read-only, from the live process):

```
PP 254 t/s @2k · 212 t/s @6k · 209 t/s @12k (≈157 t/s effective on a 17k prompt)
TG 20–22 t/s · load 57 s · n_slots 1 · n_ctx_slot 262144
MemAvailable 11.7 GiB · GTT 67.8/115 GiB · VmLck 26.8 GiB · swap 0
```

---

## 2. Decision log (what we settled, including reversals)

| # | Decision | Why |
| --- | --- | --- |
| D1 | **Agent → Group → Slot**; groups are *derived* by hashing identity+runtime | weights and `ctx-size` are construction-time → agents with different ones cannot share a process |
| D2 | **`ctx-size` belongs to the group**, not the agent | otherwise a "32 k quick" + "256 k deep" agent on one model becomes 2 groups = 57 s reload per alternation. A group gets the largest window, agents just use less |
| D3 | Sampling/template params leave the process identity, become payload defaults | already per-request in the OpenAI API and already forwarded verbatim |
| D4 | Slots are **RAM**, agents are **disk**; never size slots by agent count | 15 agents × 256 k would be ~50 GiB of KV; `S = 1` for the 90 GB class, `S = 2` ≤ 60 GiB |
| D5 | Only one group resident → RAM = **max over groups** | makes 15+ agents affordable on 124.9 GiB |
| D6 | `--load-mode mlock` → `auto` (mmap) | 26.8 GiB of anonymous pinned memory prevents reclaim; published same-model test: mmap = 109 GiB available vs non-mapped = OOM |
| D7 | `-ngl` stays explicit; `--fit off` **explicitly** | `--fit` aborts when `-ngl` is set, so today it is dormant; making it active could *reduce* offload. Safety net ≠ speed win |
| D8 | Keep **Vulkan**; retire the ROCm path | ROCm PP only 1.2–1.5× better, TG far worse → break-even at <3 % output/prompt. One backend = half the surface |
| D9 | No extra slots / `--kv-unified` for *concurrency* | single-user requirement; concurrency wins do not apply |
| D10 | `min-tokens` for KV persistence = **2048** (was 4096) | blobs contain only used tokens: 2 k ≈ 26–66 MiB, saves ~10 s already |
| D11 | Gateway-side **manifest** for every KV blob | restore validates only magic+version; `GGML_ASSERT` is compiled out in Release → silent corruption |
| D12 | Delete the `-cq8` alias family | costs a 93 GB reload to save 1.7 GiB of KV on hybrid models |

---

## 3. Target architecture (one paragraph)

An **agent** owns the whole fixed configuration. Agents whose `identity` (model path, mmproj,
draft) and `runtime` (ctx, KV types, ngl, spec, overrides, slots) hash identically form a
**group** = one `llama-server` process. Inside a group, each agent gets a **slot** (`--parallel S`,
`id_slot` injected per request). Only one group is live; switching groups saves dirty slots to
disk, kills, loads, and restores the target agent's KV. `/agent/{agent}/v1/chat/completions` is
the only routing key; the client never names a model, a ctx suffix, or a thinking variant again.

---

## 4. Phases

Every task is independently shippable. "Window" = needs the production model unloaded.

### P0 — safety and correctness (no schema change, no client-visible behaviour change)

Can start immediately; cannot affect the running service (different checkout, tests are stubs,
no production ports).

- [ ] **P0.1 — metadata from the GGUF header.**
      Replace the server-polling updater (`staticmodelconfig/examples/update_static_config_files.rs`):
      parse `block_count`, `n_embd`, `n_vocab`, `n_ctx_train`, expert counts, tensor count and
      derived `n_params`/`size` offline. Kill the `localhost:11440` + `remove(0)` pattern.
      *Accept:* the three focus agents report 93.7 GB/177 B/2560, 12.1 GB/27 B/5120, 83.1 GB/~80 B/2560.
- [ ] **P0.2 — don't advertise what cannot start.**
      `StaticModelLoader::create_adapter`: `Path::is_file()` for model + mmproj + draft, one warning
      per skipped config. *Accept:* 34 currently-broken configs disappear from `/v1/models`.
- [ ] **P0.3 — fail fast.** `ensure_requested_languagemodel_is_served`: unknown/unloadable alias →
      immediate `Err` → 503 with reason. *Accept:* broken alias answers < 1 s instead of ~360 spawn attempts.
- [ ] **P0.4 — the API key never appears in argv or logs.**
      The secret is currently passed as `--api-key <key>` (visible to every local user via
      `/proc/<pid>/cmdline`) **and** the whole spawn command is logged at info level
      (`info!("spawning llama-server with command: {:#?}", cmd)`), which prints args *and* the
      env map verbatim.
      Fix: (a) hand the key to the child as `LLAMA_API_KEY` via the existing `env_handle`, or
      better as `--api-key-file` (0600) so it is in neither argv nor environ; (b) replace the
      `{:#?}` dump with a redacted rendering (`***`) for both args and env; (c) same treatment for
      `gw-server`'s own `--api-key` in `run_*.sh`.
      *Accept:* (1) `tr '\0' '\n' < /proc/<pid>/cmdline` has no secret, (2) no secret in the log
      file, (3) a request without the key still gets 401.
- [ ] **P0.5 — env map fix** (`gw-server/src/main.rs:120`): drop `GGML_HIP_ENABLE_UNIFIED_MEMORY`,
      `GGML_VK_NODES_PER_SUBMIT`, `HIP_LAUNCH_BLOCKING`; keep `GGML_VK_VISIBLE_DEVICES`;
      `HSA_OVERRIDE_GFX_VERSION` only if the runtime does not report `gfx1151` (it does).
      *Accept:* device banner unchanged, no new warnings, arg dump free of dead names.
- [ ] **P0.6 — memory guard** before spawn: `weights + slots×KV + cache-ram + reserve(8 GiB)`
      vs `MemAvailable`; log the projection, fail closed. *Accept:* the log line exists; an absurd
      config is refused instead of OOM-killing the host.
- [ ] **P0.7 — `load-mode: auto`, `--fit off` explicit, `--threads`/`--threads-batch` ≤ 16,
      `--threads-http` default, `--timeout` renamed to seconds and set deliberately.**
      *Accept:* cmdline in the log matches the host policy.

### P1 — agent/group/slot structure (the actual win)

- [ ] **P1.1 — schema**: `agents/{agent}.json` + `host-policy.json`; `ModelConfiguration` split into
      `identity` / `runtime` / `request-defaults` / `capabilities(derived)`; loader reads both old and
      new shape for one release.
- [ ] **P1.2 — group hash** (`hash(identity+runtime)`), startup grouping, one process per group.
      *Accept:* three agents on the same model file share one group and one PID.
- [ ] **P1.3 — agent routing**: `POST /agent/{agent}/v1/…`; resolve → inject `model`, `id_slot`,
      `request-defaults`; remove `/api/{n_parallel}/…` and the `-min/-tiny/…/-max` multiplication;
      `/v1/models` lists agents (not 500 aliases).
      *Accept:* thinking on↔off and ctx-suffix switch keep the PID and the KV.
- [ ] **P1.4 — sampling/template out of the process identity** (they become payload defaults only).
      *Accept:* changing `temperature` never restarts; client values still win.
- [ ] **P1.5 — delete dead knobs**: `jinja`, `no-context-shift`, `cache-reuse` (multimodal),
      `ContextSizeAwareAlias`. *Accept:* arg dump has no no-op flags.

### P2 — group switching with KV persistence

- [ ] **P2.1 — slot table + `activate(agent)`**: free slot → restore-if-blob; all busy → save LRU,
      restore target; pinned agents are never victims.
- [ ] **P2.2 — `Saving → Stopping → Starting → Restoring`** in `managed-process`
      (today: `cancel_sender → kill()`). Crash skips the save; that is a no-op, not an error.
- [ ] **P2.3 — manifest** next to every blob (`llama-build`, model path+size+mtime, `n-ctx-slot`,
      kv types, flash-attn, `n-tokens`, agent) + refuse on mismatch + startup sweep.
- [ ] **P2.4 — GC**: `max-total-gib`, LRU by mtime, per-group directories
      (`--slot-save-path …/kv/<group-id>/`, flat `<agent>.bin` — subdirs are rejected upstream).
      *Accept:* 15 agents × 12 k contexts consume a few GiB; a rebuild invalidates all blobs cleanly.

### P3 — measured tuning (needs **one window**, ~1–2 h, exclusive GPU)

- [ ] **P3.1** `GGML_VK_PERF_LOGGER=1` on a 12 k prefill → where does prefill time actually go
      (matmul variant, indexer, SSM)? Note: `matmul_id_*_iq4_xs_*_cm1` exists (coopmat), dense
      `matmul_iq4_xs_*` has no cm1 variant.
- [ ] **P3.2** batch/ubatch matrix `2048/512` vs `1024/256` vs `512/128`; threads `8/8` vs `16/16`.
- [ ] **P3.3** speculation: `ngram-simple` for the MoE agents on a real agentic prompt set;
      keep `draft-mtp` for `swift15` only if it beats greedy.
- [ ] **P3.4** `--cache-ram` 8192 → 4096/2048 with `--no-cache-idle-slots` vs on;
      A/B with and without `--mmproj` (mmproj silently disables `cache-reuse`).
- [ ] **P3.5** `--metrics` + load-time/peak-GTT logging; surface "loading, est. N s" to the UI.

---

## 5. Sequencing

```
P0 ──────────► P1 ──────────► P2 ──────────► P3
(no impact)   (schema+routing) (persistence)  (window, tuning)
      \______________________/
        can all be built and unit-tested before any restart
```

* P0 and P1 are pure gateway work: buildable, unit-testable, reviewable without touching the
  service. The integration test stubs `start_llamacpp_process` and never binds 11440/11441.
* P2 needs a live process only for the end-to-end save/restore test → schedule with the window.
* P3 is the only part that *requires* the production model unloaded, and it is the lowest-value
  part (expected +0–30 % prefill, +0–15 % decode). Do it last, in one window.

---

## 6. Rollout

1. **One checkout at a time.** `gw-server/src/main.rs:271` bakes the config directory in at compile
   time (`env!("CARGO_MANIFEST_DIR")`), and production runs `/data0/dev/rust/mai-server/…`. A schema
   change must ship **binary + configs from the same tree**, or the gateway reads the wrong directory.
2. Ship P0 alone first (no schema change) → verify in a test instance on spare ports
   (`LLAMACPP_LLM_PORT=11450`, `--no-https`, `skip_default_embedding_startup`).
3. Then P1 with a dual-read loader (old + new JSON) so configs can be converted one agent at a time.
4. P2 behind `persistence.enabled = false` until the manifest tests pass.
5. Rollback = previous binary + previous config dir; no data migration, blobs are disposable.

---

## 7. Risk register

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | Silent KV corruption on restore (no upstream validation) | manifest, fail closed, `cache-format` bump on any param change |
| R2 | Save/kill race loses an agent's context | awaited save with timeout, then kill; crash = skip, never fatal |
| R3 | Group explosion (ctx treated as agent-level) → reload per agent switch | D2: `ctx-size` on the group only |
| R4 | Reload thrash between two big groups | keep one group per model; slots within the group |
| R5 | Blob growth on SWA models via checkpoints | measure in P3, then `--ctx-checkpoints 0` |
| R6 | Memory regression from S > 1 on the 90 GB class | memory guard (P0.6) refuses; `S = 1` there |
| R7 | Schema change ships without configs | rollout rule 1 |

---

## 8. Open questions (only measurement answers these)

1. Where does prefill time actually go? (`GGML_VK_PERF_LOGGER`)
2. Does `-b/-ub 512/128` beat `2048/512` on this box, contrary to the current assumption?
3. Is the 26.8 GiB pinned block exactly the `ple` table (→ `-ot 'ple.*=CPU'` reproducible)?
4. Does `ngram-simple` accept well on the real agentic prompt mix?
5. Real blob size per agent on `kolibri` (SWA + checkpoints)?
6. Which of the 27 model files are worth keeping at all? (3 in daily use)

---

## 9. Non-goals

More slots for concurrency · upstream router mode (`--models-dir`) · ROCm as default ·
`--cpu-moe` as a memory saver on UMA · `q8_0` KV as a memory strategy for hybrid models ·
`HSA_OVERRIDE_GFX_VERSION` as a fix · bigger `-b/-ub` assumed to be free.