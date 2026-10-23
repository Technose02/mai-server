# PLAN — llama.cpp integration rework

Authoritative plan. Background: `docs/llamacpp-runtime-audit.md` (findings/measurements) ·
`docs/kv-persistence-and-agents.md` (agent/group/slot design) · `docs/preview-v2/` (target files).

Branch: `review/llamacpp-runtime-audit`. Status: planning complete, nothing implemented.

---

## 1. Points of interest (scope filter)

Only work that serves one of these four belongs in this plan:

| # | Goal | |
| --- | --- | --- |
| G1 | Agents with an arbitrary but **fixed** config (weights, ctx, sampling), each with its own KV context; N configurable (4 → 15+), never hard-coded | feature |
| G2 | Stop reloading the model for things that are per-request (thinking, sampling, ctx variant) | time |
| G3 | Make long-prompt work cheaper (12 k prefill ≈ 58 s today; 100 k ≈ 11–14 min) | speed |
| G4 | Remove the memory cliff (11.7 GiB available, 26.8 GiB pinned by `mlock`) | stability |

Everything else is out — see §9.

Constraints: single user, one request at a time, one resident model, single-operator machine
(started and read by the owner only). Production runs from a **different checkout**
(`/data0/dev/rust/mai-server`), so nothing is applied without an explicit restart.

Baseline, captured read-only from the live process:

```
PP 254 t/s @2k · 212 @6k · 209 @12k (≈157 t/s effective on a 17k prompt)
TG 20–22 t/s · load 57 s · n_slots 1 · n_ctx_slot 262144
MemAvailable 11.7 GiB · GTT 67.8/115 GiB · VmLck 26.8 GiB · swap 0
```

---

## 2. Decision log

| # | Decision | Why |
| --- | --- | --- |
| D1 | **Agent → Group → Slot**; groups *derived* by hashing identity+runtime | weights and `ctx-size` are construction-time → different ones cannot share a process |
| D2 | **`ctx-size` belongs to the group**, not the agent | a "32 k quick" + "256 k deep" agent on one model would otherwise be 2 groups = 57 s reload per alternation |
| D3 | Sampling/template params leave the process identity, become payload defaults | already per-request in the API and already forwarded verbatim |
| D4 | Slots are **RAM**, agents are **disk**; never size slots by agent count | 15 × 256 k would be ~50 GiB KV; `S = 1` for the 90 GB class, `S = 2` ≤ 60 GiB |
| D5 | Only one group resident → RAM = **max over groups** | makes 15+ agents affordable on 124.9 GiB |
| D6 | `--load-mode mlock` → `auto` (mmap) | 26.8 GiB anonymous pinned memory is unreclaimable; the same model on mmap leaves ~109 GiB available |
| D7 | `-ngl` stays explicit, `--fit off` written out | `--fit` aborts when `-ngl` is set, so it is dormant today; activating it could *reduce* offload |
| D8 | Keep **Vulkan**; ROCm is not a rescue | ROCm PP only 1.2–1.5× better, TG far worse → break-even at <3 % output/prompt |
| D9 | No extra slots / `--kv-unified` for *concurrency* | single-user requirement |
| D10 | KV persistence `min-tokens` = 2048 | blobs hold only used tokens: 2 k ≈ 26–66 MiB, already saves ~10 s |
| D11 | Gateway-side **manifest** per KV blob | restore validates only magic+version; `GGML_ASSERT` is compiled out in Release → silent corruption |
| D12 | Delete the `-cq8` alias family | a 93 GB reload to save 1.7 GiB of KV on hybrid models |
| D13 | **No credential/log hardening** | single-operator machine: the key in argv and in your own logs is accepted as-is |
| D14 | Scope filter (§1) governs; side findings stay in the audit doc, not in this plan | keeps the rework small and reviewable |

---

## 3. Target architecture (one paragraph)

An **agent** owns the whole fixed configuration. Agents whose `identity` (model path, mmproj,
draft) and `runtime` (ctx, KV types, ngl, spec, overrides, slots) hash identically form a
**group** = one `llama-server`. Inside a group each agent gets a **slot** (`--parallel S`,
`id_slot` injected per request). Only one group is live; switching groups saves dirty slots to
disk, kills, loads, and restores the target agent's KV. `/agent/{agent}/v1/chat/completions` is
the only routing key.

---

## 4. Phases

### P0 — runtime settings that matter now (G3 + G4, tiny, no schema change)

- [ ] **P0.1 — `--load-mode auto`** everywhere instead of `mlock` (mmap; model pages become
      reclaimable). *Accept:* `VmLck` ≈ 0 for the model, `MemAvailable` rises by ~20 GiB.
- [ ] **P0.2 — `--fit off` written explicitly** next to the existing `-ngl`. *Accept:* arg dump
      shows the intent; no behaviour change.
- [ ] **P0.3 — `--threads` / `--threads-batch` ≤ 16** (was 8 / 32) and `--cache-ram` set
      explicitly (default 8192 is a hidden 8 GiB). *Accept:* cmdline matches host policy.
- [ ] **P0.4 — delete the dead `GGML_VK_NODES_PER_SUBMIT`** while editing that exact function
      (it does not exist; the real knob is `GGML_VK_MAX_NODES_PER_SUBMIT`, default 100 — the
      attempted value `2` would have been 50× worse). *Accept:* arg/env dump free of dead names.

P0 requires one restart, at the operator's convenience. It is not a window: no measurement needed.

### P1 — agent/group/slot (G1 + G2, the structural change)

- [ ] **P1.1 — schema**: `agents/{agent}.json` + `host-policy.json`; config split into
      `identity` / `runtime` / `request-defaults` / `capabilities`. **No stored model metadata** —
      `n_params`/`size`/`n_embd`/`n_ctx_train` are derived from the GGUF header at load (this also
      retires the updater that stamped one model's numbers onto all configs).
- [ ] **P1.2 — group hash** (`hash(identity+runtime)`), computed at startup; one process per group.
      Agents that cannot start (missing model/mmproj) are rejected there with one log line — no
      advertising, no spawn loop.
- [ ] **P1.3 — agent routing**: `POST /agent/{agent}/v1/…` → inject `model`, `id_slot`,
      `request-defaults`; remove `/api/{n_parallel}/…` and the `-min/-tiny/…/-max` multiplication;
      `/v1/models` lists agents.
      *Accept:* thinking on↔off, sampling change and ctx-suffix change keep PID and KV.
- [ ] **P1.4 — sampling/template out of the process identity** (payload defaults only; client
      values still win).
- [ ] **P1.5 — delete dead knobs**: `jinja`, `no-context-shift`, `cache-reuse` (multimodal),
      `ContextSizeAwareAlias`.

No window needed: buildable and unit-testable behind a dual-read loader (old + new JSON).

### P2 — group switching with KV persistence (G1)

- [ ] **P2.1 — slot table + `activate(agent)`**: free slot → restore-if-blob; all busy → save LRU,
      restore target; pinned agents (`default`) are never victims.
- [ ] **P2.2 — `Saving → Stopping → Starting → Restoring`** in `managed-process` (today:
      `cancel_sender → kill()`). Crash skips the save — a no-op, never an error.
- [ ] **P2.3 — manifest** per blob (`llama-build`, model path+size+mtime, `n-ctx-slot`, kv types,
      flash-attn, `n-tokens`, agent) + refuse on mismatch + sweep on startup.
- [ ] **P2.4 — GC**: `max-total-gib`, LRU by mtime, `--slot-save-path …/kv/<group-id>/` with flat
      `<agent>.bin` (subdirs are rejected upstream).

### P3 — one measurement window (~1–2 h, exclusive GPU)

- [ ] **P3.1** `GGML_VK_PERF_LOGGER=1` on a 12 k prefill → where the time actually goes
      (`matmul_id_*_iq4_xs_*_cm1` exists; dense `matmul_iq4_xs_*` has no coopmat variant).
- [ ] **P3.2** batch/ubatch `2048/512` vs `1024/256` vs `512/128`; threads `8/8` vs `16/16`.
- [ ] **P3.3** `ngram-simple` for the MoE agents on a real agentic prompt set; keep `draft-mtp`
      for `swift15` only if it beats greedy.
- [ ] **P3.4** `--cache-ram` 8192 vs 4096/2048 and on/off `--no-cache-idle-slots`; A/B with and
      without `--mmproj` (mmproj silently disables `cache-reuse`).

---

## 5. Sequencing

```
P0 (restart) ──► P1 (build+test offline) ──► P2 (test in window) ──► P3 (window)
```

P0 is 4 small edits and buys the memory headroom everything else depends on. P1 is pure gateway
work (integration tests stub `start_llamacpp_process`, never bind 11440/11441). P2's end-to-end
save/restore test shares the window with P3.

---

## 6. Rollout

1. **One checkout at a time.** `gw-server/src/main.rs:271` bakes the config directory in at compile
   time (`env!("CARGO_MANIFEST_DIR")`), production runs `/data0/dev/rust/mai-server/…`. Schema
   changes ship **binary + configs from the same tree**.
2. P0 first (no schema change) → verify on spare ports (`LLAMACPP_LLM_PORT=11450`, `--no-https`,
   `skip_default_embedding_startup`).
3. P1 with dual-read loader so agents convert one at a time.
4. P2 behind `persistence.enabled = false` until the manifest tests pass.
5. Rollback = previous binary + previous config dir; blobs are disposable.

---

## 7. Risk register

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | Silent KV corruption on restore (no upstream validation) | manifest, fail closed, bump `cache-format` on any param change |
| R2 | Save/kill race loses an agent's context | awaited save with timeout; crash → skip |
| R3 | Group explosion (ctx treated as agent-level) → reload per switch | D2 |
| R4 | Reload thrash between two big groups | one group per model; slots within the group |
| R5 | Blob growth on SWA models via checkpoints | measure in P3.4, then `--ctx-checkpoints 0` |
| R6 | `S > 1` on the 90 GB class does not fit | `S = 1` there; sizing in the design doc |
| R7 | Schema ships without configs | rollout rule 1 |

---

## 8. Open questions (measurement only)

1. Where does prefill time go? (P3.1)
2. Does `512/128` beat `2048/512` on this box, contrary to the current assumption? (P3.2)
3. Is the 26.8 GiB pinned block exactly the `ple` table (→ `-ot 'ple.*=CPU'` reproducible)? (P3.1)
4. Does `ngram-simple` accept well on the real agentic prompt mix? (P3.3)
5. Real blob size per agent on `kolibri` (SWA + checkpoints)? (P3.4)
6. Which of the 27 model files are worth keeping? (3 in daily use)

---

## 9. Out of scope

**Dropped on purpose** (raised in the audit, deliberately not planned):

* API key / argv / log redaction — single-operator machine (D13)
* memory guard before spawn — the `mlock` fix addresses the real risk
* rewriting the metadata updater — superseded: P1.1 stores no metadata at all
* fail-fast + "don't advertise unloadable" as separate items — folded into P1.2
* `--metrics`, load-time dashboards — nice, not a point of interest
* retiring the ROCm branch, removing `HIP_LAUNCH_BLOCKING` / `GGML_HIP_ENABLE_UNIFIED_MEMORY` —
  only if that code is touched anyway; we run Vulkan

**Myths to avoid**: more slots for concurrency · `--models-dir` router mode · ROCm as default ·
`--cpu-moe` as a memory saver on UMA · `q8_0` KV as a memory strategy for hybrid models ·
`HSA_OVERRIDE_GFX_VERSION` as a fix · bigger `-b/-ub` assumed free.