# Final design: agents with fixed configurations (supersedes earlier notes)

Input (from the operator): every agent has an **arbitrary but fixed** model configuration —
weights, context window, and inference parameters (`top-k`, `top-p`, …). Agents are not
dynamic; their number is config, not code (start 4, grow to 10–15+). Disk is the operator's
responsibility.

Verified against llama.cpp build b11829 in `/data0/inference/llama.cpp`.

---

## 1. The decisive consequence

Weights and context window are **construction-time** parameters of `llama-server`. Therefore:

> Two agents that differ in weights — or only in `ctx-size`, `cache-type-k/v`, `-ngl` or
> `--spec-type` — **cannot share a process**, no matter how many slots it has.

Slots alone cannot implement this vision. What actually works is a two-level model:

```
Agent   (N, unbounded, fixed config, has its own saved KV)
  └── Group   (derived: identical identity + runtime  ==  one llama-server process)
        └── Slot   (S per group, the KV containers inside that process)
```

* **agent → agent, same group**: switch slot, no reload, no disk (if a slot is free).
* **agent → agent, different group**: save dirty slots → kill → load target group → restore
  the agent's KV. The reload is unavoidable; persistence saves the prefill.
* **group → nothing**: only one group is resident at a time, so RAM is bounded by the **largest
  group**, not by the sum of all groups. This is what makes 15+ agents affordable.

**Groups are not configured — they are computed.** At load time the gateway hashes the identity
fields (model path, `mmproj`, `model-draft`, `lora-path`) plus the runtime fields (`ctx-size`, KV types,
`n-gpu-layers`, `spec-*`, `tensor-overrides`, `slots`). Agents with the same hash share a
process automatically. No manual grouping, no drift.

---

## 2. The one design decision that removes most reloads

`ctx-size` is a process parameter, but *context usage* is per request. So do **not** give each
agent its own context window; give the **group** the largest window any of its agents needs, and
let each agent simply use less.

| | agent-level `ctx` | group-level `ctx` |
| --- | --- | --- |
| "quick 32 k" + "deep 256 k" agent on the same weights | 2 groups → 57 s reload on every alternation | 1 group → slot switch, 0 s |
| KV allocation | 0.4 + 3.3 GiB | 3.3 GiB (allocated once) |
| enforcement of the smaller window | none exists at request time anyway | n/a — the agent just doesn't fill it |

Recommendation: **`ctx-size` belongs to the group (i.e. to the model config), not to the agent.**
An agent's "context window" is then a documented convention, not a process parameter. This is the
single highest-leverage rule in the whole design: it collapses the group count to the number of
distinct *(weights, kv-type, spec)* combinations — in practice one per model file.

Same reasoning applies to `top-k`/`top-p`/`temperature`: they are already per-request fields in
the OpenAI payload, so they never need to be process parameters. Putting them into the process
identity (as `staticmodelconfig` does today) is what produced the 129-file, reload-per-toggle mess.

---

## 3. Final configuration shape

**Agents are additive.** The existing surface (`/chat/v1/…`, `/api/{n_parallel}/…`, `/model`,
`/stop`, the ctx-suffixed aliases, the `/v1/models` payload) keeps working untouched; agent
routes are new. Both surfaces go through the *same* LLM controller, so the invariant
"at most one language-model process" holds — asking for an agent stops whatever LLM is running,
just like a model switch does today.

One file per agent, one file for the host. Only the agents the operator defines become agent
files; the legacy `static_config_files/` stay as they are until their aliases are no longer used.

```jsonc
// host-policy.json  (per machine, not per agent)
{
  "backend": "vulkan",
  "process": { "threads": 16, "threads-batch": 16, "timeout-seconds": 14400, "metrics": true },
  // P0/D55 (2026-11-13): NOT "auto" and NOT "mmap". `auto` resolves to "read into buffers" on
  // this iGPU; `mmap` makes the weights CPU_Mapped userptr pages the driver cannot keep validated
  // under desktop pressure (two freezes, KB §7.10/§20). `mlock` = a Vulkan0 device buffer, same
  // speed (16.64 vs 16.05 t/s). `mmap` only above ~60 GiB, where pinning is impossible, and for
  // cpu-moe agents (the CPU reads the file anyway).
  "load":    { "load-mode": "mlock", "fit": "off", "batch-size": 2048, "ubatch-size": 512 },
  // 2048/512 is the measured choice: prefill 309 / 247 / 181 t/s for 2048-512 / 1024-256 / 512-128,
  // decode unchanged (P3.2). "catch-ram" 4096 is the machine default the code emits; an agent may
  // lower it (the 104 GiB MoE sets 2048 — it competes with the device allocation, KB §19.7-1).
  "groups":  { "slots-default": 1, "cache-ram-mib": 4096, "cache-idle-slots": true,
               "serialize-requests": true },
  "persistence": { "enabled": true, "dir": "/var/lib/mai-server/kv",
                   "min-tokens": 2048, "max-total-gib": 40, "evict": "lru" },
  // 24, not 8: measured too small (2026-11-13 incident #2 — 8 GiB let an 82 GiB device
  // allocation start next to the desktop and the embeddings backend). The reserve must cover the
  // desktop AND any other backend, KB §2.4 / §19.7-3.
  "memory-guard": { "reserve-gib": 24, "fail-closed": true }
}
```

```jsonc
// agents/coder.json   — arbitrary but fixed, exactly as the operator wants
{
  "agent": "coder",
  "model": {
    "path":   "/model_data/huggingface/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
    "mmproj": "/model_data/huggingface/unsloth/Qwen3.8-Flash-Next-GGUF/mmproj-BF16.gguf"
  },
  "runtime": {
    "ctx-size": 262144,
    "cache-type-k": "q8_0", "cache-type-v": "q8_0",
    // one string, not a list: `spec-type` is a single llama.cpp flag value (`--spec-type`); several
    // types are comma-joined at the CLI, not by this field (P3.3: ngram-simple for repetitive text,
    // draft-mtp where a draft head exists).
    "spec-type": "ngram-simple",
    "tensor-overrides": ["per_layer_token_embd=CPU"]
  },
  "request-defaults": { "temperature": 0.3, "top_k": 20, "top_p": 0.95 },
  "kv": { "persist": true, "slots": 1 }   // NOT in the schema yet — see the note below
}
```

* **`kv`** is a *proposal*, not a field: the shipped `AgentConfiguration` has no `kv` block, so a
  file carrying one loads with the block silently ignored (unknown fields are not rejected).
  Today's real knobs are host-level: `--kv-cache-persistence-location`, `--kv-cache-max-gb`,
  `--kv-cache-min-tokens`, `--kv-cache-slots`; `slots` would be `--parallel` and is not
  implemented (`agentic-state/SLOTS_VS_PROFILES.md`). Same for `spec-type`: a list is not
  deserialisable into `Option<String>`, which is why the examples below must be strings.

* `runtime` → group hash (construction-time). `request-defaults` → injected into the payload,
  never part of the identity.
* `kv.slots` is per group (it is a `--parallel` value). If two agents in the same group disagree,
  the hash simply separates them — the model stays consistent without special cases.
* The last two files differ only in `request-defaults` or `runtime.spec-type`? Then they are
  one group and switching is free. Differ in weights? Two groups, one reload.
* `agent` is the routing key: `POST /agent/{agent}/v1/chat/completions`. The generic chat UI keeps
  using a designated default agent. Clients never name a model or a `-max` suffix again.
* `agent` is validated against `[a-z0-9_-]{1,32}` and used only as a **key**; filenames are
  composed by the gateway (`<group-id>/<agent>.bin`). Never forward input into a path.

---

## 4. Memory and disk

Only one group is resident, so RAM = `max over groups` — not the sum:

| group (agent's model) | weights | host-side | KV @ 256 k, q8 | S=1 total |
| --- | --- | --- | --- | --- |
| `Qwen3.8-Flash-Next` IQ4_XS | 87.2 GiB GTT | ≈ 26.8 GiB (`ple`) | ≈ 3.3 GiB | **≈ 117 GiB** |
| `Kolibri-1` Q8_0 | 77.4 GiB GTT | — | ≈ 3.2 GiB | **≈ 81 GiB** |
| `Swift-1.5-Qwen3.8-27B` IQ3_S | 11.3 GiB GTT | — | ≈ 8.7 GiB | **≈ 20 GiB** |

On a 124.9 GiB box that means: **`S = 1` for the 90 GB class, `S = 2` is fine for everything
≤ 60 GiB.** A second slot for flash-next (120 GiB) does not fit — which is exactly the case the
per-group `slots` field exists for.

Disk is far cheaper than expected, because a saved slot contains **only the used tokens**:

| agent context | flash-next | swift15 | kolibri |
| --- | --- | --- | --- |
| 2 k tokens | 26 MiB | 66 MiB | 24 MiB |
| 12 k | 160 MiB | 400 MiB | 150 MiB |
| 64 k | 850 MiB | 2.2 GiB | 800 MiB |
| 256 k | 3.3 GiB | 8.7 GiB | 3.2 GiB |

15 agents × 12 k ≈ 2–6 GiB. Even 15 agents at full 256 k ≈ 50–130 GiB, which is a disk-budget
question, not an architecture question — as the operator intended.
(Caveat: a save also writes context checkpoints and the MTP draft state; `--ctx-checkpoints`
defaults to 32 and can inflate SWA models like `kolibri`. Measure before trusting the table.)

---

## 5. What persistence actually buys (and what it cannot)

For a cross-group switch, total wall time is:

```
reload + save_old + restore_new          vs          reload + prefill_old_context
```

| agent context | reload (Vulkan) | restore | prefill instead | persistence saves |
| --- | --- | --- | --- | --- |
| 2 k | 57 s (flash-next) | ~0.01 s | ~10 s | ~10 s |
| 12 k | 57 s | 0.05 s | ~58 s | **~58 s** |
| 64 k | 57 s | 0.3 s | ~5 min | **~5 min** |
| 256 k | 57 s | 1–3 s | 20 min+ | **~20 min** |

Two honest conclusions:

1. **Persistence never makes a model switch cheap** — the 57 s (or ~30 s with `mmap`) reload is
   fixed. It shortens the first prompt afterwards, proportionally to the agent's context length.
2. For these hybrid models the blob is so small that saving is nearly free — so `min-tokens: 2048`
   is a safe, aggressive default (earlier I suggested 4096; 2 k already pays for itself).

The real time win for a 15-agent setup comes from **reducing the number of groups**, not from
persistence. One group per model file (typically 3 live, not 27) plus group-level `ctx` means most
agent switches are free slot switches.

---

## 6. Verified llama.cpp mechanics (b11829)

* `--parallel N` up to `LLAMA_MAX_SEQ = 256`; `n_ctx_seq = n_ctx / n_seq_max`, `n_ctx` rounded
  down. `-c` is the **total** pool.
* `--kv-unified` accepts up to 256 sequences in one pool; `--cache-idle-slots` (default on,
  requires `--cache-ram`) clears idle slots into the RAM prompt cache (`try_clear_idle_slots()`).
* `--slot-save-path DIR` is mandatory for slot actions; `POST /slots?id_slot=N&action=save|restore|erase`
  with body `{"filename":"…"}`. Filepath is `slot_save_path + filename` (plain concat → trailing `/`).
* `fs_validate_filename()` rejects subdirectories → **one `--slot-save-path` per group**
  (`…/kv/<group-id>/`), flat `<agent>.bin`.
* A busy slot is **deferred, not rejected** — the HTTP call blocks until idle; use a timeout.
* A save also writes context checkpoints and the MTP draft state — `swift15` keeps its speculation.
* Restore validates only `magic` + `LLAMA_STATE_SEQ_VERSION`. Model, quant, `n_ctx`, KV types and
  RoPE are **not** validated, and `GGML_ASSERT` is compiled out in `Release` — a stale blob can
  silently corrupt KV. **A gateway-side manifest is mandatory.**

---

## 7. Implementation plan

**P0 — correctness (no server impact, can start now)**
1. Replace the metadata updater: read GGUF headers directly (no `localhost:11440`, no `remove(0)`).
2. Filter agents whose files are missing at load time; advertise only loadable ones.
3. Fail fast (503 + reason) instead of ~360 spawn attempts over 3 minutes.
4. API key via `LLAMA_API_KEY` env instead of argv.
5. Fix the env map: drop `GGML_HIP_ENABLE_UNIFIED_MEMORY`, `GGML_VK_NODES_PER_SUBMIT`,
   `HIP_LAUNCH_BLOCKING`; keep `GGML_VK_VISIBLE_DEVICES`.
6. Memory guard before spawn (weights + `slots`×KV + `cache-ram` + reserve vs `MemAvailable`).

**P1 — agent routing and groups (the structural change)**
7. `agents/*.json` schema; compute `GroupKey` from identity + runtime; group agents.
8. `/agent/{agent}/v1/chat/completions` as an **additive** route (plus `GET /agents`);
   inject `id_slot`, `request-defaults`; keep the `-min/-tiny/…/-max` aliases and
   `/api/{n_parallel}/…` exactly as they are (the chat UI depends on them).
9. Move sampling/template fields out of the process identity into payload defaults.
10. `ModelConfiguration` split: identity / runtime / request-defaults / capabilities (derived).

**P2 — group switching with persistence**
11. Slot table + `activate(agent)`: free slot → restore if a blob exists; busy → save LRU, restore.
12. `Saving → Stopping → Starting → Restoring` in `managed-process` (today: `cancel → kill`).
13. Manifest beside every blob (build, model path+size+mtime, `n-ctx-slot`, kv types, `n-tokens`);
    refuse mismatches; startup sweep after a llama.cpp rebuild.
14. `max-total-gib` + LRU mtime GC.

**P3 — tuning and observability** (after one measurement window)
15. `--metrics`, load-time and peak-GTT logging, `GGML_VK_PERF_LOGGER` diagnosis of prefill.
16. `ngram-simple` for the MoE agents, `draft-mtp` for `swift15`; batch/ubatch matrix.

---

## 8. Risks, in order

1. **Silent KV corruption on restore** (no model/ctx validation upstream) → manifest, fail closed.
2. **Save/kill race** → graceful save with timeout, then kill; crash = skip save, never an error.
3. **Group explosion**: if `ctx-size` is treated as agent-level, a 15-agent setup can degrade into
   15 groups and 15 reloads. Enforce group-level `ctx`.
4. **Reload thrash**: alternating between two large groups pays 57 s each time. The mitigation is
   policy (one group per model, slots within it), not code.
5. **Disk growth** on SWA models via checkpoints → measure, then `--ctx-checkpoints 0` if needed.

---

## 9. Verdict

The vision is implementable without patching llama.cpp, and it is compatible with the
single-user/single-resident-model reality — *because* only one group is live at a time.

The design in one sentence: **agents carry the fixed configuration; groups are derived from it;
slots serve the agents of the live group; the disk carries every agent's KV across group
switches.** Keep `ctx-size` on the group, keep sampling params out of the process, and the
number of reloads collapses to the number of distinct models per session instead of one per
UI toggle. Persistence then covers exactly the case that remains: coming back to a long agent
context after its model was unloaded.

Two invariants constrain all of it: the existing HTTP API is never changed (agents are added
beside it), and there is never more than one language-model process — the agent route and the
legacy route share the one controller that owns that process.