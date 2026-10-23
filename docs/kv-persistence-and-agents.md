# Per-agent KV isolation and persistence — design note

Companion to `docs/llamacpp-runtime-audit.md`. Question: N named agents (start with 4, grow to
10–15+), each with a fixed model configuration and its own KV context, plus a default one for the
chat — no agent evicting another, and nothing hard-coded to a particular N.

All llama.cpp details below were read from build b11829 of the installed tree.

---

## 1. Three numbers, not one

Conflating these is what makes the problem look like it needs 15 live slots:

| knob | meaning | bounded by | start | later |
| --- | --- | --- | --- | --- |
| **N** — `agents` | named contexts, each with its own saved state | disk (user-managed) | 4 | 15+ |
| **S** — `slots` (`--parallel`) | KV containers *live in the process* | RAM | 1–2 | 2–4 |
| **R** — `cache-ram-mib` | recently evicted slot states held in host RAM | RAM | 8192 | 8192–16384 |

* `S ≥ N` → never any I/O, perfect isolation, memory = N × per-slot KV. Only viable for small N
  and small `ctx-per-slot`.
* `S < N` → the gateway becomes a **swap manager**: on activate, if the agent owns a live slot,
  run; otherwise evict the LRU slot to disk (`save`) and `restore` the target. Memory = S ×
  per-slot KV, disk = sum of saved states. This is what scales to 15+.
* **`S = 1` is literally your original idea** ("persistence for the single slot the instance runs
  in"): one slot, save on agent switch, restore on switch back. It is also the simplest correct
  implementation — the only gateway state is "who owns the slot right now".

Recommended default: **`S = 2`, `N` unbounded**. Two slots means the two most recent agents
ping-pong without touching disk, everything else swaps through files. Raise `S` only if switching
hurts.

---

## 2. Hard limits and arithmetic (verified in b11829)

* `LLAMA_MAX_SEQ = 256`; `n_seq_max` (i.e. `--parallel`) is rejected above that. 15 or 30 is fine.
* `n_ctx_seq = n_ctx / n_seq_max`, and `n_ctx` is **rounded down** to a multiple of `n_seq_max`
  (`src/llama-context.cpp:192-401`). Log line: `initializing, n_slots = S, n_ctx_slot = …, kv_unified = …`.
* Therefore **`-c` is the total pool**. More live slots = shallower per-agent context for the same
  RAM. That is the sizing triangle: `agents × ctx-per-agent × live-slots` is what you cannot have.
* With `--kv-unified`, the scheduler accepts up to 256 sequences sharing one pool
  (`llama-context.cpp:1865`), and `--cache-idle-slots` (default on, requires `--cache-ram`) clears
  idle slots into the RAM prompt cache when a new task needs room (`try_clear_idle_slots()`).
  That is a free swap tier between "live" and "RAM-cached".
* Saved slot files contain **only the used tokens**, not the allocated context. At ~13 KiB/token
  for `flash-next`:

| agent context | `flash-next` cache | `swift15` cache | `kolibri` cache |
| --- | --- | --- | --- |
| 12 k tokens | ≈ 160 MiB | ≈ 400 MiB | ≈ 150 MiB |
| 64 k tokens | ≈ 850 MiB | ≈ 2.2 GiB | ≈ 800 MiB |
| 256 k tokens | ≈ 3.3 GiB | ≈ 8.7 GiB | ≈ 3.2 GiB |

So 15 agents at 12 k tokens cost ~2–6 GiB of disk, not 50 GiB — storage grows with *used*
context. (Est. [I]; the save also writes context checkpoints and the MTP draft state, and
`--ctx-checkpoints` defaults to 32 — measure the real size on an SWA model like `kolibri` before
trusting these numbers, and consider `--ctx-checkpoints 0` when persisting.)

---

## 3. Making the URL idea concrete (and safe)

The URL carries an **agent name**, never a filename:

```
POST /agent/{agent}/v1/chat/completions   ->  { model, id_slot?, request-defaults }
POST /chat/v1/chat/completions            ->  the "default" agent (unchanged)
```

```jsonc
// host-policy.json — no count is derived from the agents table
"slots": { "count": 2, "ctx-total": 262144, "kv-unified": false,
           "serialize-requests": true, "cache-idle-slots": true },

"persistence": { "enabled": true, "dir": "/var/lib/mai-server/kv",
                 "min-tokens": 4096, "max-total-gib": 40, "evict": "lru" },

"agents": {
  "default":  { "pin-slot": 0 },                 // always live, never evicted
  "coder":    { "request-defaults": { "temperature": 0.3 } },
  "research": {},
  "writer":   { "model": "qwen3.8-27b-swift15" }
  // … 15 or 30 more entries, same shape; only the user adds storage
}
```

* `pin-slot` is optional. Pinned agents need `count > max(pin)+1`; everything else is assigned at
  activation and saved on eviction. With `S = 1` only `pin-slot: 0` makes sense.
* The agent string is matched against `[a-z0-9_-]{1,32}` and used only as a **key**. The filename
  is composed by the gateway (`<agent>.bin` under a per-model directory), never from input.
* This also **replaces `/api/{n_parallel}/…`**, the existing path variable, which today is worse
  than useless: it mutates `LlamaCppConfigArgs.parallel`, which is part of the process identity,
  so it restarts the model.

---

## 4. Verified API details (b11829)

* `--slot-save-path DIR` is mandatory; without it the endpoint answers `NOT_SUPPORTED`.
* `POST /slots?id_slot=N&action=save|restore|erase`, JSON body `{"filename":"…"}`.
* Filepath = `params.slot_save_path + filename` (plain concatenation — the value must end with `/`).
* `fs_validate_filename()` rejects empty/over-long names and, by default, subdirectories →
  **one `--slot-save-path` per model** (`…/kv/<model-id>/`) with flat `<agent>.bin`. Each model is
  its own process, so this costs nothing and keeps N free of path-syntax constraints.
* A **busy slot is deferred, not rejected** — the HTTP call blocks until idle. Client needs a timeout.
* A save also writes **context checkpoints and the MTP draft state** (`save_slot_checkpoints`,
  `save_slot_draft`) — so `swift15` keeps its speculative state across an agent switch.
* Restore validates only `magic` + `LLAMA_STATE_SEQ_VERSION`. Model, quantization, `n_ctx`, KV
  types and RoPE are **not** validated, and in a `Release` build `GGML_ASSERT` is compiled out —
  a stale file can silently corrupt the KV state instead of failing. Biggest risk in the feature.

---

## 5. What the gateway must add

1. **A compatibility manifest beside every blob** (refuse restore on any mismatch):
   ```json
   { "cache-format": 1, "llama-build": "b11829-184f65360",
     "model": "<path>", "model-bytes": 93671559680, "model-mtime-ns": 0,
     "n-ctx-slot": 131072, "cache-type-k": "q8_0", "cache-type-v": "q8_0",
     "flash-attn": "on", "n-tokens": 11842, "slot-owner": "coder", "saved": "…" }
   ```
   `n-ctx-slot` is in it on purpose: it changes when `S` or `ctx-total` changes, and that
   invalidates every cache.
2. **A slot table** `slots: Vec<Option<AgentId>>` + `activate(agent)`:
   `owner==agent` → run; `free slot` → `restore(agent)` if a blob exists; `all busy` → `save(LRU)`,
   `restore(target)`. Pinned agents are never chosen as eviction victims.
3. **Save before kill.** `managed-process` today goes `cancel_sender → kill()`; it needs
   `Saving → Stopping → Starting → Restoring`. A crash skips the save — that must be a no-op.
4. **Only persist what pays off**: skip when `n_tokens < min-tokens` (4 k ≈ 20 s of prefill);
   below that, re-prefill is cheaper than the I/O.
5. **Budget + GC**: `max-total-gib`, LRU by mtime, per-model dirs, and a startup sweep that drops
   blobs whose build/model/ctx no longer matches (after a llama.cpp rebuild: all of them).
6. **Serialise requests** (single-user policy) so `S` slots stay deterministic and a save can find
   an idle one.

---

## 6. Verdict

* The isolation idea is right, and upstream already provides both tiers (idle-slot RAM cache,
  slot files). Neither needs a new binary or a patch.
* **Do not size slots by agent count.** Slots are RAM; agents are disk. Start `S=1` (your original
  formulation), allow `S` to grow to 2–4, let `N` grow without limit.
* What it never buys: faster *model* switching — a 93.7 GB model still takes ~57 s to load. It buys
  the prefill after the load, and it buys agent contexts that survive each other.
* Effort vs payoff: agent routing + `id_slot` + swap table (medium) > persistence with manifest and
  save/kill ordering (medium, real risk) > raising `S` (trivial config change).