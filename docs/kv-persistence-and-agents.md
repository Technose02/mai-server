# Per-agent KV isolation and persistence — design note

Companion to `docs/llamacpp-runtime-audit.md`. Question: three (or four) agents, each
with a fixed model configuration, each with its own persistent KV cache, plus a default
one for the chat — without them clobbering each other.

All llama.cpp details below were read from build b11829 of the installed tree.

---

## 1. Two different mechanisms, and they are not equivalent

| | (A) **slots** | (B) **saved slot files** |
| --- | --- | --- |
| upstream flag | `--parallel N` / `--kv-unified` | `--slot-save-path DIR` |
| selection per request | `"id_slot": N` in the request body | `POST /slots?id_slot=N&action=restore` body `{"filename":"…"}` |
| lifetime | process lifetime | survives restart **and** model switch |
| cost per switch | 0 (a different KV pool is used) | write+read 3–9 GiB |
| cost when idle | KV RAM for N slots | disk only |
| isolation | deterministic (slot pinned) | deterministic (file per agent) |
| needs new config | no | yes (+ compatibility manifest) |

`-np 1` today is correct for "one request at a time", but it also means **there is only one KV
container**, so agent B necessarily evicts agent A. Slots are the missing dimension.

---

## 2. Recommendation, by case

**Case 1 — all agents use the same model** (the likely one): use slots only.

```
-np 4 --parallel 4        # four KV containers
-c 262144                 # TOTAL pool -> 65536 per slot
--cache-ram 8192          # idle slots swapped through RAM (default --cache-idle-slots on)
```
Gateway injects `"id_slot": <agent-slot>` into the payload, exactly like `model` is injected
today. No disk, no new file format, no save/kill ordering, no manifest, instant switching.
Agent A's context can never be evicted by agent B, because they are different slots.

Memory is the only cost, and it is bounded per model:

| model | KV per 262144 tokens @ q8 (est. [I]) | 4 agents × 262144 |
| --- | --- | --- |
| `qwen3.8-flash-next` (12 full-attn layers) | ≈ 3.3 GiB | ≈ 13 GiB |
| `kolibri-1` (SWA 513, few global layers) | ≈ 3.2 GiB | ≈ 13 GiB |
| `qwen3.8-27b-swift15` (16 full-attn of 65) | ≈ 8.7 GiB | ≈ 35 GiB |

Today only 11.7 GiB are free, so 4 × 256 k does **not** fit yet — the `mlock` fix from the audit
(≈ +20 GiB) is what makes this vision affordable. Until then: fewer slots or a smaller
`-c` (e.g. `-np 4 -c 131072` = 32 k per agent).

**Case 2 — agents use different models**: the switch already costs a ~57 s reload, so the KV
must live on disk to survive it. That is exactly your 4-file idea, keyed by *(model, agent)*.

**Case 3 — both**: slots for in-process isolation, slot files for durability. Same code path;
persistence is just "add a durable tier below the RAM tier".

---

## 3. Making your URL idea concrete (and safe)

The URL should carry an **agent name**, never a filename. One resolution table in config:

```
POST /agent/{agent}/v1/chat/completions     ->  { model, id_slot, request-defaults }
POST /chat/v1/chat/completions              ->  the "default" agent (unchanged)
```

```jsonc
// host-policy.json
"slots": { "count": 4, "ctx-total": 262144, "serialize-requests": true },
"persistence": { "enabled": true, "min-tokens": 4096, "max-total-gib": 40, "evict": "lru" },
"agents": {
  "default":  { "slot": 0 },
  "coder":    { "slot": 1, "request-defaults": { "temperature": 0.3 } },
  "research": { "slot": 2 },
  "writer":   { "slot": 3, "model": "qwen3.8-27b-swift15" }
}
```

This also **replaces `/api/{n_parallel}/…`**, the existing path variable, which today is worse
than useless: changing it mutates `LlamaCppRunConfig.parallel`, which is part of the process
identity, so it *restarts the model*. A path variable that selects an agent and a slot is the
useful version of that idea.

Hard rule: the agent string is matched against a whitelist (`[a-z0-9_-]{1,32}`) and only ever
used as a *key*. The filename handed to llama.cpp is composed by the gateway. (`llama.cpp` does
call `fs_validate_filename()`, but that is defence in depth, not a licence to forward input.)

---

## 4. Verified API details (b11829)

* `--slot-save-path DIR` is mandatory; without it the endpoint answers `NOT_SUPPORTED`.
* `POST /slots?id_slot=N&action=save|restore|erase`, JSON body `{"filename":"…"}`.
* Filepath is built as `params.slot_save_path + filename` (plain concatenation — the config
  value must end with `/`).
* `fs_validate_filename()` rejects empty/over-long names and, by default, subdirectories.
  Therefore: **use one `--slot-save-path` per model** (`…/kv/<model-id>/`) and flat
  `<agent>.bin` names. Each model is its own process anyway, so this is free.
* A **busy slot is deferred, not rejected** — the save/restore request blocks until the slot
  goes idle. Any client call needs its own timeout.
* A save also writes **context checkpoints and the MTP draft state** (`save_slot_checkpoints`,
  `save_slot_draft`) — so `swift15` keeps its speculative state too.
* Restore only validates `magic` + `LLAMA_STATE_SEQ_VERSION`. **Model, quantization, `n_ctx`,
  KV types and RoPE are not validated**, and in a `Release` build `GGML_ASSERT` is compiled out,
  so a stale file can silently corrupt the KV state instead of failing. This is the single
  biggest risk in the whole feature.

---

## 5. What the gateway must add for the file variant

1. **A manifest beside every blob** (refuse restore on any mismatch):
   ```json
   { "cache-format": 1, "llama-build": "b11829-184f65360",
     "model": "<path>", "model-bytes": 93671559680, "model-mtime-ns": 0,
     "n-ctx-slot": 262144, "cache-type-k": "q8_0", "cache-type-v": "q8_0",
     "flash-attn": "on", "n-tokens": 11842, "created": "…" }
   ```
2. **Save before kill.** `managed-process` currently goes
   `cancel_sender → proc_handle.kill()`. It needs a `Saving → Stopping → Starting → Restoring`
   path: `save` (best effort, timeout) → kill → start → `restore` if the manifest matches.
   A crash skips the save; that must be a no-op, not an error path.
3. **Only persist what pays off**: skip when `n_tokens < min-tokens` (4 k ≈ 20 s of prefill);
   below that, re-prefill is cheaper than 3 GiB of I/O.
4. **Budget + GC**: `max-total-gib`, LRU by mtime, per-model directories, and a startup sweep
   that deletes incompatible manifests (after a llama.cpp rebuild *every* cache is invalid).
5. **Serialise requests** (single-user policy) so slots stay deterministic and the save can
   actually find an idle slot.

---

## 6. Honest verdict

* The isolation idea is right, and upstream already provides the mechanism; the cheapest
  version is `-np N` + `id_slot`, no files, no new config surface.
* The persistent-file version is worth it **only** for the case "same agent, later, after the
  model was unloaded" — it saves prefill, never model load.
* What it does **not** buy: faster model switching. A 93.7 GB model still takes ~57 s to load;
  the cache only shortens the first prompt afterwards.
* Ranking of effort → payoff: slots (small change, big UX) > agent routing (small) >
  persistence + manifest + save/kill ordering (medium, real risk) > per-agent tuning.