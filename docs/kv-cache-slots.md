# KV-cache slots — complete design and implementation plan

Status: **agreed with the operator; implemented** — phases 1-3 are live and live-verified,
phase 4 is closed (2026-11-05). A deep review of the 3.6 fix is planned (the operator's
call; `agentic-state/PROGRESS.md`).
This document is written to be sufficient on its own: a fresh session must be able to
implement it without re-deriving any decision.

Supersedes: the agent/group/slot design (`docs/kv-persistence-and-agents.md`) and the
"frozen API" decision D17 in `docs/PLAN.md` — the operator explicitly accepted the URL change
described here.

---

## 1. Goal

Today exactly one `llama-server` runs (or none). A request names a model alias, the gateway
resolves it to a configuration, forwards if that configuration is running, otherwise stops the
process and starts the requested one. **The conversation context is lost on every switch.**

Add one piece of information — a **slot** — carried in the URL path, which selects a
**persisted KV cache** on disk:

* switching away from a configuration saves that slot's context;
* starting a configuration restores the context of the requesting slot;
* slots are per *(slot, configuration)*, so returning to an earlier model brings its
  context back instead of starting blank.

Nothing else about model handling changes: the model still comes from the alias, still one
process at a time, no slots, no concurrency.

## 2. Vocabulary

| term | meaning |
| --- | --- |
| **slot** | a named KV-cache identity, taken from the URL: `default`, `slot-1`, `slot-2`, … It is *not* a model, *not* a llama.cpp slot, and never influences which process is started |
| **config key** | stable hash identifying the *shape* of a running configuration (model + ctx + KV types + flash-attn). One slot has one file per config key |
| **manifest** | JSON sidecar describing the blob: build, model path/size/mtime, ctx, KV types, flash-attn, `n_tokens`, `last_used_at`, slot name (advisory) |
| **blob** | the slot file llama.cpp writes (`llama_state_seq_save_file`) |
| **dirty** | the running slot received at least one request since its last save |

## 3. Invariants

1. **At most one `llama-server`.** Unchanged. `--parallel 1`, `id_slot = 0` always.
2. **A slot never changes which model is served.** Model selection stays alias-driven.
3. **No URL-derived string ever reaches a filesystem path.** URL name → const variant → const
   file stem. Filenames are code-generated.
4. **KV handling never fails a request.** Every KV step is best-effort and logged; a request fails
   only if the model cannot be served.
5. **No wall-clock timeouts** on model load, save or restore (project rule from PLAN D20).
6. **Deleted surface:** `/agent/{agent}/…` and `/api/{n_parallel}/…` (never used).

## 4. Routing

> **Superseded in part by §21 (amendment A1, decided 2026-11-09).** The **routing half landed
> 2026-11-12 (P5.1b)**: `default` is not a URL segment, `/{slot}/chat…` is deleted, and a wrong API
> version 404s by absence. The **model half is pending** (P5.2): the bare host is the *chat* route and
> carries a tracked chat model. The `/{P}/api/v1/…` half of this section stands unchanged.

Per enabled slot `P` — **one route**, since P5.1b:

```
/{P}/api/v1/{*path}      → the existing OpenAI router, with slot = P
/{P}/chat/{*path}        → REMOVED (D43): one UI document, on the chat route
```

Unchanged and still working (mapped to `Slot::Default`):

```
/chat, /chat/{*path}                 (the proxied llama.cpp UI)
/v1/models, /health, /v1/health, /build.json, /_app/version.json, /sw.js
/api/v1/chat/completions, /api/v1/embeddings, /api/v1/{*path}
/models, /models/{*path}, /tools, /cors-proxy, /props
```

Implementation: build the existing routers once per slot and `nest` them:

```rust
for slot in slots.enabled() {
    router = router.nest(&format!("/{slot}"), profile_router(slot, ctx.clone()));
}
router = router.merge(profile_router(Slot::Default, ctx));   // stateless legacy paths
```

*As implemented (P1.4 step 1.4)*, one wildcard-free `{slot}` segment with dispatchers instead of
nested routers, which is the smaller diff: `/{slot}/chat`, `/{slot}/chat/`,
`/{slot}/chat/{*path}`, `/{slot}/api/v1/{*path}`. `/{slot}/chat` redirected to
`/{slot}/chat/` for the same document-relative reason as `/chat`.

*As of P5.1b (2026-11-12)* the first three of those are **deleted** — `profile_chat_redirect`,
`profile_chat_document` and `profile_chat_dispatch` are gone and `/{slot}/api/v1/{*path}` is the only
slot route. Routing is now `Slot::has_url_segment()` (`index > 0`): entry 0 is the chat slot, which
has no URL, so `from_url_segment_enabled` never returns it and `/default/…` is a `404` like an unknown
name — while `from_url_segment("default")` and `default_profile()` still resolve it, because it is still
the KV identity `p0` that the bare host persists to. `slots` are fixed at ten and all route; a `--kv-cache-profiles N` used to enable the **first N
table entries** (so `3` → `default`, `slot-1`, `slot-2`, routing two); counting routable segments would
silently make `slot-3` routable at today's default. The three 404 classes — no route claims the path, a
slot name that does not route, an unexpected path under a live `v1` root — each get their own `warn`
line and the same bare `404` to the client (D46). The stream-registry key (§4
last bullet) is still open — see `docs/unreviewed-areas.md` §16. The unmatched-root `warn` shipped in
step 1.5: a path no route claims is answered `404` *and* logged at `warn`.

* States are a fixed list → no wildcard segment, no shadowing of `/admin`, `/v1`, `/api`, `/chat`.
* Unknown first segment falls through to the existing routes → today's 404.
* The UI is document-relative (verified: every UI call in the log is under `/chat/…`, and the
  gateway never rewrites HTML), so `/{P}/chat/` works without any UI change. Residual risk: a
  root-absolute UI call would land on the stateless routes = `Default`. Log unmatched root paths
  at `warn` for the first session to detect it.
* **Resumable streams** (`X-Conversation-Id`): the stream registry key becomes
  `(slot, conversation_id)` so two slots cannot collide.
  *Not implemented, and the premise was wrong (verified against llama.cpp `184f65360`):* the key
  space is llama.cpp's replay buffer, there is no gateway-side registry. The identity is built
  client-side (`conv::model`, `stream-identity.ts`) and travels in three shapes — the header, the
  `conv_id` query on `GET/DELETE /v1/stream`, and the `conversation_ids` body of
  `POST /v1/streams/lookup`. And the ui's replay offset (`localStorage['…streamResume.<convId>']`)
  is origin-scoped, i.e. shared across slot prefixes anyway. See
  `docs/unreviewed-areas.md` §16b; revisit in phase 4.

## 5. Profiles (the closed set)

```rust
// gw-server/src/domain/slot.rs
pub struct ProfileDef {
    pub url_name: &'static str,   // what the URL carries
    pub file_stem: &'static str,  // what the filesystem sees — constant, never user input
    pub index: u8,                // ordering / reporting
}

pub const PROFILES: &[ProfileDef] = &[
    ProfileDef { url_name: "default", file_stem: "p0", index: 0 },
    ProfileDef { url_name: "slot-1",  file_stem: "p1", index: 1 },
    ProfileDef { url_name: "slot-2",  file_stem: "p2", index: 2 },
    ProfileDef { url_name: "slot-3",  file_stem: "p3", index: 3 }, // enabled later, no other code change
];
```

* `Slot::from_url_segment(&str) -> Option<Slot>`: exact match against `url_name` only.
  Unknown → `None` → `404` (no echo of the input into a path or a message that could be parsed).
* ~~How many are *enabled* is a CLI/env setting~~ — **removed 2026-11-19**: the table is fixed at ten and
  every slot routes (operator decision; there is nothing to count).
* Adding a slot = one line in the table; enabling it = the flag.

## 6. Config key

```
key = fnv1a64(
    canonical(model_path) \0 ctx_size \0 cache_type_k \0 cache_type_v \0 flash_attn
    [\0 lora_path]
).to_hex()            // 16 lowercase hex chars
```

`lora_path` (with a `\0scale=N` suffix when `lora-scale` differs from 1.0) is appended only when a LoRA adapter is applied (`lora-path` in the profile): a LoRA
changes the weights the KV belongs to, so the base model and its uncensored-LoRA variant must never
share a blob. With no LoRA the key is byte-identical to the pre-LoRA formula, so existing caches
stay valid.

* Deliberately **excluded**: llama.cpp build, model file size/mtime, mmproj, sampling, threads; the
manifest also records `lora_path` and `lora_scale` (empty/absent when none/default) for the same reason it checks the model path.
  Those belong to the manifest: if they differ, the file is stale *for the same key* and is
  deleted, instead of breeding one file per build.
* Use `fnv` (already in the dependency graph) — **not** `DefaultHasher` (unstable across Rust
  versions; a toolchain update must not orphan every cache).
* `ctx_size` = the effective value the process is started with (`LoadedAgent::ctx_for`), so a
  `-min`/`-max` alias yields its own cache. That is intended: a 32 k context and a 262 k context
  are different KV shapes.
* which string `canonical(model_path)` means is **open — decide in 3.3**. The loader hands on the
  configured path verbatim, nothing canonicalizes it, and `config_key_of` (3.1) hashes that. Either
  the configured string is defined to *be* the gateway's canonical form (a wording change here and
  in §8, no code), or the path is canonicalized once per agent at load time. What is not optional:
  the file name of a blob (§7) and its manifest's `config_key` (§8) must be derived from the *same*
  string, because the sweep deletes a blob whose two keys disagree — a split would destroy every
  cache at the first restart. `docs/unreviewed-areas.md` §20f.

## 7. Files on disk

```
<kv-cache-persistence-location>/          # default since A3: <cache root>/llama-cpp/
  .lock                                   # flock: one persistence owner per directory
  p0__3f9a1c77bd2e4a01.slot               # blob, slot default, config 3f9a…
  p0__3f9a1c77bd2e4a01.manifest.json      # sidecar
  p1__3f9a1c77bd2e4a01.slot               # same config, other slot
  p2__b71c0d55aa19e342.slot               # other config (e.g. other ctx or KV type)
```

* The *cache root* above it is `${XDG_CACHE_HOME:-$HOME/.cache}/mai-server` on Linux,
  `~/Library/Caches/mai-server` on macOS, `%LOCALAPPDATA%\mai-server\cache` on Windows (§10).
  The per-slot/per-alias layout (`<root>/llama-cpp/<slot>/<alias>.slot`) arrives with B1.

* Name = `<file_stem>__<key>.slot` / `.manifest.json`; length well under 255; satisfies
  `fs_validate_filename` (no separators, no `..`, no trailing dot).
* `--slot-save-path` is passed to the child as the **absolute** directory (llama.cpp rejects a
  non-existent one and appends the separator itself).
* The gateway never passes a filename derived from the URL; only `format!("{}__{}.slot", stem, key)`.

## 8. Manifest

```jsonc
{
  "format": 1,
  "llama_build": "b11829-184f65360",
  "config_key": "3f9a1c77bd2e4a01",
  "slot": "default",            // advisory only
  "model_path": "…/UD-IQ4_XS-00001-of-00003.gguf",
  "model_bytes": 93682584224,
  "model_mtime_ns": 1756425600000000000,
  "ctx_size": 262144,
  "cache_type_k": "q8_0",
  "cache_type_v": "q8_0",
  "flash_attn": "on",
  "n_tokens": 11842,
  "n_blob_bytes": 5123480576,          // the blob's byte length (optional: absent = written before 3.6)
  "saved_at": "2026-10-23T05:12:00Z",
  "last_used_at": "2026-10-24T09:31:11Z"
}
```

Restore is allowed only if `format`, `llama_build`, `config_key`, `model_path`, `model_bytes`,
`model_mtime_ns`, `ctx_size`, `cache_type_k/v`, `flash_attn` **all** match the configuration
being started. Upstream validates only magic+version and `GGML_ASSERT` is compiled out in
Release, so this check is mandatory. *(Corrected 2026-11-04, unreviewed-areas §25c: the
`GGML_ASSERT`-is-compiled-out-in-Release half of this justification is wrong on the installed tree
— `GGML_ASSERT` aborts unconditionally — and a complete-but-wrong blob usually fails as a caught
`std::runtime_error`, i.e. an error rather than silent corruption. The identity half, which is the
reason the manifest exists, is confirmed: `state_write_data` still carries* `// TODO: add more
model-specific info which should prevent loading the session file if not identical`*.*

**Write protocol** (a crash must never leave a restorable-looking file):

1. delete `X.manifest.json` (so a half-written blob has no manifest);
2. `POST /slots?id_slot=0&action=save` with `{"filename":"X.slot"}` (awaited, no timeout; llama.cpp
   defers until the slot is idle);
3. stat the blob — its length must equal the save response's `n_bytes` —; write the manifest
   (with `n_blob_bytes`) to `X.manifest.json.tmp` then `rename` it into place;
4. clear the dirty flag; update in-memory accounting.

> **The step order is load-bearing, and 3.3a implemented it backwards** (unreviewed-areas §25a,
> found by the P3.3 deep review 2026-11-04, **implemented as numbered in step 3.6**). llama.cpp
> truncates and writes **the destination path** — `llama_context::state_seq_save_file` opens
> `llama_file file(filepath, "wb")` — and then appends two more passes (`save_slot_checkpoints`,
> `save_slot_draft`, both `std::ios::app`); there is nothing atomic about a save to spare.
> Deleting the sidecar *after* the save (what 3.3a did) left an interrupted save as a partial
> blob under the previous, still-valid-looking manifest, and neither §12 nor this section's
> restore check could see it: the manifest described the **configuration**, never the blob's
> bytes. As of 3.6: step 1 runs **before** the `POST` (a failed removal aborts the save), step 3
> stats the blob and requires its length to equal the response's `n_bytes` **before** the
> manifest is written, and the sweep and the restore check both compare `n_blob_bytes` against
> the blob's length (`None` = written before the check existed, skipped). An interrupted save
> now leaves either a manifest-less blob (rule 1) or a blob its sidecar misdescribes (rejected
> by both gates) — never a restorable-looking zombie.

## 9. Activation algorithm

Called from the request path, before forwarding (`ensure_requested_languagemodel_is_served`):

```
ensure_served(slot, model_alias):
    wanted = run_config(model_alias)                      // unchanged
    running = controller.state()

    case running is Running(cfg) and cfg == wanted:
        if current_profile == Some(slot): return Ok(())          # nothing to do
        save_kv(current_profile, cfg)                                # best effort
        restore_kv(slot, cfg)                                     # best effort
        current_profile = Some(slot)
        return Ok(())

    otherwise (no process / different config / starting / stopping):
        save_kv(current_profile, last_known_cfg)          # BEFORE stop, uses the running config
        wait_until_served(wanted)?                        # existing loop: stop→start→wait, no timeout
        restore_kv(slot, wanted)
        current_profile = Some(slot)
        return Ok(())
```

* `save_kv` is a no-op when persistence is disabled, when `current_profile` is `None`, when the
  slot is not dirty, or when `n_tokens < --kv-cache-min-tokens`.
* `n_tokens` is read with `GET /slots` (the wire field is `n_prompt_tokens`, not "`n_past`" — D35)
  right before deciding.
* `restore_kv` is a no-op when persistence is disabled or no blob exists; on manifest mismatch it
  logs and deletes blob+manifest, then continues empty.
* `current_profile` and `last_known_cfg` live next to the process state in `DefaultModelsService`
  (mutex/RwLock). `last_known_cfg` is needed because after a stop the state no longer carries it.
* A slot switch with an unchanged config performs **no restart** — that is the whole point.
* **Activation is serialized by one lock for the single LLM slot (D40, decided 2026-10-29):**
  the whole `save → stop → start → wait_until_served → restore` block runs under one
  `tokio::sync::Mutex`, **latest-wins** — a later, differing start acquires the lock and cancels
  the in-flight activation (the wait loop re-issues `start` every 500 ms and a differing queued
  config cancels the running process, `managed-process`), and `wait_until_served` gains two
  exits: the state is `Running` a *different* configuration, or the client's HTTP request is
  cancelled (axum `cx.is_cancelled()`). No deadline (D20). The pseudocode above describes one
  request at a time; the lock is what makes it so. `docs/unreviewed-areas.md` §20g.

## 10. CLI and environment

> **Status P2.4:** the five flags and their env vars are parsed, validated and logged once at
> startup, and `--kv-cache-persistence-location` now has three real effects: startup creates the
> directory (missing parents included), canonicalises it, takes `flock(.lock)` for the life of the
> process, prints the filesystem report (§11), **sweeps** the directory (§12) before anything is
> spawned, and — as of 2.4 — passes the canonical directory to the spawned **language-model**
> `llama-server` as `--slot-save-path` (the embeddings server gets none). `--kv-cache-max-age-days`
> is the sweep's age bound: entries whose
> `max(blob mtime, last_used_at)` is older than N days are deleted. A directory it cannot use — a
> second instance holding the lock, an unwritable path — warns and turns persistence off **for that
> run**; the gateway starts regardless (D30). With phase 3 the flag acts end to end: saves
> and restores run on slot/model switches (3.2-3.3), `min-tokens` gates the save (3.2c),
> and `--kv-cache-max-gb` is the post-save eviction budget (3.4).
> ~~`--kv-cache-profiles` gates the `/{slot}/…` routes~~ — since 2026-11-19 every slot routes; a
> `404` (D28). Relative locations resolve against the executable's directory, never the cwd.
>
> **A3 (2026-11-20):** the default is no longer `<exe dir>/persisted_kv_caches` but the user's
> cache root (`--kv-cache-root` / `MAI_KV_CACHE_ROOT` / per-OS default) with the store in its
> `llama-cpp` subdirectory, and a `using cache_root '<path>' (kv persistence: …, <cap> GiB,
> <age> days)` line is emitted on **every** start — see the table and the deletion order below.
>
> **B1 (2026-11-20):** everything below still describes the *behaviour*, but the code now lives in
> the engine (`inference-backends::llamacpp::slotcache`) and the gateway only sees
> `SlotCacheOutPort` — `capability()`, `save(slot)`, `restore(slot)`, `usage()`, `slot_state(slot)`.
> There is no `.slot` name, no manifest and no cache key in `gw-server` any more.

| flag | env | default | meaning |
| --- | --- | --- | --- |
| `--kv-cache-root <PATH>` | `MAI_KV_CACHE_ROOT` | `$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server` (Linux) · `~/Library/Caches/mai-server` (macOS) · `%LOCALAPPDATA%\mai-server\cache` (Windows) | **A3**: the user-scoped root (design note §4). The store directory is `<root>/llama-cpp`. Printed on every start: `using cache_root '<path>' (kv persistence: <on\|off>, <cap> GiB, <age> days)`. CLI > env > OS default |
| `--kv-cache-persistence-location <PATH\|none>` | `KV_CACHE_PERSISTENCE_LOCATION` | `<cache root>/llama-cpp/` | where blobs live; `none` disables persistence entirely. An explicit path names the directory itself and wins over `--kv-cache-root` |
| `--kv-cache-max-gb <N>` | `KV_CACHE_MAX_GB` | `64` | total budget (effective = `min(N, avail − reserve)`) |
| `--kv-cache-max-age-days <N>` | `KV_CACHE_MAX_AGE_DAYS` | `6` | startup sweep: delete unused entries older than N days |
| `--kv-cache-min-tokens <N>` | `KV_CACHE_MIN_TOKENS` | `2048` | do not persist contexts shorter than this |
| ~~`--kv-cache-profiles <N>`~~ | ~~`KV_CACHE_PROFILES`~~ | — | **removed 2026-11-19**: the slot table is fixed at ten, all routable |

Reserve: 10 GiB or 2 % of the filesystem, whichever is larger.

Path resolution (A3): the root comes from `--kv-cache-root`, else `MAI_KV_CACHE_ROOT`, else the per-OS
default — a **pure function over an injected environment** (`cache_root_from`), so all three
conventions are tested on one box. `XDG_CACHE_HOME` wins on every platform when set to a non-empty
value; an empty one is treated as unset (an empty `$HOME` must never produce a `/`-relative path).
No derivable root (a container or systemd unit without `HOME`) → **warn, persistence off for the
run** (design §9b-5), never a guess. An explicit `--kv-cache-persistence-location`/env names the
store directory and always wins over the root, whatever the flag order. The chosen directory is
`create_dir_all`ed → `canonicalize`d; a *relative* path (root or location) resolves against the
**executable's directory**, not the cwd and not llama.cpp's execdir.

Deletion (design §4, at startup inside the store directory): **unusable → delete** (unreadable or
short header, another `llama_build`, the weights gone or changed, a `config_key` inconsistent with
its own header) · **aged → delete** · **over the one global cap → delete oldest**. The *alias no
longer in the catalogue* rule is deliberately **not** implemented yet: with today's flat
`pN__<key>.slot` naming the alias is not part of the file name or the header, so the rule would have
nothing to compare. It arrives with B1/B3, where the layout becomes `<root>/llama-cpp/<slot>/<alias>.slot`
and the header records the alias.

Note for the operator: the old default (`<dir of the executable>/persisted_kv_caches`) is no longer
used or swept by anything — a `target/release` default was deleted by `cargo clean` and shared
between production and a probe instance. Delete the stale directory once by hand; it is cache.

## 11. Startup sequence (`gw-server/src/main.rs`)

> **Status P2.4:** steps 1, 2, 3 and the effective-policy line are live —
> `inference_backends::llamacpp::slotcache` (directory + `flock` + filesystem report + the §12
> sweep) with the manifest type / config key / naming in its `manifest` module — both **moved
> there from `gw-server` by step B1** (design note §9-B1: the engine decides everything about
> persistence, the gateway supplies `(slot, alias)` and the policy numbers). All called from `main`
> before any controller exists, and `slot_save_path` passed into the LLM controller as of 2.4.
> **Step 4 is moot since B1c**: the service keeps no policy and no KV state beyond `current_slot` —
> it asks `SlotCacheOutPort` for a save or a restore and the engine answers. Moving the *policy
> itself* (cap, age, min-tokens) to construction is step **B3**.
>
> **D33 (reap order, review F2):** the orphan reaping and the port wait run in `main` **above**
> the store open and the sweep. An orphan from a signal-killed run no longer holds the flock
> (it died with its gateway), so the new instance legitimately owns the lock while the old child
> may still be writing — reaping first closes that window ("never delete anything while a backend
> is running").
>
> **Deviation:** the report uses **`statfs(2)`, not `statvfs(2)`** — glibc's `struct statvfs` has no
> `f_type` field, and the mount type is the point of the check. Sizes come from `f_blocks`/`f_bavail`
> × `f_frsize` (fallback `f_bsize`), i.e. the same numbers `statvfs` would give.
>
> **Deviation (D32):** the sweep's *current build* — the value `llama_build` is compared against —
> comes from running the very `llama-server` binary (`<execdir>/<command> --version`, parsed to
> `b<build>-<commit>`, the `llama_build_info()` form). Neither the source tree nor the CMake stamp
> is trusted: measured on this machine, `build/` held git HEAD `184f65360`, a stamped
> `build-info.cpp` of `11783/339f3242c`, and a binary reporting `10087/1f66c3ce1` — three identities
> in one directory. If the binary does not answer, the sweep warns and skips the `llama_build` rule;
> it is the one rule no other source can answer at startup.
>
> Measured on this machine (a second gateway on spare ports, `--no-default-embedding-startup
> --no-chatui-model-ensure`, no model loaded):
>
> ```text
> INFO kv-cache store: '/tmp/gw-2-2/kv' on ext2/3/4 (0x0000ef53), 769.4 GiB total, 277.1 GiB
>      available, 63% used - instance lock held
> INFO kv-cache policy: location='/tmp/gw-2-2/kv', budget=64 GiB / effective 64 GiB
>      (277.1 GiB available, 15.4 GiB reserve), max-age=6 days (from last use), min-tokens=2048,
>      slots=3 enabled (default, slot-1, slot-2)
> # second instance, same directory - it starts and serves anyway, without persistence:
> INFO kv-cache store: '/tmp/gw-2-2/kv' is not usable for this run - another process holds the
>      instance lock '/tmp/gw-2-2/kv/.lock'
> WARN KV-cache persistence is off for this run - '/tmp/gw-2-2/kv' could not be used as the cache
>      directory (…); no blobs are read or written
> # tmpfs target:
> INFO kv-cache store: '/dev/shm/gw-kv-2-2' on tmpfs (0x01021994), 62.5 GiB total, 62.4 GiB
>      available, 0% used - instance lock held
> WARN '/dev/shm/gw-kv-2-2' is on tmpfs (0x01021994) - KV caches written there do not survive a
>      reboot; move them to a disk-backed filesystem if the context must outlive a restart
> INFO kv-cache policy: location='/dev/shm/gw-kv-2-2', budget=64 GiB / effective 52 GiB (62.4 GiB
>      available, 10.0 GiB reserve), …
> # P2.3, a planted store: orphan blob, foreign-build entry, 29-day-old entry, orphan manifest,
> # one valid entry — every deletion one info line, then the summary; the valid entry untouched:
> INFO kv-cache sweep: current llama.cpp build 'b11829-184f65360' (from './build-rocm/bin/llama-server' in '/data0/inference/llama.cpp')
> INFO kv-cache sweep: deleted 'p0__0000000000000000.slot' (2048 B) - no manifest 'p0__0000000000000000.manifest.json' - a blob without a manifest is never restorable
> INFO kv-cache sweep: deleted 'p1__06b2543a6dc32d0e.slot' (3072 B) - saved by llama.cpp 'b99999-123456789', this run starts 'b11829-184f65360' - never restorable
> INFO kv-cache sweep: deleted 'p1__06b2543a6dc32d0e.manifest.json' (384 B) - sidecar of 'p1__06b2543a6dc32d0e.slot'
> INFO kv-cache sweep: deleted 'p2__ce32737e8fc2420e.slot' (1024 B) - unused for 29 days (limit 6 days, measured from last use)
> INFO kv-cache sweep: deleted 'p2__ce32737e8fc2420e.manifest.json' (382 B) - sidecar of 'p2__ce32737e8fc2420e.slot'
> INFO kv-cache sweep: deleted 'p1__1111111111111111.manifest.json' (2 B) - manifest without a blob - 'p1__1111111111111111.slot' is not there
> INFO kv-cache sweep: deleted 6 file(s) (6912 B); 1 blob(s) / 4096 B remaining (p0: 1)
> # and with --llamacpp-execdir pointing at nothing: keep, do not clear (D32)
> WARN cannot read the llama.cpp build of './build-rocm/bin/llama-server' in '/nonexistent' - the sweep cannot match blobs to a build, so it keeps entries it cannot verify instead of deleting them
> INFO kv-cache sweep: deleted 0 file(s) (0 B); 2 blob(s) / 7168 B remaining (p0: 1, p1: 1) - llama_build rule skipped (this run could not read a llama.cpp build)
> ```
> Killing the owner released the lock immediately (the next start took it), and `.lock` stayed on
> disk — a zero-byte dot-file, outside the `*.slot` / `*.manifest.json` sets the sweep walks.

```
1. parse flags/env
2. if location != none:
     resolve + create directory                                [live P2.2]
     flock(.lock) exclusive, non-blocking                      [live P2.2]
         held → warn "another instance uses this cache directory", disable persistence for this run
     statvfs → log: path, mount type, total/available, usage % [live P2.2, statfs(2)]
         f_type == TMPFS_MAGIC or OVERLAYFS → warn "not persistent across reboots"
     sweep (rule set in §12) → log: deleted N files (M MiB), remaining K files / S MiB, per slot
                                                                 [live P2.3]
     log effective policy: location, budget (max / avail-bound), reserve, max-age, min-tokens, slots
                                                                 [live P2.1]
3. create controllers, passing slot_save_path = Some(abs path) when persistence is enabled      [live 2.4]
4. create DefaultModelsService with the KV policy + slot state                              [3.x]
5. build the router (per-slot nests + stateless default)                             [live, no KV state]
```

## 12. Startup sweep rules

> **Status P2.3 — live.** The rules below are implemented as written, in this order, first match
> winning per blob (`KvCacheStore::sweep`, under the store lock, before the first spawn), plus four
> elaborations the table leaves open:
>
> * **"corrupt" includes the file name**: `config_key` must equal the key embedded in
>   `<stem>__<key>.slot` (a blob filed under the wrong key is unreachable garbage), and a name that
>   does not parse as that shape is corrupt too — `slot_file_name` is the only writer (§7).
> * **an unknown current build skips rule 2** with a warning instead of deleting everything it
>   cannot match (D32); every other rule still runs.
> * **the manifest's `slot` field is never a deletion reason** — it is advisory (§8); the file
>   stem only groups the summary's remaining counts.
> * **deletion counts per file** — a blob and its sidecar are two files in "deleted N files
>   (M MiB)", the sidecar's line reading `sidecar of '<blob>'`. A blob whose name is not valid
>   UTF-8 has no readable manifest counterpart by definition and goes via rule 1.
> * `X.manifest.json.tmp` (the §8 write protocol's crash leftover) matches neither `*.slot` nor
>   `*.manifest.json` and is **not swept** — a few hundred bytes; recorded in
>   `docs/unreviewed-areas.md` §18 rather than deleting beyond the table.

For every `*.slot` in the directory:

| condition | action |
| --- | --- |
| manifest missing, unparseable, or `format` unknown | delete blob (+ manifest) |
| blob length ≠ manifest `n_blob_bytes` (`None` = written before 3.6, skipped) | delete (the pair misdescribes its own bytes — 3.6) |
| `llama_build` ≠ current build | delete (never restorable) |
| `model_path` missing on disk, or size/mtime differ from the manifest | delete (weights changed) |
| `config_key` not consistent with the manifest's own fields | delete (corrupt) |
| effective age (max(blob mtime, `last_used_at`)) > `--kv-cache-max-age-days` | delete |
| manifest without blob | delete |

Never delete anything while a backend is running (this runs before the first spawn). Log one line
per deletion at `info`, a summary at the end.

## 13. Budget, eviction and the dirty flag

> **B1c amendment (2026-11-20):** there is no dirty flag in the gateway any more. The engine keeps the
> token count of what it last persisted (or restored) per `(slot, config key)` and compares it with
> the slot's `n_prompt_tokens` from `GET /slots`: equal means "nothing changed, do not write". That is
> the same SSD-wear protection with a fact instead of a flag — and it cannot drift from what is
> actually on disk. The rest of this section is implemented as written, in the engine.

* **Dirty tracking**: a flag per `(slot, config_key)` that starts `false`, is set when a chat
  request is forwarded to the slot, and cleared on a successful save. A clean slot is never
  written — this is the main protection against SSD wear (a full-context `swift15` blob is ~16 GiB;
  rewriting it on every switch for nothing is the failure mode to avoid).
* **Before a save**: if `avail − reserve < 1 GiB`, skip the save with a warning.
* **After a save**: compute directory total (stat all blobs). While total > effective budget,
  delete the entry with the oldest `last_used_at` **excluding the file just written**; log each
  eviction with slot, `n_tokens`, age and size.
* **On restore**: refresh `last_used_at` in the manifest (atomic rewrite) so the age rule measures
  *use*, not creation. Age fallback = blob mtime.
* Accounting lives in memory after the startup scan; the filesystem is the source of truth and is
  re-scanned lazily if a file operation fails unexpectedly.

## 14. `/stop`, shutdown, crash

* `/stop` (prompt command): save the current slot first, then stop **both backends** —
  LLM and embeddings (D42: already in the code, pinned by a test in 3.5; the next
  embeddings request restarts the embeddings backend lazily). Otherwise a manual stop
  silently drops the context.
* Graceful shutdown (implemented in 4.1): a SIGTERM/SIGINT handler on the tokio
  runtime saves the current slot via `save_current_before_stop()` (3.5, best-effort),
  then stops **both** backends (idempotent), before the server drains in-flight requests
  — a manual kill does not silently drop the current context, and a signal-killed gateway
  does not orphan the `llama-server` children (D21). `kill -9` leaves no time for a save:
  documented, not fixed.
* Crash: nothing to do — the manifest-first protocol guarantees the half-written blob is
  discarded by the next sweep. Orphaned *processes* are handled by `reap_orphaned_backends`.

## 15. Error handling matrix

| situation | behaviour |
| --- | --- |
| persistence disabled / `none` | no `--slot-save-path`, no save/restore, no directory, requests work as today |
| no blob for the slot | nothing to restore, request proceeds with an empty slot |
| blob valid | restore; on success refresh `last_used_at` |
| manifest mismatch | log, delete blob+manifest, proceed empty |
| restore fails (llama.cpp error) | log, proceed empty |
| save fails (backend error, crash mid-write) | log, request unaffected; the sidecar was removed *before* the save (§8 step 1, 3.6), so if the backend wrote anything the blob is now manifest-less (sweep rule 1) — the dirty flag stays set for a later save |
| lock held | warn once, persistence disabled for this run |
| directory not creatable | warn, persistence disabled for this run |
| `GET /slots` unavailable | skip the save (cannot know `n_tokens`), log once |

## 16. Files to touch

> **This table is the original plan (phases 2/3), kept for the reasoning. Where things actually
> landed is marked inline: since B1 the whole cache lives in
> `inference-backends::llamacpp::slotcache`, and `gw-server` holds only the port and its adapter.**

| file | change |
| --- | --- |
| `gw-server/src/domain/slot.rs` *(new)* | `ProfileDef`, `PROFILES`, `Slot` handle, `from_url_segment`, `file_stem`, enabled-subset helper |
| `inference-backends/src/llamacpp/slotcache/cache.rs` | the engine's side of the protocol: `save(slot_index)` / `restore(slot_index)` — the §8 manifest-first order, the `min_tokens` gate, the "a clean slot is never written" rule (the token count last persisted per `(slot, config key)`), the pre-save `statfs`, the post-save budget, and `usage()`. It owns the running configuration (`note_running`), which is why the gateway never needs a llama.cpp type to ask for a save |
| `gw-server/src/domain/model/kvcache.rs` *(new)* | `KvCachePolicy` (budget/age/min-tokens), `Manifest` (serde), `config_key()`, pure `evict_candidates()`, `should_persist(n_tokens, dirty)` — **moved 2026-11-20 to `inference-backends/src/llamacpp/slotcache/manifest.rs` (B1)**
| `gw-server/src/domain/ports/mod.rs` | **shipped as `SlotCacheOutPort { capability, save(slot), restore(slot), usage, slot_state }`** (B1c); `refresh_last_used` is internal to the engine now, and `ensure_*` gained their `Slot` parameter in phase 3 |
| `gw-server/src/infrastructure/adapter/kvcachestore.rs` *(new)* | dir resolution, `flock`, `statvfs`, startup sweep, save/restore via HTTP, atomic manifest write, accounting + eviction — **shipped as `inference-backends/src/llamacpp/slotcache/store.rs` + `cache.rs` (B1); the gateway kept only `SlotCacheAdapter`** |
| `gw-server/src/infrastructure/adapter/kvslotclient.rs` *(new)* | **live 2.5**: minimal hyper client for `GET /slots` and `POST /slots/{id_slot}?action=save\|restore` with the API key; no timeouts (D20); not wired into a service yet (phase 3) — **moved 2026-11-20 to `inference-backends/src/llamacpp/slotcache/client.rs` (B1)**; it now takes the key string, not the gateway's `SecurityConfig` |
| `inference-backends/src/llamacpp/mod.rs` | `LlamaCppBackend.slot_save_path: Option<String>`; emit `--slot-save-path` when `Some` |
| `gw-server/src/domain/service/defaultmodelsservice.rs` | `current_slot`, `last_known_cfg`; orchestration from §9; drop `llamacpp_parallel_processings` (parallel is a constant 1 now that `/api/{n_parallel}` is gone) — **B1c deleted the dirty flags and the protocol; B2 collapses the orchestration into `start(target)`/`stop()`** |
| `gw-server/src/application/openairouter.rs` | per-slot nests; stateless router bound to `Default`; remove `/agent/…`, `/api/{n_parallel}/…`, `forced_agent`; stream registry key + slot; `warn` on unmatched root paths |
| `gw-server/src/main.rs` | new flags/env; startup sequence §11; pass `slot_save_path` and the KV store into the service/router |
| `gw-server/tests/chat_ui_integration.rs` | mocks implement the new signatures; tests for slot routing and removal of the old routes |
| `README.md`, `docs/PLAN.md`, `docs/unreviewed-areas.md`, `docs/preview-v2/README.md` | document the new surface, the KV subsystem and the superseded decisions |

## 17. Implementation phases (each compiles + tests green on its own)

**Phase 0 — docs (this commit).** Design + PLAN/README pointers. No code.

**Phase 1 — slots + routing (no persistence).**

> **Status: done** (steps 1.1-1.5, commits `c31bfb9` … `7c5076b`). The stream-registry bullet above
> was found to rest on a wrong premise and is deferred to phase 4 (`docs/unreviewed-areas.md` §16b).
> 24 lib + 30 integration tests green.
`slot.rs`, per-slot nests, stateless default binding, remove `/agent` + `/api/{n_parallel}`,
stream key, `warn` on unmatched roots.
*Accept:* `/{slot}/api/v1/chat/completions` and `/{slot}/chat/…` reach the pipeline with the
right slot; unknown slot → 404; the 25 existing integration tests still pass (adjusted for
the removed routes); no KV code yet.

**Phase 2 — persistence plumbing (inert by default).**

> **Status: phase 2 complete.** 2.1 written (flags/env, one startup line, enabled-subset routing
> gate = D28), 2.2 written (directory created + canonicalised, `flock(.lock)`, filesystem report
> with the tmpfs/overlay warning, fs-bound budget in the policy line), 2.3 written (the §12 sweep —
> manifest type, config key and naming landed with it, D31; current build read from the binary
> itself, D32), 2.4 written (the canonical store directory is passed to the spawned LLM backend as
> `--slot-save-path`; the embeddings backend gets none; the orphan reaping moved above the store
> open, D33) and **2.5 written** (`infrastructure::adapter::kvslotclient` — `GET /slots` and
> `POST /slots/{id_slot}?action=save|restore` against the verified wire shape, D35; built and
> tested, not wired into a service yet — that is phase 3). Nothing is saved or restored anywhere.
Flags/env, path resolution + lock + statvfs report + startup sweep, `--slot-save-path` in the
spawn, `kvcachestore` + `kvslotclient`, manifest type/key, policy struct.
*Accept:* with `--kv-cache-persistence-location none` nothing changes; with a path, the startup
report appears and llama.cpp gets `--slot-save-path`; sweep deletes a planted stale file.
(2.1-2.4 measured: `none` → `location=disabled`, no directory touched; a path → the report above,
with `flock` excluding a second instance, **and** a planted store swept live — all six deletion
reasons in the log, the valid entry untouched, and an unreadable llama.cpp build keeping everything
it could not match. The `--slot-save-path` argument construction and the slot client's wire shape
are unit-tested; the spawn-line from a live process is deferred to the operator — headroom below
the 40 GiB band at implementation time.)

**Phase 3 — save/restore + dirty + eviction.**

> **Status: 3.1 done.** `DefaultModelsService` records the KV identity state next to the
> process state (design §9, §13): `current_profile` (the slot whose context the running slot
> holds), `last_known_cfg` (the configuration of a backend the process state no longer carries —
> set when a model switch is about to stop the running backend, cleared once the requested
> configuration is served again) and the per-`(slot, config key)` dirty flags (set when a
> chat request is forwarded to the slot; cleared on a successful save — that is 3.2). The §6 key
> of a resolved configuration is `config_key_of(&LlamaCppConfigArgs)` in `domain::model::kvcache`.
> **3.2d wired the first save/restore callers** — the §9 case table below.
>
> **Status: 3.2a-3.2d done.** 3.2a: the canonical model path at agent load (D41). 3.2b: the
> activation lock (D40) — one `tokio::sync::Mutex` for the single LLM slot, latest-wins,
> `wait_until_served` bails on a re-targeted configuration or a cancelled client request (no
> deadline, D20). 3.2c: `save_kv` / `restore_kv` on the 2.5 slot client (every no-op branch,
> the dirty-flag clear on success, failure keeps state). **3.2d: the §9 case table is wired
> into `ensure_requested_languagemodel_is_served`, under the 3.2b lock** — a matching
> configuration does `save_kv(current_profile, cfg)` → `restore_kv(slot, cfg)` **without a
> restart** (a slot-only switch is a save + restore, never a reload); a switch does
> `save_kv(current_profile, last_known_cfg)` **before** the stop → `wait_until_served` →
> `restore_kv(slot, wanted)` → `current_profile = Some(slot)`. **3.2e (the closeout):**
> gates green 2026-10-30 (117 lib +1 ignored / 11 bin / 31 integration); the manual swift15
> scenario below **ran live 2026-10-31** — slot-only switch `default` → `slot-2` saved
> `p0__<key>.slot` with no backend restart, the switch back saved `p2__<key>.slot` and
> restored `p0__<key>.slot`, the prompt-eval skipped the restored prefix (135 of a 2312-token
> prompt), both blobs on disk (unreviewed-areas §19c; capture `logs/kvprobe-32e.jsonl`).
>
> **Status: 3.3a done (2026-11-01).** A successful save writes the §8 manifest next to the
> blob: the previous sidecar is deleted, the model file is stat'd, and the manifest lands
> via `.tmp` + atomic `rename` (`KvCacheManifest::for_save`,
> `kv_cache_store::write_manifest_atomic`). A save that cannot be described by a manifest
> (unknown build identity, model file gone, write failure) is left manifest-less on
> purpose — the sweep deletes it — and keeps the dirty flag set. 3.3b adds the manifest
> check on restore.
>
> **Status: 3.3b done (2026-11-01).** `restore_kv` now validates the sidecar before handing
> the blob to the backend (`kv_cache_store::check_manifest_for_restore`): present,
> parseable, current-format, matching build, matching model size/mtime, self-consistent
> `config_key` matching the configuration being restored. A match is what makes a restore
> *safe*, not just possible: mismatched entries are logged, deleted (blob + manifest) and
> the slot proceeds empty; an unverifiable build skips without deleting; a successful
> restore refreshes `last_used_at` and rewrites the sidecar atomically (the §13 hook).
>
> **Status: 3.4 done (2026-11-02) — phase 3 is closed except 3.5.** The §13 budget policy is
> live in `save_kv`: **before** the save, a fresh `statfs` of the store directory refuses the
> save with a warning when fewer than 1 GiB are free after the reserve (`pre_save_space_ok`,
> `MIN_FREE_BEFORE_SAVE_BYTES`); **after** a successful save + manifest, `enforce_budget`
> deletes the entry with the oldest `last_used_at` (manifest time, blob-mtime fallback),
> never the file just written, until the directory total is within
> `effective_budget_gib(max_gb)` of that fresh `statfs` — one `kv-budget: evicted …` line per
> eviction (slot, tokens, age, size) plus a summary. The directory is re-scanned after
> every deletion, so a delete race converges on the next-oldest (unreviewed-areas §24a:
> the live eviction ran in the closeout probe; the 1 GiB skip and the race are unit-
> tested only). `--kv-cache-max-gb` is threaded to the service (`kv_max_gb`); the budget is
> always computed at call time, never from the startup report. 16 new tests (5 store +
> 2 service, over the 3.3's 16); gates green: 140 lib (+1 ignored) + 11 bin + 31
> integration.
>
> **Status: 3.5 done (2026-11-02) — phase 3 is closed.** The `/stop` short-circuit now
> saves the current context *before* stopping: `save_current_before_stop()` on
> `DefaultModelsService` (new `ModelsServiceInPort` method) runs under the 3.2b
> activation lock, reads the process state and, for a `Running`/`Starting`
> configuration, calls `save_kv(current_profile, cfg)` — inheriting the 3.2c no-op
> branches (persistence off, no slot, clean slot, below `min_tokens`); a failed
> save logs and the stop proceeds (design §14, D42). D42 is pinned, not implemented:
> the handler already stopped both managers; the new integration test asserts the
> order `save → stop → stop` with the mock controllers. 6 new tests (5 service +
> 1 integration); gates green: 145 lib (+1 ignored) + 11 bin + 32 integration. Next is step
> **3.6** (the F1/F2 fix from the P3.3 review — §8's step order and/or the blob length in the
> manifest), then phase 4.
>
> **Status: 3.6 done (2026-11-04) — the F1/F2 fix from the P3.3 review** (operator decision:
> both closes plus the save-time check). §8's step order is restored — `save_kv` removes the
> previous sidecar **before** the save `POST` (a failed removal aborts the save), so an
> interrupted save leaves a manifest-less blob (sweep rule 1), never a partial blob under the
> previous sidecar; the manifest records the blob's length (`n_blob_bytes`, `Option<u64>` +
> `#[serde(default)]` — no format bump, `None` = written before the check existed), populated
> from the save response's `n_bytes` (`file.tell()` of the main payload plus the two appendix
> writes, i.e. the final file size), compared against `metadata(blob).len()` in the sweep **and**
> the restore check, and verified against a fresh stat **before** the manifest is written (this
> is §8 step 3's "stat the blob", which the code now actually does). F2 is closed by the same
> move (the sidecar now goes before the unknown-build check). The two false claims went with it:
> §15's "save fails → keep the old file state" and `save_kv`'s failure log line. 7 new tests
> (the short-blob-under-an-honest-manifest state no test covered, at all three levels;
> failed-save-leaves-no-manifest; unknown-build and gone-model re-saves over an existing
> entry; save-with-length-mismatch); §25a's two factual errors corrected in place. Gates
> green: 130 gw-server lib (+1 ignored) + 11 bin + 32 integration. Next is phase 4 (4.1 the
> graceful-shutdown save hook, 4.2 the docs pass).
>
> **Status 3.6 reviewed** (deep review of `97dc977`, 2026-11-05, tip `6168018`): **no defect.**
> The four planned focus areas were re-derived and upheld: the delete-failure abort is correct
> and runs after every skip gate (a save skipped for min-tokens / free-space / an unavailable
> slot table never removes the sidecar; a failed removal returns before the `POST`, the pair is
> kept, the dirty flag stays set); the `None` length semantics are as designed (`for_save`
> always writes `Some`, no format bump, cross-version readable both ways), with one stated
> blind spot — a pre-3.6 zombie pair (short blob + `None` sidecar) is cleaned only by rule 5,
> none is known on disk, and it can never be restored (upstream throws); the new length reason
> agrees in **both** gates, placed before the build-unknown branch in both (a byte-level fact,
> build-independent); and the durability note holds — neither unlink nor rename fsyncs the
> directory, so after a power loss the old sidecar can survive, but every resulting state is
> either the honest old pair, caught by the length check B, or caught at load time by
> upstream's magic/content checks (the one successfully-restoring interleaving misses only
> auxiliary appendices, which upstream tolerates). Notes §26a-§26d in
> `docs/unreviewed-areas.md`; the §12 table gained the length-check row. Report:
> `archive/DEEP-REVIEW-P3-3.6.md`; no code changed by the review.
>
> **Status 3.3 reviewed** (deep review of `fd5edab`/`431c866`/`dd9d6c0`, 2026-11-04, tip
> `1e1b5a8`): **one defect, fixed in 3.6 (2026-11-04).** The restore side (§8/§9 validation,
> `check_manifest_for_restore`, the
> `last_used_at` refresh) is **upheld** — its reject reasons are exactly the sweep's rules 1/2/4
> (the wanted-key row through rule 4's file-name half), it never deletes what it cannot match, and
> the reasons-set agreement against §12 was verified rule by rule (§25b). The write side (§8's
> numbering) is **not**: deleting the previous sidecar *after* the save cannot preserve anything a
> crash would have spared, because llama.cpp writes the blob into its final path (`"wb"`, then two
> `ios::app` appendices), so an interrupted save leaves a partial blob under a valid-looking
> sidecar that no rule of §12 or of the restore check can see — and §15's "keep the old file state"
> row is false for the same reason. F1/F2 (the unknown-build variant of the same pair) are open in
> `docs/unreviewed-areas.md` §25a with two small closes; **step 3.6** is the fix. §23a's save-side
> argument is corrected, §25c corrects the `GGML_ASSERT` premise of D11/D26/§8, and §25d records a
> 3.4 ordering note (the budget pass runs before the activation's restore). Report:
> `archive/DEEP-REVIEW-P3-3.3.md`; no code changed by the review itself.
>
> **Status 3.1 reviewed** (deep review of `11290d7`; the surviving findings are §20a-§20g, the
> rejected one is §20e): the state
> transitions were re-derived against this design and re-verified; nothing in them is a defect.
> The review's F1 ("dirty key taken before the wait") is **rejected** — group-key equality implies
> config-key equality, so the pre-wait key is the served key (§20e). Two of its notes became the
> open items above: the canonical-path string behind §6 (§20f) and the missing serialization of
> this algorithm (§20g); a third (§20a: what `ensure_any` records when the backend is `Stopped`)
> is now pinned by tests.
>
> **Status 3.2 reviewed** (deep review of 3.2a-e, 2026-11-03): the activation work was
> re-derived against §9/§13/§15 and re-verified — **no defect**. The lock really does serialize
> the activation block (§20g's requirement), the 500 ms `start` re-issue is idempotent against
> the `managed-process` state machine, and the D40 re-target exit is defensive only — nothing
> outside the lock mutates the process state. The §13 dirty flag has exactly one clearer (a
> successful save *and* manifest write), so a failed save cannot lose a context silently. The
> one noted item (§24c: the C1b observation runs outside the lock, so `last_n_prompt_tokens`
> can be one observation stale) is diagnostic-only and left as-is.
`current_profile`/`last_known_cfg`, save-before-stop, restore-after-ready, in-process slot
switch, dirty tracking, budget eviction, `last_used_at` refresh, `/stop` save.
*Accept (manual, swift15):* chat in `default`, switch to `slot-2`, switch back → log shows
save/restore of the right files, no restart on the slot-only switch, prompt-eval skips the
restored prefix; a second slot keeps its own context; a deliberate config change produces a
second file instead of overwriting.

**Phase 4 — polish.** Shutdown save hook, retention logs, docs/README final pass, `unreviewed-areas`
update.

> **Status: phase 4 complete (2026-11-05).** 4.1: the graceful-shutdown save hook — a
> SIGTERM/SIGINT handler on the tokio runtime (both signals race, first wins) saves the
> current slot via the 3.5 `save_current_before_stop()` (best-effort, under the 3.2b
> activation lock — a dead backend fails the save promptly, a save that is still running
> finishes, D20) and then stops **both** backends (idempotent: a signal after `/stop` is a
> no-op save over stopped backends) before the server drains in-flight requests
> (`axum_server::Handle::graceful_shutdown(None)` — axum-server 0.8 has no
> `serve_with_graceful_shutdown`, the `Handle` is the API). `kill -9` leaves no time for a
> save: documented, not fixed. 2 new bin tests; live-verified 2026-11-05 on a model-less
> probe gateway (SIGTERM and SIGINT, clean exits, no orphaned backends). The retention/
> eviction logging this phase named already landed with 3.4 (the `kv-budget: evicted …`
> lines) and 2.3 (the sweep summary). 4.2: the docs/README/unreviewed-areas final pass
> (README gate counts and known gaps, this file's phase statuses, `unreviewed-areas.md`
> §1c/§16b/§24b, `AGENTS.md` §5). Gates green: 149 lib (+1 ignored) + 13 bin + 32
> integration. **The plan is complete.**

## 18. Tests

Unit (no I/O): `Slot::from_url_segment` (valid, unknown, case, injection attempts like `"../x"`,
`"p0"`, `"default/"`); `config_key` stability and sensitivity (ctx/KV-type change → new key; build
change → same key); `Manifest` round-trip; `evict_candidates` (LRU order, excludes the protected
file, respects budget); `should_persist` (min-tokens, dirty).

Integration (mocks): slot routing, 404 for unknown slot, removed routes, stream keys.

Manual end-to-end (documented in the plan, run once per phase 3): the swift15 scenario above, plus
`--kv-cache-persistence-location none` behaving exactly like today.

## 19. Risks

| risk | mitigation |
| --- | --- |
| restore of an incompatible blob corrupts the KV silently | manifest gate, fail closed, manifest-first write protocol |
| a runaway config set fills the disk | budget + LRU + min-tokens + age sweep; save skipped when `avail − reserve` is low |
| two instances share the directory | `flock`; warn and disable persistence for the loser |
| SSD wear from repeated saves | dirty flag; skip clean slots; min-tokens |
| the UI escapes the slot prefix (root-absolute call) | stateless routes are bound to `Default`; warn on unmatched root paths for one session |
| per-config files accumulate after experiments | 6-day age sweep measured from last use (plus rename/move of the model covered by "model path missing → delete") |
| operator runs from `target/release` and loses caches on `cargo clean` | documented; `run_*.sh` should set an absolute location |

## 20. Deliberately not part of this

* Multiple simultaneous processes / real llama.cpp slots / `--parallel > 1`.
* Sharing one KV cache between slots.
* Compression or deduplication of blobs.
* Per-slot quotas (global LRU by last use is enough).
* Persisting the *draft/MTP* state separately — llama.cpp writes it inside the slot file already.

## 21. Amendment A1 — the chat route and the tracked chat model

**Status: agreed with the operator 2026-11-09 (D43-D50 in `docs/PLAN.md` §2).** **Landed:** the
precondition probe **P5.0** (measured PASS, 2026-11-11, `docs/unreviewed-areas.md` §28), **P5.1a** (the
307) and **P5.1b** (2026-11-12: everything in §21.3 except the withdrawn admin API). **Pending:** the
model half — §21.2's model rows and §21.4 (P5.2), then P5.3-P5.5. Implementation plan:
`docs/PLAN.md` D43-D50 + D72 + D75 (steps P5.0-P5.5 landed; P5.6 optional; the original plan, with the precondition probe and the
open checks U1-U9).

### 21.1 What this fixes

`post_chat_completions_impl` resolves the model as `/model` prefix > payload `model` > **the alias
the running process happens to carry** > `DEFAULT_LLM`. The third term is a process property, so
a request that names no model runs on whatever last loaded a model — which is precisely what happens
when a browser chat (no slot part) is interleaved with an MCP tool's own completion on
`/slot-1/api/v1/…` naming another model. The same resolved string also chooses the agent's
**request defaults** (`chat_template_kwargs`, sampling) and the `(slot, config key)` whose dirty
flag gets set, so one mis-resolution silently applies another agent's chat template *and* attributes
slot `default`'s live context to the wrong blob (`p0__<other key>.slot`), losing the prefill even
after the model is back. Evidence and the full chain: `docs/unreviewed-areas.md` §27a.

### 21.2 The contract

| | CHAT-ROUTE | API-ROUTE |
| --- | --- | --- |
| paths | `/chat`, `/chat/`, `/chat/{*path}`, `/api/v1/{*path}` — **live since P5.1b** | `/slot-n/api/v1/{*path}` — **live since P5.1b** (it is the only slot route left) |
| slot | `Slot::default_profile()` (`p0`) — internal, **never a URL segment** | `slot-n` (`p1`…) |
| model | `/model <alias>` in the last user text, else the tracked `chat_model_alias` | payload `model`, else the tracked `chat_model_alias` |
| payload `model` | ignored, then **rewritten** to the resolved alias before forwarding | authoritative; unresolvable → `503`, never a fallback |
| writes the tracked alias | yes (every successful request) | **never** |
| `/stop` | yes, chat-route-only | no |
| `GET …/models` | open | open (unchanged) |

Resulting invariants: **the running process never selects the model** (the
`get_running_languagemodel_alias()` fallback loses its last request-path caller), and **the chat
model is the system-wide default** — every path resolves a model without knowing what is loaded, and
only the chat route can move it. Invariant 2 of §3 ("a slot never changes which model is served")
stays true: routing decides *which rule* picks the alias, never *which model*.

### 21.3 Routing rules the amendment settles

* **`v1` is the only defined version.** *(live, P5.1b)* `/api/v2/{*path}` and any other `vN` answer `404`
  **by absence** — the explicit `/api/v2` route is deleted and the root `fallback` answers and logs it.
  An unknown *suffix under* `v1` keeps being forwarded (`api_fallback` → `forward_api_request`), so
  the transparent pass-through that lets unknown upstream endpoints work survives. **The gate is the
  version segment, not the suffix** — write this down or someone re-adds the v2 route.
* **`404`, never `403`** *(live, P5.1b)*, and all three 404 classes log distinctly while answering
  identically: nothing claimed the path (`unmatched_route`); the segment is a slot that does not
  route — unknown, disabled, or `default` (a `warn` in `profile_api_dispatch`, the only thing that
  separates this class since the wildcard claims the path); an unexpected path under a live `v1` root,
  whose `warn` names the slot (`api_fallback_impl` takes `Option<Slot>` for exactly this).
  A `403` would leak whether a name exists, which is what §4's exact-match, no-echo table and D28
  exist to prevent.
* **`/chat` → `/chat/` is `307`**, not the `308` that axum's `Redirect::permanent` returns (verified
  in `axum-0.8.8/src/response/redirect.rs:54`; 308 is cacheable by default, exactly like 301) —
  trailing-slash normalization must not be cached. **Landed 2026-11-09**, both sites, with the two
  tests that pinned `PERMANENT_REDIRECT` moved to `TEMPORARY_REDIRECT` (D49).
* ~~`--kv-cache-profiles N` keeps counting **table entries**~~ — removed with the flag (2026-11-19); entry 0 is the chat slot and is not
  routable — `Slot::has_url_segment()`), so `3` routs `slot-1` and `slot-2` — today's set minus
  `default`. *(live, P5.1b; the wording is aligned in `slot.rs`, `model.rs`, the startup line and
  README — U9's four places.)*
* The admin API is withdrawn (D47); the read side of what it was good for becomes `/model` with no
  argument (D50) and, optionally, a read-only `GET /status`.

### 21.4 Where the state lives

`KvSlotState` gains `chat_model_alias: Option<String>` next to `current_profile` /
`last_known_cfg` — the same place 3.1 put the KV identity state, because it is the same kind of
fact: *which conversation the one slot belongs to*. Resolution and recording happen inside the D40
activation lock, so the tracked alias and the served configuration cannot desynchronize; write only
on a successful activation with a resolvable alias; on read, an alias that no longer resolves is
dropped with a `warn` and falls back to `DEFAULT_LLM` (otherwise a deleted agent pins every chat
request to `503` with no way out). The port exposes two methods rather than one with a flag —
`ensure_chat_model_is_served(command) -> String` and `ensure_api_model_is_served(slot, alias)` —
so "an API route cannot move the chat model" is a property of the type, not of discipline.

### 21.5 What it does *not* buy, and why it is still the right trade

A model switch stays a stop + start. That is accepted: a switch **preserves** KV (3.2e measured a
post-restore turn re-prefilling 135 of 2312 prompt tokens), while interleaving two conversations on
the one slot **loses** it (E3: a full re-prefill, every turn, nothing to restore), so paying a reload
to keep a prefix scales and paying re-prefills does not. When two models must alternate fast, the
operator's lever is to point both at the same model for the duration — cheap, because slots make
same-model concurrency a save + restore with no reload. Two caveats, one of them now measured: a
model-switch save/restore **across a restart** was verified by step P5.0 on 2026-11-11 — `save p0 (A)`
→ stop A → serve B → stop B → reload A → `restore`, and the next prompt re-prefilled 24 of 710 tokens
(96.6 % of the prefix skipped, `docs/unreviewed-areas.md` §28) — so the switch really does buy the
prefix back. What it does **not** buy the detourer: its own context is saved only past
`--kv-cache-min-tokens` (at the probe's 512 a 351-token detour was skipped, and at the shipped 2048
the probe would have saved nothing), so a short-lived second slot is the one case that pays a full
reload *and* loses its own prefix. The other caveat stands: alternating two very large models is the
worst case for the unified pool (§22).

### 21.6 Out of scope

A per-**conversation** chat model (the chat model is one global value, and so is `p0`'s KV: two
browser tabs already share the one slot — a second simultaneous chat is a chat-identity feature, not
a URL slot); real slots / `--parallel > 1`; stream-key isolation (§16b, still an open decision); stable diffusion (no server, per-request `sd-cli` — its pool borrow is **D51**/step P6, `agentic-state/SD_POOL_BORROW_TASK.md`, and it deliberately keeps SD on the chat path rather than inventing a third route class);
`/model` inside a multimodal content array (not detected today — documented, not fixed).