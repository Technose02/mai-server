# Backend abstraction + KV-cache ownership — agreed design (2026-11-19)

Status: **design agreed with the operator, nothing implemented except the chat-surface split**
(`chat_router.rs`, commit "application: the chat surface lives in its own module"). Steps A-D below are
the plan; each is its own commit with gates.

---

## 1. The split of responsibility (the whole design in one picture)

```
gw-server (higher abstraction)                    inference engine (per backend kind)
  profile        p0…pN, --kv-cache-profiles        which file to restore for (slot, alias)
  slot           u8, 0..=9                         how to start the process
  alias          the catalogue name                whether to persist, and where
  activation gate (one LLM at a time, D40)         stop() → persist → exit
  chat model tracking (D44)                        optional capabilities (below)
```

**gw-server supplies only `(slot, alias)`.** The alias implicitly selects the backend kind and that
engine's configuration; the engine decides everything about persistence. No cross-backend cache
compatibility is wanted: switching a slot to another model/path may always lose the persisted state,
and that is accepted.

The point of the cache is narrow and stays narrow: **switching between two model+context
constellations must not cost a full re-prefill**. It is a cache, not storage — no backup, no audit, no
guarantee.

## 2. What that removes from gw-server

Deleted from the gateway (moves into the llama.cpp engine):

| today (`gw-server`) | after |
|---|---|
| `config_key_of` / `kv_key_fields` (FNV over model path, ctx, kv types, flash-attn) | gone — the engine's own business |
| `slot_file_name` (`p0__<hash>.slot`) + manifest naming/parsing | gone |
| §12 sweep rules (no manifest, corrupt, build mismatch, age, budget) | the engine deletes what it cannot use |
| budget eviction, `min_tokens` gate, per-`(profile, key)` dirty flags | gone |
| `KvSlotClient` (`/slots` HTTP) | internal to the llama.cpp engine |
| §9 case table + "save before stop" ordering | `stop()` then `start()` — persistence is inside `stop()` |

Kept in gw-server: the activation gate, the stop→start ordering (one call each), chat-model tracking
(D44), the launcher flags, and the **policy numbers** for disk use (§4).

## 3. Slots and profiles

* **Profile stays gw-server's concept** (p0…pN, URL segments, `--kv-cache-profiles`).
* The engine-facing parameter is `slot: u8`, **valid 0…=9**, and `slot = profile index`.
* **10 slots means 10 saved states on the one live `id_slot 0`** (S=1, D71 untouched) — *not*
  `--parallel 10`. The type allows the latter later without redesign; it is not turned on.

## 4. Cache root, layout, deletion

One root, user-scoped, portable, overridable, **always logged at startup**:

| OS | default |
| --- | --- |
| Linux | `$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server` |
| macOS | `~/Library/Caches/mai-server` |
| Windows | `%LOCALAPPDATA%\mai-server\cache` |

`--kv-cache-root <path>` / `MAI_KV_CACHE_ROOT` override (CLI wins, like every other flag). Startup
logs `INFO using cache_root '<path>' (kv persistence: <on|off>, <cap> GiB, <age> days)` on **every**
run, enabled or not.

Layout — human-readable, so the operator can find things:

```
<cache_root>/llama-cpp/<slot>/<alias>.slot        the engine's state blob
<cache_root>/llama-cpp/<slot>/<alias>.json        the engine's own header (build, ctx, kv, tokens, len)
<cache_root>/strata/<slot>/<alias>.bin            another engine, its own rules
```

Deletion, at startup, inside each engine's directory: **unusable → delete** (alias no longer in the
catalogue — including every rename — unreadable header, different build) · **aged → delete** ·
**over the global cap → delete oldest**. No ceremony: alias-orphans go on the first start.

Consequence accepted: renaming an alias orphans its blob, and switching a slot to another model may
lose it. It is cache.

One **global** cap (today 64 GiB / 6 days), not per engine — per-engine caps multiply. The gateway
holds the numbers; the engine applies them to its own layout:

```rust
fn usage(&self) -> Option<u64>;                 // bytes this engine occupies
async fn enforce(&self, policy: CachePolicy);   // age + global cap, its own directory
```

## 5. The optional-capability port

```rust
/// None = this engine cannot persist a slot at all; gw-server then deletes the blob for
/// (slot, alias) and never recreates it until a capable engine runs that slot+alias.
fn capability(&self) -> SlotCacheCapability;      // None | SaveRestore | SaveOnly
async fn save(&self, slot: u8, path: &Path) -> Result<SavedSlot, EngineError>;
async fn restore(&self, slot: u8, path: &Path) -> Result<RestoredSlot, EngineError>;
```

An engine that supports nothing is a first-class citizen: chat works, persistence is simply absent.
The engine also keeps its own header next to the blob, because llama.cpp blobs carry magic + version
and nothing else — a stale or half-written blob under the right name *will* load, which is the
§25a/F1 defect class. That check is the engine's, not the gateway's.

`stop()` calls `save()` before terminating: persist → SIGTERM → wait → SIGKILL. Gateway SIGTERM calls
`stop()` on whatever runs, then exits. **SIGKILL loses the cache** — nothing can be saved; the only
mitigation possible is tmp + rename during the save itself, so a kill mid-save cannot leave a partial
blob under a valid name.

## 6. Engine implementations, not variations

Trait impls are per **engine**: `LlamaCppBackend`, `StrataBackend`, `DarkStarBackend`. Variations
(`vulkan | rocm`, which exact binary, which env) live **inside** the engine, in its configuration
struct — there is no `LlamaCppRocm123Backend`.

Do **not** write three full engines. Split:

* **engine-agnostic runtime** in `inference-backends`: spawn, supervise, health-wait, reap, the memory
  guard (D59/D62/D64/D68 order), page-cache sweep, one-slot lifecycle. This is where the hard-won
  rules live; three copies would re-learn the device-loss lessons.
* **`EngineSpec` per engine**: `command(config)`, `environment(config)`, readiness probe, argv mapping,
  `capabilities`, optional `/slots` + `/props` hooks.

## 7. Configuration shape

`ModelConfig` becomes the enum (newtype variants wrapping a struct — the shape serde supports with
`#[serde(tag = "kind")]`):

```jsonc
{ "kind": "llama-cpp", "model-path": "...", "executable": "/path/to/llama-server",
  "env": { "GGML_VK_VISIBLE_DEVICES": "0" }, "runtime": { ... } }
```

* `executable` + `env` are optional; absent → the global `--rocm/--vulkan` default (so the current 49
  files keep working unchanged).
* `executable` and `env` **must join `group_key()`** — otherwise two agents on different binaries share
  a process (D75's alias grouping would silently reuse the wrong one).
* The engine's cache identity (build + path) lives in its own header, not in gw-server.
* `LlamaCppRequestDefaults` → **`RequestDefaults`** (OpenAI payload fields, applied where it is today);
  process flags stay engine-internal.
* What crosses the port carries no llama.cpp type: gw-server reads `kind` to pick the registered
  backend and hands back an opaque engine-side identity + capabilities.

## 8. Chat is a llama.cpp thing, and it is leaving

The chat surface is a mixed frontend+backend concept (own backend, own cache handling, own commands).
It is **not** abstracted and it will be removed when the frontend becomes external (open-webui et al.):

* `gw-server/src/application/chat_router.rs` — the `/chat` UI proxy, `/api/v1/chat/completions` (the
  chat route, D44), `/model`, `/stop`, the tracked model, the answer's `model` rewrite (D75).
* `gw-server/src/application/openairouter.rs` — the API surface that survives.
* `gw-server/src/application/completions.rs` — the neutral plumbing both use (forwarding, request
  defaults, the `503` shape). Nothing in `openairouter` depends on `chat_router`.

**Duplicate the backend, not the slot.** Chat keeps its llama.cpp-bound serving path; API routes move
to the neutral port; both must share **one** activation gate and one "what is running" record, or they
would each be free to spawn a process.

## 8b. What deleting the chat surface entails (checklist, so nobody finds it then)

Written down while it is still cheap to see. Deleting `application/chat_router.rs` + its `merge` line in
`main.rs` is only the visible half:

1. `KvSlotState.chat_model_alias` + `chat_lock` (`defaultmodelsservice.rs`) — the tracked model. Only the
   chat route writes it; the API *reads* it as the model-less fallback (D45). Both sides go.
2. `chat_model.json` (D76/P5.6) — the persistence of that tracked alias, plus its "sweep must ignore it"
   test in `kv_cache_store.rs`. Goes with (1); the sweep's file-pattern rule stays.
3. `current_chat_model()` — leaves the `ModelsServiceInPort` trait.
4. **D45 must be re-decided**: today a model-less API request inherits the chat model. Afterwards it must
   resolve to `DEFAULT_LLM` (+ the warn that says so). This is a behaviour change and needs an operator
   decision, not a refactor side effect.
5. `ensure_chat_model_is_served` — the only remaining chat-shaped method on the models service.
6. `/model`-command parsing and the answer's `model` rewrite (D75) — already inside the chat module.
7. `save_current_before_stop` stays: it is also the graceful-shutdown hook (4.1).
8. The two switches already moved (`ChatUiOptions`) disappear with the module.

Already done (so the list is honest about what is left): the chat *routes*, `/model`, `/stop`, the readout,
the local answers and the UI proxy live in `chat_router.rs`; `DEFAULT_CHAT_LLM` no longer exists — it is
`DEFAULT_LLM` (D79) and the chat route falls back to it like any other caller.

## 9. Migration (one commit each, gates in every one)

| step | content |
| --- | --- |
| **A** | `kind` + `executable` + `env` in the config (defaults keep all 49 files valid), both in `group_key()`, `cache_root` (per-OS default + flag/env + always-logged line). Gives per-model binaries today — and makes "the 16 GiB cpu-moe agent cannot run on Vulkan" a config fact instead of a global flag. |
| **B** | Extract `SlotCacheOutPort` (`capability/save/restore/usage/enforce`) and **move** `KvCacheStore`, the manifest, the sweep and `config_key_of` into the llama.cpp engine. The 32 store tests travel with the code; gw-server keeps the gate, the ordering and the numbers. |
| **C** | Rename the ports on the final shape: `LlamaCppControllerOutPort` → `InferenceEngineControllerOutPort`, `LlamaCppProcessState` → `EngineProcessState`, `LlamaCppRunConfig` → `EngineRunConfig` (~165 references, one mechanical commit + doc pass). |
| **D** | A second engine, only when one is wanted. `stable-diffusion-cpp` is the natural first proving ground (`no slot cache`, `has job idle`), because it already is a second engine with a different lifecycle. |

## 10. Open items to decide in step A

1. Does `--kv-cache-profiles` grow to 10, or stay at 4 until someone asks? (slot accepts 0…=9 either way.)
2. The global cap: keep 64 GiB / 6 days, or re-anchor it after the root moves under `$HOME`?
3. Does the API route keep `/{profile}/api/v1/...`, or does the profile move into a header? (No reason
   to change it now; recorded so it is a decision, not an accident.)