## 0. Terms (fix these before arguing about them)

Used inconsistently in previous sessions; from here on they mean exactly this.

> **Renamed 2026-11-19 (operator, decision B):** what used to be called an **agent** is now a
> **profile**, and what used to be called a KV **profile** (`p0…p9`) is now a **slot**. One word per
> concept: *profile* = how to serve one model, *slot* = the KV identity, *model id* = what a client
> names. Half one (`agent` → `profile`) has landed; half two (`Profile` → `Slot`) is the next commit.

| term | is | is **not** |
| --- | --- | --- |
| **profile** | one catalogue entry — one JSON file, one `Profile`: a **fixed process configuration** (the `model` identity + `runtime` + `request-defaults` + `capabilities` + `backend`), reachable by exactly one **primary name** (the `profile` field, the routing key) and its **aliases**. One profile = one process group (D73). | a model file (several profiles may sit on the same GGUF with different `runtime` — mlock vs cpu-moe, 65 k vs 262 k), an engine (a profile *names* one), a profile/slot (orthogonal), a request |
| **alias** | an additional **name** of a profile (`aliases[]`). Same process as its profile, may differ only in `request-defaults` (D75). | a second process, a model switch |
| **model** | the weights: a GGUF shard set, optionally with `mmproj` and/or a draft head. Several profiles can share one. | a profile |
| **engine** (≡ **backend kind**) | the inference implementation that runs as a process and speaks OpenAI HTTP: `llama-cpp` today, `strata`/`darkstar` in theory. Selected by `backend.kind`. | a build or a graphics API |
| **role** | which of the two engine instances: **completions** (slot-bearing) or **embeddings** (alias only, one process for all profiles). | a kind — both roles use the same kind today |
| **executable** | one concrete binary of an engine kind, e.g. `build-rocm/bin/llama-server`. Lives inside the kind's config. | a graphics-backend enum; the *path* is the only thing that says vulkan or rocm |
| **profile** / **slot** | the same thing seen from two sides: `p0…p9` (KV identity, gw-server's) and `slot-0…slot-9` (the engine-facing number). The chat profile has no URL (D43). | an engine slot in the llama.cpp sense — `--parallel` stays 1 (D71) |
| **route** | an HTTP surface: the chat route (llama.cpp-shaped, leaving), the API routes (long-term), the SD route (long-term, separate). | a service or an engine |
| **job** | one unit of work a process performs on demand — today only the SD render (`sd-cli`). | a supervised process |

**Consequence for "per profile" decisions**: a setting that varies *per process configuration* is per
profile (e.g. `executable`, `env`, `runtime`); a setting that is the same for the whole deployment is
deployment configuration (env vars, `cache_root`, ports).

# Backend abstraction + KV-cache ownership — agreed design (2026-11-19)

Status: **design agreed with the operator, nothing implemented except the chat-surface split**
(`chat_router.rs`, commit "application: the chat surface lives in its own module"). Steps A-D below are
the plan; each is its own commit with gates.

---

## 1. The split of responsibility (the whole design in one picture)

```
gw-server (higher abstraction)                    inference engine (per backend kind)
  profile        p0…p9 (fixed ten, no flag)       which file to restore for (slot, alias)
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

* **Profile stays gw-server's concept** (p0…pN, URL segments). **There is no `--kv-cache-profiles`
  any more** (operator decision §9b-7): the table is fixed at **ten** entries and all of them route.
  `slot = profile index`, `0…=9`. This also retires D43's "the flag counts table entries, entry 0 has no
  URL" footnote — with a fixed table there is nothing left to count. The `run_*.sh` launchers lose the
  flag; `README`/`AGENTS.md` lose the sentence about it.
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

> **Reality check, 2026-11-20 (A3 landed, B1 partially).** The *root* is implemented exactly as above
> (`--kv-cache-root` / `MAI_KV_CACHE_ROOT`, per-OS default, always logged). The per-slot
> subdirectory is **not**, and cannot be as drawn: `--slot-save-path` is fixed when the child is
> spawned, while one process serves every slot of a kind (a slot switch saves + restores **without**
> a restart, D75/§9), so the child writes into one directory for the whole run. The store therefore
> stays one flat directory — `<root>/llama-cpp/` — and a blob keeps the name it has always had,
> `p<slot>__<config key>.slot` (with its `.manifest.json` header). A stable *alias* identity on disk
> (what the "alias gone" rule needs) means adding the alias to that name or to the header: a format
> bump for B3, not a directory move.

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

## 6b. Roles: embeddings is the *same* engine with a different role

gw-server runs **two engine instances**: one for completions (the slot-bearing one) and one for
embeddings. They differ in role only — same trait, same implementation today (llama.cpp), and the
difference is already a catalogue fact (`runtime.embeddings: true` on `bge-m3`, `jina-*`,
`qwen3-embedding-*`).

The role decides three things and nothing else:

| | completions | embeddings |
|---|---|---|
target | `slot` + `alias` | `alias` only — **no slot distinction**, one process serves every profile |
slot-cache capability | `SaveRestore` (step B) | **`None`** — today the controller is created with `slot_save_path: None` and that stays |
argv | the profile's `runtime` | the same, plus `--embeddings` |

One port, two targets (so the trait count stays 1 and the difference is in the type, not in a
parallel hierarchy):

```rust
pub trait InferenceEngine: Send + Sync + 'static {
    fn role(&self) -> EngineRole;                       // Completions | Embeddings
    fn capabilities(&self) -> EngineCapabilities;       // slot_cache: None|SaveRestore|SaveOnly, job_idle, …
    async fn start(&self, target: EngineTarget) -> Result<Serving, ActivationError>;
    async fn stop(&self) -> Result<(), ActivationError>;
    async fn current(&self) -> Option<EngineTarget>;
}

pub enum EngineTarget {
    Completion { slot: u8, alias: String },
    Embeddings { alias: String },
}
```

**Pool arbitration stays gw-server's**, because it is about the pool and not about either engine:
starting an LLM stops the embeddings instance first (D65, `stop_embeddings_for_llm`), the SD borrow
stops both (D51/D78), and the memory guard sees what is actually running. Neither engine knows about
the other.

What this deliberately does **not** change: the embeddings port and its client (`LLAMACPP_EMBEDDINGS_PORT`,
`openai_embeddings_service()`), the lazy start + eviction (D65), `--eager-embeddings`, and the fact that
no KV cache is ever written for embeddings. A different embeddings engine would be a second `kind`
behind the same port; nothing in gw-server would move.

Known wart, unchanged by this plan: `get_default_embeddingmodel_alias()` returns the literal `"bge-m3"`.
If we want symmetry with `DEFAULT_LLM` that is its own small change (see §9b-8).

## 6c. Image generation is **not** an engine (operator decision, 2026-11-19)

`stable-diffusion.cpp` is not a managed backend-server process: there is no process we keep alive on a
port, we execute a backend *application* on demand for one **job**. It therefore stays exactly what it is
today — `stablediffusionrouter.rs` + `defaultstablediffusionservice.rs` + the pool borrow (B3/D78) — and
is **out of scope for this abstraction**, on purpose: there is no alternative implementation in sight, and
its lifetime (a render, not a slot) does not fit the engine contract.

It is, however, **meant to stay long-term**, unlike the chat surface. The difference in intent is the
design: chat is a mixed frontend+backend concept that will be replaced by an external frontend; SD is a
backend capability the gateway keeps, and it becomes its own route pair for good.

One consequence of decision 2 (no `--vulkan/--rocm` in gw-server): SD needs its executable from somewhere
else, so it takes a deployment env var (`SD_CLI_EXECUTABLE`, optional `SD_CLI_ENV`) — see step A5. Nothing
else about SD changes.

## 6d. What a profile is *for*, and where the maintenance is (operator, 2026-11-19)

There is **no global "vulkan is better on this box"** — observation says the winner depends on the model
architecture, the context size and the preference (decode rate vs prefill rate). Measured on this machine
alone: the 104 GiB MoE decodes **21.87 t/s on Vulkan vs 15.90 on ROCm**, while the same model's
`cpu-moe` shape **cannot even start on Vulkan** (the 16 GiB MoE cache hits
`Requested buffer size exceeds device buffer size limit`). A single global switch is therefore not just
inconvenient, it is *wrong* for at least one of those two profiles.

So a profile states **what you get**, and its `backend` states **how it is produced**:

> `qwen3.8-27b-q8-ultra-fast` — a name a client asks for. Behind it: this model, at this ctx, tuned for
> this preference, implemented as `llama-cpp` + this executable (or one day a `strata` config).

Two consequences worth writing down:

* **Naming**: a profile name should describe the offer (model, quant, ctx, character), not the
  implementation. `-swift15-gsq-rco-iq3` names a build artefact; `-q8-ultra-fast` names what a client
  gets. Renaming existing profiles is *not* part of this plan — the convention applies to new ones.
* **The maintenance is the mapping**: keeping "which profile works best on which backend kind + config"
  true and measured. That belongs to the profile files (the `backend` block is the answer) and to the
  catalogue README, not to a launcher flag. When a measurement changes the winner, exactly one profile's
  `backend` block changes.

## 7. Configuration shape (operator decision, 2026-11-19)

**Nothing engine-specific may sit next to the discriminator.** Different engines do not merely differ in
argument names — they differ in *concepts*, so the only shared field is the tag that selects the variant
struct. Adjacently tagged serde, i.e. `kind` and the engine's own object are separate keys:

```jsonc
// an LLM profile
{
  "profile": "qwen3.8-27b-q8-ultra-fast",
  "aliases": [ { "name": "qwen3.8-27b-q8-ultra-fast-low", "request-defaults": { "reasoning-effort": "low" } } ],
  "model": { "model-path": "…" },
  "runtime": { "ctx-size": 262144, "load-mode": "mlock", "memory-gib": 25 },
  "backend": {
    "kind": "llama-cpp",
    "config": {                       // <- LlamaCppBackendConfig: everything llama.cpp-shaped
      "executable": "/data0/inference/llama.cpp/build-rocm/bin/llama-server",
      "env": { "GGML_VK_VISIBLE_DEVICES": "0" }
    }
  }
}
```

* `#[serde(tag = "kind", content = "config")] enum BackendConfig { LlamaCpp(LlamaCppBackendConfig), … }`
  — a new engine is a new variant with its own struct, including whatever it wants to call its fields.
  Deliberately **not** internally tagged: that would flatten `kind` next to `executable`, which is exactly
  the coupling the operator rejected.
* `backend` is **required** — no defaulting, at any level (operator, 2026-11-19). A profile *is* a
  binding to a backend kind plus that kind's configuration; a profile without one is a load error that
  names the known kinds. Within a kind, `executable` is likewise **explicit**, like `model-path` and
  `mmproj-path`: the file expected on disk is information the operator reads. A kind *may* offer an
  internal fallback (llama.cpp does), but no profile relies on it.
* `executable` and `env` live **inside** `LlamaCppBackendConfig`, because they differ per configuration of
  the *same* engine kind (two profiles, two builds).
* `LlamaCppBackendConfig` and its `env` **must** join `group_key()` — otherwise two profiles on different
  binaries share a process (D75's alias grouping would silently reuse the wrong one).
* `LlamaCppRequestDefaults` → **`RequestDefaults`** (OpenAI payload fields, applied where it is today);
  process flags stay engine-internal.
* What crosses the port carries no engine type: gw-server reads `kind` to pick the registered backend and
  hands back an opaque engine-side identity + capabilities.

**There is no `--vulkan` / `--rocm` in gw-server any more (operator decision).** The graphics backend is a
property of the *binary*, not a concept the server knows: a profile's `executable` says which build it
runs, and where the whole deployment needs a default that is a path (env var), never an enum. Likewise
`AcceleratorBackend::environment_args()` disappears — `GGML_VK_VISIBLE_DEVICES` / `RADV_PERFTEST` are
ordinary environment and belong in the launcher script (or a profile's `env`).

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

## 8c. Upgrading the engine without getting worse (operator question, 2026-11-19)

Today's state, honestly: **build identity is recorded only where correctness needs it** — every KV blob's
manifest carries `llama_build`, so a blob from another build is *refused* (never silently restored). The
*performance* history is not keyed by build: `archive/evidence/*.csv` have no build column and the KB names
one build in a preamble. So "did the new llama.cpp get slower for this profile?" is not answerable
mechanically yet.

What makes it answerable, cheap, and enabled by A1 (`executable` per profile):

1. **A bench ledger** — `archive/evidence/bench.csv`, one row per
   `date, build, executable, profile, arm, decode_prose, decode_structured, prefill_tps, note`.
   Seeded 2026-11-19 with six `dd6b945be` rows (the Flash-Next profile on ROCm/Vulkan, with and without
   speculation, plus the cpu-moe arm), so an upgrade has a baseline to diff against.
2. **A bench runner** — fixed prompt set (temperature 0, fixed `n_predict`, `ignore_eos`,
   `cache_prompt: false`), started through the *captured production argv* (the pattern `tools/probes/p33-coldbox.py`
   already uses), taking an explicit `--executable` override so a **new build can be measured before a
   single profile is changed**. Appends rows; `--baseline bench.csv` prints deltas and flags regressions.
3. **Two build trees side by side** — `build-vulkan` / `build-rocm` stay as they are, the new commit goes to
   `build-vulkan-next` / `build-rocm-next`. Both versions then exist on disk, which is exactly what A1's
   per-profile executable allows (and A2's `group_key` keeps them two distinct process identities, so a
   bench cannot accidentally reuse a stale process from the other build).
4. **`expected-build` (optional, in `LlamaCppBackendConfig`)** — the loader runs `<executable> --version`
   once (the same `llama_build_identity` probe the KV manifest uses) and compares. That turns "this profile
   was measured with build X" into a check instead of a comment: a profile cannot silently run a different
   binary than the one it was tuned on. Recommended shape: **warn** by default, not refuse — the bench is
   the gate, and a hard refusal would block exactly the upgrade you want to try.
5. **The swap routine** — bench the new binaries → compare → if not worse, `apply_profile_configs.py
   --executable` stamps the profiles (one reviewable diff) → rebuild. KV blobs from the old build are
   refused by the manifest, so the first requests re-prefill: expected, not a fault.

Regression thresholds worth agreeing on: **> 5 % decode on any benched profile = do not swap** (and record
the row anyway, so the ledger shows the loss); anything faster becomes the new baseline. Prefill is recorded
but not gated — it varies more and matters less for the slot-switch workload.

## 8d. Versioned build trees — the plan (operator question, 2026-11-19)

**What the artefacts actually are.** `build-{vulkan,rocm}/bin/llama-server` is a **17 KB stub**; the code is
in `libllama-server-impl.so` (7.9 MB) plus 29 shared libs beside it (`libggml-vulkan.so` 31.9 MB /
`libggml-hip.so` 84 MB). Both trees are built with `BUILD_SHARED_LIBS=ON`, and **`RUNPATH` is the absolute
build directory**, baked in at link time:

```
build-vulkan/bin/llama-server  NEEDED libllama-server-impl.so
                               RUNPATH /data0/inference/llama.cpp/build-vulkan/bin:
```

So **copying the binary is not "keeping a build"** — it would silently load the libs that sit at the
*original* path, i.e. whatever was last built there. The unit to keep and to pin is a **directory**.

| tree | size |
| --- | --- |
| `build-vulkan/bin` | 74 MB |
| `build-rocm/bin` | 126 MB |

Disk is not a constraint (557 GB free), so the rule is: **one tree per upstream commit, never rebuilt in
place, never renamed**.

### Naming and retention

```
/data0/inference/llama.cpp/build-vulkan-<sha10>/     e.g. build-vulkan-dd6b945be/
/data0/inference/llama.cpp/build-rocm-<sha10>/
```
`builds.csv` (next to `bench.csv`) records one row per tree: `date,sha,backend,path,llama_version,libs,bytes`.
Retention: the pinned pair plus up to two newer per backend; `prune` deletes unpinned trees older than 30
days. The two trees that exist today stay where they are (`build-vulkan`, `build-rocm`) — their binaries
carry those paths in `RUNPATH`, and they are the current pin; `builds.csv` records that they are `dd6b945be`.

### The build scripts (built 2026-11-19: `tools/llama-build/` + the checkout copies)

The tooling exists now: `build_vulkan_versioned.sh`, `build_rocm_versioned.sh`, `deps_vulkan.sh`
(tracked in `tools/llama-build/`, working copies next to the checkout; upstream's `build_*.sh` are
untouched on purpose). Measured while writing them: `VULKAN_AMD_COMPAT` and
`GGML_HIP_ROCWMMA_FATTN` **no longer exist upstream** (they linger only in the old generated
`ggml-config.cmake`) and are dropped; `HIP_LAUNCH_BLOCKING=1` is dropped from the build (debug
switch); `BUILD_SHARED_LIBS` is passed explicitly because upstream now defaults it **ON** on Linux.
Each script: idempotent (target exists → exit 0), builds from a detached `git worktree`, configures
into the final `<tree>-<sha10>` name, builds, then runs the `ldd` self-containment guard and appends
a `builds.csv` row. The measuring side is `bench_profiles.py` (examination repo): it reuses a
**captured production argv** and only swaps the binary, so a new build is measured while every
profile still points at the old one, and `--gate` fails on more than 5 % decode loss.

### The original plan text (kept for the reasoning)

Signature: `./build_vulkan.sh [ref]` (default `HEAD`), output `build-vulkan-<sha10>`.

1. resolve `ref` → `sha10`; if the target dir exists → exit 0 (idempotent, never `rm -rf` a good tree);
2. `git worktree add --detach /tmp/llama-build-<sha10> <sha>` — the operator's checkout is never touched
   (today's scripts do `git pull` + `rm -rf ./build-*`, which is exactly what loses a good tree);
3. configure into the **final** directory (so `RUNPATH` is stable), same flags as today:
   * Vulkan: `-DGGML_VULKAN=ON -DGGML_AVX512=ON -DGGML_NATIVE=ON -DVULKAN_AMD_COMPAT=ON -DCMAKE_BUILD_TYPE=Release`
   * ROCm: `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=ON -DGGML_AVX512=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`
     (`HIP_LAUNCH_BLOCKING=1` in today's script is a *debug* switch that serialises kernels; it only affects
     the cmake invocation, but drop it — it has no business in a build that produces speed numbers.)
4. build `-j16`;
5. **guard** — no llama/ggml/mtmd lib may resolve outside the tree:
   ```bash
   ldd bin/llama-server | awk '$3 ~ /lib(llama|ggml|mtmd)/ {print $3}' |
     while read -r lib; do case "$lib" in "$PWD"/*) ;; *) echo "FATAL: $lib is outside $PWD"; exit 1;; esac; done
   ```
6. record the identity (`bin/llama-server --version` → the same string the KV manifest hashes) + append the
   `builds.csv` row;
7. `git worktree remove`.

`sudo apt …` moves out of the build script into a separate `deps_vulkan.sh` that is run by hand and rarely —
a build script must not need root, and the driver stack is not rebuilt per commit.

### Pin, measure, swap (the upgrade runbook)

1. `git fetch` in `/data0/inference/llama.cpp`; note the target sha.
2. `./build_vulkan.sh <sha>` and `./build_rocm.sh <sha>` → two new trees, `ldd` guard green, two `builds.csv` rows.
3. **Bench against the new trees without touching a single profile** (`bench.py --executable build-*/bin/llama-server`)
   → rows in `bench.csv`. This is what A1's per-profile `executable` bought: measuring a build no longer
   requires changing the catalogue.
4. Compare with the previous rows for the same `(profile, arm)`: **gate = no > 5 % decode loss**; prefill is
   recorded, not gated.
5. Pass → `apply_profile_configs.py --executable <new path>` (one reviewable diff) + bump `expected-build`;
   restart. Old KV blobs are refused by build identity, so the first requests re-prefill — expected.
6. Fail → profiles untouched; the trees stay for retest; the ledger keeps the loss so no one has to
   rediscover it.

`stable-diffusion.cpp` gets the same treatment (its `build_*/bin/sd-cli` has the same shape); its reference
number is the 1024² `zimageturbo` render measured at **96 s** on 2026-11-17.

## 9. Implementation plan (one commit per numbered step, gates in every one)

**State 2026-11-19 (end of session): A0 DONE (`09948e5`), A5 DONE (`SD_CLI_EXECUTABLE`), and the vocabulary rename DONE
(`4f12fce` agent→profile, `18924b7` Profile→Slot). Next: A5, then A1, A2, A3, B1, B2, B3, C.**
Gate numbers after A0: **161 + 13 + 43 + 24 (+1 ignored) + 13** (the lib count fell by one because
two slot tests were merged into `all_ten_slots_are_defined_and_every_one_routes`), `cargo fmt --all
--check` empty. A0 is verified live: no `--kv-cache-profiles` anywhere, startup line
`slots=10 table entries (fixed), routed: slot-1, … slot-9`, `/slot-1|5|9` → 200, `/slot-10` and
`/default` → 404.

Read §9b (decisions) first — four of the steps below change shape depending on those answers.
Each step names the *real* touchpoints (verified 2026-11-19 by reading them), its tests, and its
acceptance. A step is done when its acceptance holds and the gate set is green.

### A0 — ten slots, no flag (first, its own commit)

Operator decision: first, because it is the only step that changes user-visible routing
(`slot-3…slot-9` start to route) and it is independent of all backend work.

* `gw-server/src/domain/profile.rs`: append `p4…p9` / `slot-4…slot-9` to `PROFILES`; **delete
  `DEFAULT_ENABLED_PROFILES`, the `--kv-cache-profiles` / `KV_CACHE_PROFILES` plumbing and
  `Profile::enabled(n)`** — all ten entries exist and all route (`Profile::has_url_segment` still
  distinguishes the chat profile, which has no URL).
* Same commit: the five `run_*.sh` launchers drop the flag, `README.md` + `AGENTS.md` drop the sentence
  about "the flag counts table entries", `docs/kv-cache-slots.md` §4-5 records the simplification.
* Tests: the table has ten entries with unique url names and file stems; `slot-9` **routes**; `default`
  and an unknown name still 404 with their distinct log lines (D46's three classes collapse to two).
* Note: more routable surface means more KV files, which the age/cap policy bounds (§4).


### A1 — config: a required `backend` block (`kind`, `executable`, `env`)

* `staticmodelconfig/src/model/profile.rs`
  * new `BackendSection { kind: String (default "llama-cpp"), executable: Option<PathBuf>,
    env: BTreeMap<String,String> }`, `#[serde(default)] pub backend: BackendSection` on
    `Profile` (siblings: `profile`, `aliases`, `model`, `runtime`, `capabilities`, `backend`);
  * validation in the loader: `kind` must be known (an unknown `kind` is a load **error**, never a
    silent fallback), `executable` must exist and is `fs::canonicalize`d (D41's precedent), `env`
    keys must be UPPER_SNAKE;
  * exposed through `LoadedAgent` so a caller can see `kind`/`executable`.
* Catalogue tooling is unaffected — verified: `audit_agent_configs.py`, `apply_agent_configs.py`,
  `fold_alias_configs.py` read only `profile`, `model.{model-path,mmproj-path}` and `runtime.*`.
* Tests: an old file (no `backend`) still parses as `llama-cpp`; unknown `kind` fails loudly; a
  missing `executable` fails loudly; `env` round-trips; two files that differ only in `backend`
  do not collide in `load_profiles`.

### A2 — the run carries its own binary and environment

* `inference-backends/src/llamacpp/llamacppconfig.rs`: `LlamaCppRunConfig` gains
  `executable: String`; **`group_key()` gains `executable` + the sorted env** (otherwise D75's alias
  grouping silently reuses the wrong binary).
* `inference-backends/src/llamacpp/mod.rs`: `run_backend_process` uses `run_config.executable`
  instead of `self.llama_cpp_command`; `is_rocm_backend` / `rocm_hang_shape` (D64/D60) keep taking the
  effective command — they already do, so the policy follows the profile automatically.
* `gw-server/src/main.rs`: `LlamaCppControllerAdapter::create_adapter` keeps the *default* command;
  the per-run value comes from the profile. **Three per-executable ripple sites**:
  `reap_orphaned_backends(command, ports)` → a set of commands (catalogue ∪ default);
  `llama_build_identity(command, execdir)` → resolved and cached per executable;
  `run_kv_cache_sweep(…, command, execdir)` → sweeps each build.
* Tests: `group_key` differs when only `executable` differs (and when only `env` differs); the spawn
  of a run uses the run's executable; env merge order documented and asserted (see §9b-2).

### A3 — `cache_root` (user-scoped, always logged)

* `gw-server/src/main.rs`: replace `default_kv_cache_location()` (today `<dir of exe>/persisted_kv_caches`)
  with a per-OS resolver + `--kv-cache-root` / `MAI_KV_CACHE_ROOT`
  (precedence: CLI > env > OS default). Keep `--kv-cache-persistence-location none`.
* New line on **every** start, before the policy line:
  `INFO using cache_root '<path>' (kv persistence: <on|off>, <cap> GiB, <age> days)`.
* Totally ordered cache policy: delete unusable (alias not in the catalogue, unreadable header, other
  build/kind) → aged → over the **one global** cap (oldest first).
* Tests: the resolver is a pure function over injected env (`/a -> /a/mai-server`, macOS, Windows);
  `none` disables it; the log line appears in both states (enabled/disabled).
* Docs: README flags table, `docs/kv-cache-slots.md` §10.

### A5 — SD takes its executable from deployment configuration

* `gw-server/src/main.rs:882`: `STABLEDIFFUSIONCPP_EXEDIR` + `AcceleratorBackend::stablediffusioncpp_command()`
  → `SD_CLI_EXECUTABLE` (env, full path; `SD_CLI_ENV` optional). A missing value disables the SD route with
  a clear log line instead of guessing a build directory.
* No port, no engine trait, no slot: SD keeps `process_prompt`/`abort_all`/`await_job_idle` as they are
  (§6c). This step exists only so decision 2 can delete `AcceleratorBackend`.
* Tests: the env var is honoured; missing → SD route answers 503 with a reason, everything else unaffected.

### B1 — `SlotCacheOutPort`, and the store moves into the engine

* New port: `capability() -> None|SaveRestore|SaveOnly`, `save(slot, path)`, `restore(slot, path)`,
  `usage() -> Option<u64>`, `enforce(CachePolicy)`.
* `gw-server/src/infrastructure/kv_cache_store.rs` + `gw-server/src/domain/model/kvcache.rs` move into
  `inference-backends/src/llamacpp/slotcache/` — the store tests travel with the code (**measured
  2026-11-20: 49**, not 32), and the
  manifest's `llama_build` becomes the *engine's* header, not the gateway's.
* Acceptance: `rg` over `gw-server/src` finds no `*.slot`, no `manifest.json`, no `config_key_of`;
  the port is proven by the engine's own tests plus one gateway test with a fake engine that reports
  `capability: None` (persistence simply absent, nothing deleted that it owns).

### B2 — `start(target)` / `stop()` replace the case table (both roles)

* `gw-server/src/domain/service/defaultmodelsservice.rs`: `ensure_requested_languagemodel_is_served`
  collapses to *is the engine running `(slot, alias)`? no → `stop()`, then
  `start(EngineTarget::Completion { slot, alias })`*.
  Deleted from `KvSlotState`: `last_known_cfg`, `dirty`, `last_n_prompt_tokens`
  (`current_profile` becomes `engine.current_slot()`).
* `/stop` and the graceful-shutdown hook both call `engine.stop()` (§9b-4 decides whether the gateway
  can still ask for a save).
* **Embeddings**: `ensure_requested_embeddingmodel_is_served(alias, cancel)` becomes
  `embeddings_engine.start(EngineTarget::Embeddings { alias })` — the slot is not in the type, so "no
  slot distinction" cannot be forgotten. `stop_embeddings_for_llm` (D65) stays exactly where it is: in
  gw-server, before an LLM start.
* Tests: "an embeddings request starts by alias only and never touches a slot"; "an LLM start stops the
  embeddings engine first (D65)"; "a switch is stop-then-start in that order"; "same `(slot, alias)` issues no call"; "a
  `capability: None` engine never touches the cache"; the D42/3.5 ordering tests are rewritten to the
  engine contract, not deleted.
* **Live acceptance** (the step is not done without it): the §19c scenario — profile-only switch saves
  and returns with `kv-restore: restored N tokens`, re-prefilling only the delta.

### B3 — policy plumbing

* The **embeddings instance is constructed with `slot_cache: None`** (today: `slot_save_path: None`), so
  the policy never applies to it.
* `CachePolicy { root, max_bytes, max_age_days, min_tokens }` handed to the engine at construction;
  the engine enforces it on start (unknown alias, age, cap) and reports `usage()`.
* Tests: unknown alias deleted; aged file deleted; over-cap deletes the oldest; a file written for a
  different `kind` is deleted (the "cannot be used" rule, §4).

### C1 — get llama.cpp **types** out of the port signatures (not a rename: a decoupling)

Measured 2026-11-20 in `gw-server`: **239 references** to five llama.cpp-named types —
`LlamaCppProcessState` 117 · `LlamaCppConfigArgs` 43 · `LlamaCppRunConfig` 26 ·
`LlamaCppRequestDefaults` 13 · `LlamaCppControllerOutPort` 14 — and the worst of them is *inside a
trait*:

```rust
async fn get_model_configuration(&self, alias: &str) -> Result<Arc<LlamaCppConfigArgs>, ()>;   // ports/mod.rs:250
async fn get_llamacpp_state(&self) -> LlamaCppProcessState;                                    // ports/mod.rs:55
```

A non-llama.cpp engine cannot implement that, so the port is generic in name only. The fix is a value
type the gateway can hold **without knowing the engine**:

```rust
/// What one activation runs: produced by the engine's own config, opaque to the gateway.
pub trait EngineLaunch: Send + Sync + 'static {
    fn kind(&self) -> &'static str;                  // "llama-cpp" - logs and diagnostics
    fn alias(&self) -> &str;                         // the model id being served
    fn group_key(&self) -> String;                   // D75 identity (argv + env + executable)
    fn config_key(&self) -> String;                  // KV identity - today `config_key_of`
    fn executable(&self) -> Option<&str>;
    fn effective_ctx(&self) -> Option<u64>;          // the alias suffix clamp
}
pub enum EngineState { Stopped, Starting(Arc<dyn EngineLaunch>), Running(Arc<dyn EngineLaunch>) }
```

* `LlamaCppConfigArgs` implements `EngineLaunch` **inside `inference-backends`**, where it belongs.
* The port becomes
  `start(Arc<dyn EngineLaunch>) -> EngineState`, `state() -> EngineState`, `read_refusal() ->
  Option<(Arc<dyn EngineLaunch>, String, bool)>`, and `ModelLoaderOutPort::get_model_configuration`
  returns `Arc<dyn EngineLaunch>` — the *loader* keeps the `kind` dispatch, so it is the only gateway
  place that mentions an engine by name.
* `LlamaCppProcessState` → `EngineState`, `LlamaCppRunConfig` → `EngineRunConfig` (its
  `args_handle: Arc<dyn EngineLaunch>` + parallel/threads/env), `LlamaCppRequestDefaults` →
  `RequestDefaults` (already the neutral type in `staticmodelconfig`).
* `config_key()` moving onto `EngineLaunch` is the same move B1 makes for the store — so C1 depends on
  **B1** landing first (otherwise the gateway still needs the fields to hash).

### C2 — rename what is left (mechanical)

`LlamaCppControllerOutPort` → `InferenceEngineControllerOutPort` · `KvSlotClient` stays (it is the
llama.cpp `/slots` adapter) but the *port* is `SlotCacheOutPort` (B1) · the `LlamaCpp*` types remain,
correctly, inside `inference-backends::llamacpp`. `rg 'LlamaCpp' gw-server/src` is the acceptance
criterion: **only** `inference-backends` may match, plus the loader's `kind` match arm.

### C3 — the acceptance test that proves the leak is gone

A **fake engine** (test-only, `kind: "fake"`, no process, `EngineState` only) registered through the
same loader path must serve a completion through the API routes. If any gateway type still needs a
llama.cpp field to do its job, that test cannot be written — which is exactly the signal we want.

### D — a second engine (only when one is wanted)

See §9b-6. The port is proven by fake engines in tests; wiring a *real* second engine (Strata,
darkstar, …) is a separate decision with its own design (capabilities, argv mapping, cache identity).

## 9b. Decisions (answered 2026-11-19)

| # | decision |
|---|---|
| 1 | **Nothing engine-specific next to the discriminator.** `backend = { kind, config }`; `executable`/`env` live inside `LlamaCppBackendConfig`. Engines may differ in concepts, not just names, so the variant payload is the engine's own struct. |
| 2 | **No `--vulkan`/`--rocm` in gw-server.** The graphics backend is a property of the binary: a profile names its `executable`; a deployment-level default is a *path*, never an enum. `AcceleratorBackend::environment_args()` goes too — those env vars belong to the launcher or a profile's `env`. |
| 3 | Ten slots (now fixed, see 7). |
| 4 | `stop()` always persists when capable; the gateway never asks. `save_current_before_stop` leaves the port. |
| 5 | No `$HOME` (systemd/container) → persistence off for the run, with a warn. |
| 6 | Only llama.cpp for now; another engine is a later variant of the same port. |
| 7 | **No `--kv-cache-profiles` at all.** The table is fixed at ten and all ten route. |
| 8 | **`DEFAULT_EMBEDDINGS`** (const + env) replaces the hardcoded `"bge-m3"`, symmetric with `DEFAULT_LLM`. |

| 9 | **No default engine, no default executable.** `backend` (kind + that kind's config) is required per profile; `executable` is explicit, validated at load and canonicalized, like `model-path`. A kind may keep an internal fallback; no profile depends on it. Deployment env vars for executables are cancelled. |
| 10 | The launcher keeps only *environment* (`GGML_VK_VISIBLE_DEVICES`, `RADV_PERFTEST`); the executable comes from each profile. `--vulkan`/`--rocm` disappear entirely. |
| 11 | **Image generation is not an engine** and is out of scope (§6c): on-demand *job*, no supervised process, no alternative in sight. It keeps its route+service pair **long-term** (unlike chat), and only gains `SD_CLI_EXECUTABLE` (step A5) so decision 2 can delete `AcceleratorBackend`. |
| 12 | **Ten slots land first, as their own commit** (step A0). |

### Still open

One item: **a bad `executable` path** — skip that profile with a warning (recommended, matches how a
missing `model-path` is treated today) or hard-fail the whole load (a profile that cannot start is a
broken deployment, but one typo would then take every model down)?
