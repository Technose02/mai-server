# mai-server

A single-user gateway for local inference. It owns the inference child processes
(`llama-server`, later `sd-cli`), exposes an OpenAI-compatible HTTP API, and serves a chat UI
under `/chat`.

It is built for one machine, one operator, one request at a time — and specifically for a
**unified-memory APU**, where "VRAM" and system RAM are the same pool.

> **Branch:** `continue-with-local-flash-next`. This is not `main`. It carries the measured
> rework of how llama.cpp is configured and driven. See [`docs/PLAN.md`](docs/PLAN.md) for
> what is done, what is next, and what is deliberately out of scope.

---

## Why the machine shape drives the design

On a unified-memory APU (e.g. Ryzen AI MAX+ 395 / Radeon 8060S, `gfx1151`, 124.9 GiB) there is
no separate VRAM. The model, the KV cache, the prompt cache, the desktop and the compiler all
draw from one budget, and a GPU-resident buffer is not reclaimable by the kernel.

Four consequences run through the whole codebase:

| consequence | where it shows up |
| --- | --- |
| Weights are 12–94 GB, so **exactly one language model is resident** | one `llama-server` process, switching = stop + start |
| `--ctx-size` sizes the KV cache **at process start** | context is part of the process identity, never a request parameter |
| `--load-mode mlock` is the safe default; `mmap` is opt-in | `mmap` stalls on the ROCm path while copying a 93.7 GB mapping into device buffers; `mlock` loads it in ~73 s |
| Loading a 94 GB model takes minutes | **no wall-clock timeouts** on loading; progress is logged instead |

---

## Crates

| crate | owns |
| --- | --- |
| `staticmodelconfig` | profile configuration files, GGUF metadata, the models payload. No processes, no HTTP. |
| `inference-backends` | how a backend is turned into a child process: argv, env, readiness, the process identity (`group_key`) — and, since B1, its **slot cache** (`llamacpp::slotcache`: the blob store, its header, the `/slots` client and the save/restore protocol) |
| `managed-process` | the generic "one child process behind a state machine" helper (start/stop/restart, cancel channel) |
| `gw-server` | the HTTP surface, routing, and the policy for which model is served when |

Dependency direction is strictly `gw-server → {inference-backends, staticmodelconfig, managed-process}`
and `inference-backends → managed-process`. `staticmodelconfig` depends only on
`inference-backends` for the shared value types (`ContextSize`, `LoadMode`, `OnOffAutoValue`).

## Request flow

```
client
  │  POST /chat/v1/chat/completions            (chat UI, frozen API)
  │  POST /api/v1/chat/completions             (OpenAI-compatible API, frozen)
  │  POST /{slot}/api/v1/chat/completions   (same API, scoped to a KV slot)
  ▼
gw-server::application::openairouter
  ├─ resolve slot ................... `/{slot}/…` → Slot, unknown → 404
  ├─ normalize payload ................. inject `model` when missing, drop `max_tokens:-1`
  ├─ resolve target .................... `/model …` command > payload `model`   (P5: splits by route
  │                                   class — see "The two route classes" below)
  ├─ apply request defaults ............ sampling / chat_template_kwargs / reasoning_effort
  ├─ ensure the target is served ....... DefaultModelsService (see below)
  └─ forward ........................... infrastructure::localllamacppclient
                                          ▼
                                        llama-server (one process)
```

`DefaultModelsService` is the only place that decides to start or stop a backend. It waits
until the running process **configuration** equals the requested one — not until the *name*
matches, because several names can share one process.

---

## Configuration: one file per profile

Files live in `staticmodelconfig/static_config_files/*.json`. The path is compiled in
(`env!("CARGO_MANIFEST_DIR")`), so **binary and configs must ship from the same tree**.
`staticmodelconfig/static_config_files/archived/` is the operator's off-catalogue shelf: any file
under an `archived/` component is ignored — never loaded, never analyzed, never used by the
llama.cpp-update skill. To take a profile out of service, move its file there (or delete it),
not leave it in the catalogue.

```jsonc
{
  "profile": "qwen3.8-flash-next-thinking-iq4-xs-cq8",   // routing key, also the KV cache name
  "model":  { "model-path": "…-00001-of-00003.gguf", "mmproj-path": "…mmproj-BF16.gguf" },
  "runtime": {
    "ctx-size": 262144,                 // upper bound for this profile
    "n-gpu-layers": 99, "load-mode": "mmap", "flash-attn": "on",
    "batch-size": 2048, "ubatch-size": 512,
    "cache-type-k": "q8_0", "cache-type-v": "q8_0", "cache-reuse": 256,
    "spec-type": "draft-mtp", "spec-draft-n-max": 3,     // optional
    "jinja": true
  },
  "request-defaults": {                 // applied per request, never restarts anything
    "temperature": 1.0, "top-k": 20, "top-p": 0.95, "min-p": 0.0,
    "repeat-penalty": 1.0, "presence-penalty": 0.0,
    "chat-template-kwargs": "{\"enable_thinking\":false}", "reasoning-effort": "high"
  },
  "capabilities": ["completion", "multimodal"],          // optional override
  "vocab-type": 2,                                       // optional override
  "listed-variants": ["max", "131072"]                  // which variants /v1/models lists (default: none)
}
```

The three sections have different lifetimes, and that split is the point of the format:

| section | change requires | examples |
| --- | --- | --- |
| `model` | restart (new process, new KV) | weights, projector, draft model, LoRA adapter (`lora-path`, `lora-scale`) |
| `runtime` | restart | `ctx-size`, `n-gpu-layers`, KV types, `spec-*`, batching |
| `request-defaults` | **nothing** | temperature, top-k/top-p/min-p, penalty, template kwargs, reasoning effort |

`capabilities` and `vocab-type` are the only stored metadata. Everything else — `n_params`,
`size`, `n_embd`, `n_vocab`, `n_ctx_train`, `n_layer` — is read from the GGUF header at
startup (`ggufmeta`), so it cannot drift from the weights.

Old flat files (`alias`, `model-path`, `max-ctx-size`, …) are still readable; the loader
converts them in memory. Files whose model or projector is missing are skipped with one log
line and never advertised.

### The context size is carried by the alias

The alias encodes *(model, context size)* — that is what it is for, and it is the only thing a
client sends:

| alias | context | when to use |
| --- | --- | --- |
| `…-iq4-xs` | the profile's configured `ctx-size` | default |
| `…-iq4-xs-max` | 262144 | full window |
| `…-iq4-xs-large` | 131072 | half the KV cache |
| `…-iq4-xs-small` | 32768 | small KV footprint |
| `…-iq4-xs-40960` | 40960 | any custom value |

Rules (`LoadedAgent::ctx_for`): a suffix can ask for **less** than the configured `ctx-size`,
never more; a bare name means the configured maximum; the configured maximum itself is capped
to the model's training context.

### Which variants `/v1/models` lists: `listed-variants`

**Nothing is published unless a name lists it** (D87). Every name a profile answers to — its own name
and each alias — declares the variants the `/v1/models` list advertises, and an absent key means none.
It is **discovery only**: an unlisted variant is still served when a client asks for it by id;
routing, KV state and process identity are untouched.

| value | advertised |
| --- | --- |
| key absent | nothing for that name (the name is absent from the list) |
| `[]` | same as absent — the name is absent from the list |
| `["max"]` | only `<name>-max` |
| `["max", "131072"]` | `<name>-max` and `<name>-131072`, in file order |
| `["bare"]` | only `<name>` (the unsuffixed name itself; can be combined with variants) |

It is per name, not inherited: listing the profile's own name does not publish its aliases, and a
plain-string alias (`"old-name"`) publishes nothing. Entries are hints
(`min`/`tiny`/`small`/`moderate`/`large`/`max`), a
positive number, or `bare` for the unsuffixed name; the advertised id uses the spelling the file wrote
(`131072` stays numeric, it is not re-rendered as `large`). A bad entry is warned about at load and
skipped. Each alias needs the **object form** to carry its own list:

```jsonc
"listed-variants": ["max"],
"aliases": [
  "old-name",                                             // plain string: no list of its own, publishes nothing
  { "name": "no-think", "listed-variants": [] },          // hidden (same as omitting the key)
  { "name": "fast", "listed-variants": ["max", "65536"] }
]
```

Changing the context size restarts the process, because llama.cpp allocates the KV cache at
load. It cannot grow afterwards; a profile fills the window up to its ceiling and stops there
(context shift is off by default in this llama.cpp build).

### What triggers a restart

`LlamaCppConfigArgs::group_key()` is the process identity: model paths, `ctx-size`, GPU layers,
load mode, flash-attn, fit, batching, KV types, cache sizes, speculative decoding, embeddings
and the reasoning *process* flags. Everything the gateway can apply to a request body
(sampling, `chat_template_kwargs`, `reasoning_effort`) is excluded.

Two names that resolve to the same key share one process. Changing `temperature`, or switching
between `…-iq4-xs` and `…-iq4-xs-max` when both mean 262144, costs nothing.

**A lost Vulkan device is a restart, not a permanent failure.** Newer llama.cpp builds turn
`VK_ERROR_DEVICE_LOST` into a failed graph/request and keep the HTTP server alive, so every later
request returns `Compute error` on the dead device. The gateway watches the backend's stderr and
kills the process on `device lost on …` or `Compute error`; the managed state goes `Stopped` and
the next request starts a fresh backend. Separately, the gateway strips
`RADV_PERFTEST=nogttspill` from any inherited or profile-supplied `RADV_PERFTEST` value before
spawn (with a warning), because Mesa's default on APUs needs `gtt_spill` to avoid that device loss.

---

## HTTP surface

The chat UI's API is **frozen**: routes, payloads and alias names must keep working.
Profiles are added beside it, never instead of it.

> **Decided 2026-11-09 (D43-D50, `docs/PLAN.md` §2; design `docs/kv-cache-slots.md` §21).** The
> **routing half** landed in P5.1a/P5.1b (the bare host is the chat route, `/{slot}/chat…` and
> `/default/…` are gone), and so did the **model half**: the tracked chat model + the API routes
> (P5.2, 2026-11-13), `/stop` as "go idle" (P5.3) and the `/model` readout with local replies to
> command-only messages (**P5.4, 2026-11-14**). What is left of the decision is the withdrawal of the
> admin API (P5.5, **landed 2026-11-16**). The target **deliberately** breaks OpenAI conformance on the bare host: there,
> `model` is ignored. The steps landed (P5.1-P5.5); the decisions are D43-D50 in
> `docs/PLAN.md` §2.

| surface | status |
| --- | --- |
| `POST /chat/v1/chat/completions`, `GET /chat/v1/models`, `/chat/{*path}` | unchanged, slot `default` |
| `POST /api/v1/chat/completions`, `/api/v1/embeddings`, `/api/v1/{*path}` | unchanged, slot `default` |
| `GET /v1/models` (chat-ui alias) | unchanged |
| `/model <name>` and `/stop` prompt commands | on the **chat route only** (D48/D50, live since P5.1b/P5.4). `/stop` **saves the current context before stopping** (3.5, design §14), stops **both** backends (D42) and also aborts stable-diffusion work; the embeddings backend restarts lazily on the next embeddings request. `/model <alias>` switches and, when the message is *only* the command, answers with the state instead of paying a generation for an empty prompt. **`/model` with no argument** answers locally, without loading anything: `chat model: <tracked> · serving: <loaded alias or "nothing"> · slot: default · kv: <on\|off>` — the read handle that replaces the withdrawn admin API (D47). Both answers honour `stream: true` (SSE) and arrive as a plain completion otherwise. Not detected: `/model` inside a **multimodal** content array (only string content is scanned) |
| `/{slot}/api/v1/{*path}` | **live** (P1.4): the same routers, scoped to a slot; unknown slot → `404`, no echo of the name. `/chat`, `/api/v1` keep serving `default`. The table is **fixed at ten and every slot routes** (`slot-1`…`slot-9`; the chat slot has no URL, D43) — nothing to enable since 2026-11-19 |
| `/{slot}/chat…` | **removed** (P5.1b, D43) → `404`. One ui document, at `/chat/`; the trailing-slash redirect that used to live here (D49) went with it |
| `/default/…` | **`404`** (P5.1b, D43), no redirect. `default` is the chat slot and is not a URL segment: entry 0 of the table has no url, the chat route is the bare host |
| `/api/v2/…`, `/{slot}/api/v2/…` | `404` **by absence** (P5.1b, D46): no route claims a second version, so the root fallback answers and logs it. An unknown suffix *under* `v1` is still forwarded |
| `POST /api/{n_parallel}/…` | **removed** (never used) |
| `GET/PUT/DELETE /admin/llamacpp/{llm,embedding}` | **removed (P5.5, D47)** — deleted outright, not disabled: the router, its example and the `http/curl.sh` helper that used it are gone, so an old client gets the ordinary `404` (D46). Read side: bare `/model`; write side: `/model <alias>`; the model list stays at `GET /v1/models` |

### The two route classes (decided 2026-11-09; **live** since P5.2/P5.4 — both the url and the model rows)

| | **chat route** | **API route** |
| --- | --- | --- |
| url | `<host>/chat…` and `<host>/api/v1/…` | `<host>/slot-n/api/v1/…` |
| KV slot | `default` (`p0`) — an internal name, **never a URL segment**: `/default/…` is a plain `404`, no redirect | `slot-n` (`p1`…) |
| which model answers | a `/model <alias>` prefix in the last user message, else the **tracked chat model** | the payload's `model`; **no `model` field → the tracked chat model** (logged); a `model` that does not resolve → `503`, never a fallback |
| the payload's `model` | **ignored**, then rewritten to the alias actually served | authoritative |
| changes the tracked chat model | yes — this is the only way (`/model` is not even scanned elsewhere) | never (read-only) |
| `/stop` | yes | no |

Why: a completion request that names no model currently falls back to **whatever the single process
happens to serve**, so a browser chat interleaved with an MCP tool that asks for another model on
`/slot-1/…` silently keeps talking to the tool's model — and, because the same resolved name also
picks the slot's `chat-template-kwargs`/sampling and the `(slot, config key)` the KV dirty flag is
recorded under, it applies the wrong chat template and attributes `p0`'s context to the wrong blob.
After the change **the running process never selects the model**, and the chat's model is the
system-wide default. Consequences to know: `GET …/models` stays open and unfiltered; the chat UI's
model selector becomes cosmetic on the chat route (`/model` is the lever, `/model` bare is the
readout); a machine client that needs a specific model belongs on a slot route; `v1` is the only
defined API version, so `/api/v2/…` answers `404` **because nothing claims it** (never `403`), while
unknown suffixes *under* `v1` keep being forwarded.

**Landed.** P5.1a (2026-11-09): `/chat` → `/chat/` answers **307**, not axum's `Redirect::permanent` —
which is **308 Permanent Redirect**, cacheable by browsers exactly like 301, so a trailing-slash
normalization would otherwise outlive the code that issued it (D49). P5.1b (2026-11-12): the url half
above — `/{slot}/chat…` deleted, `/default/…` and `/api/v2/…` `404`, and the three `404` classes log
distinctly while the client keeps seeing the same bare `404`: no route claims the path (`unmatched
GET /whatever -> 404`), a first segment that is a slot name but does not route — unknown, disabled,
or `default` (`slot segment 'default' does not route … -> 404`), and an unexpected path under a live
`v1` root, which is forwarded with a line that now names the slot (`unexpected POST-request to
/slot-1/api/v1/tokenize`). Nothing is ever echoed into the response (D13).

Each slot has its own persisted KV cache: switching slot restores that slot's context,
switching model keeps one blob per `(slot, model configuration)`. Design:
[`docs/kv-cache-slots.md`](docs/kv-cache-slots.md).

An unknown slot is answered with `404` without touching any process. A request for a model
that cannot be resolved is answered with `503`.

---

## Running

```bash
# the real one: 0.0.0.0, port 8443, HTTPS, api key from .env
./run.sh

# HTTP instead of HTTPS, on the same port — only behind a proxy that terminates TLS itself
PLAIN=1 ./run.sh

# loopback only: 127.0.0.1, port 11434, no TLS, no key needed
./run_local.sh
```

**One launcher, because the profile picks the backend.** The accelerator used to be a startup flag
(`--vulkan` / `--rocm`) applying to every slot in the process, which is why there were two launchers.
Since A1/A2 the binary is a **per-profile** property (`backend.config.executable`) and the gateway
spawns exactly that binary, so one script serves every profile — moving from a ROCm `mlock` profile to
a Vulkan full-GPU one is a **model switch**, not a restart with other flags. `--vulkan`/`--rocm` no
longer exist (passing one only warns). The stamp is per **binary**, and the binaries differ in build too. The **28 active profiles are all
Vulkan**, spread over four builds: **24** on `build-vulkan-eab7ba7ffc` (13604, the tip: flint,
swift15, inkling-ud and flash-next adopted in D100; the three NemoChonk-Nano-95B profiles,
bge-m3, qwen3-embedding-8B, both Inkling-2-Mini variants, the four qwen3.8-27B variants and both
qwen4-35B variants adopted in D101; the six Muse Glimmer profiles in D102 and the embeddinggemma2
embedding profile in D103), **2** on `build-vulkan-0da2b846c5` (13326: byteshaped and
ternary, both slower on 13604), **1** on `build-vulkan-ca09e073df` (13356: gsq-rco, slower on
13604) and **1** on `build-vulkan-d7461c9a3e` (13178) — a build of the **unmerged** upstream
PR #32891 (head
`d7461c9a3e`: renamed to Bienenelfe-1.1 and rebased onto the Kolibri→Bienenelfe rename), which
`kolibri-1.1-q8-cq8` pins because mainline cannot load its architecture yet; it moves to a mainline
build the day that PR merges (D85), and `docs/model-onboarding.md` §6b is the rule for that case.
`-rco` in a name is history, not a backend. The only architecture-driven pin is the kolibri one:
`qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8` moved to mainline 13604 in D101 once the `qwen4` model
class was on the tip (load gate clean, +8.2 % decode vs 12973). Four unreferenced trees
(`08dc1cea9e`, `59b716523f`, `d0a75b311e`, `ee4671584c`) are kept as one-cycle rollback
candidates and move to `/data0/inference/llama.cpp-archive/` next cycle. A tree a profile names is **load-bearing**: deleting one makes that profile fail **when it
is asked to load** (the spawn errors); nothing checks the executable at startup. A further **38 profiles
are archived** (`static_config_files/archived/` — tracked, skipped by the loader). Unreferenced build
trees are book-kept and moved to `/data0/inference/llama.cpp-archive/` (never deleted) rather than
removed.

**Adding a model is a procedure, not a copy-paste.** [`docs/model-onboarding.md`](docs/model-onboarding.md)
is the order things get decided in: read the GGUF header before trusting the filename (a repo can ship
one model in two layouts), check whether the pinned engine knows the architecture, build a versioned
tree when it does not, prove the load on a bounded job, set `memory-gib` from the `MemAvailable` a real
start consumes, and bench both stacks with the profile's own flags at a real context depth.

What stays deployment-wide is **environment**, and both scripts set it: `GGML_VK_VISIBLE_DEVICES=0`
is read by the Vulkan builds and ignored by the ROCm ones (that build has no Vulkan backend), and no
profile sets `env` itself. `RADV_PERFTEST=nogttspill` is deliberately **not** set: Mesa's default
`gtt_spill` lets VRAM-domain allocations fall back to GTT, whereas `nogttspill` leaves them
VRAM-only and the 512 MiB VRAM carveout then returns `-ENOMEM` at command submission under
long-context prefill (`radv/amdgpu: Not enough memory for command submission` -> `device lost on
Vulkan0` -> llama-server `Compute error`).

Both scripts pass `--memfree-reserve-gib 6` (`RESERVE_GIB=8 ./run.sh` on a busy desktop): the
fully-resident 104 GiB slot (`…-cq8-262k`, 18 t/s at ctx 262144) consumes 111 GiB of `MemAvailable`,
so the default 8 GiB reserve refuses it on a normal desktop. Neither script passes a slot flag: the
table is fixed at ten and all of it routes (2026-11-19).

**`run.sh` speaks HTTPS**, because the gateway reads `letsencrypt/<SERVER_DOMAIN>/*.pem` from
`CARGO_MANIFEST_DIR` — i.e. **`gw-server/letsencrypt/…`**, not the repo root — and the router in
front of this machine forwards `https://<domain>:8080` to its **8443**, so the TLS handshake has to
happen here. The directory is gitignored (present on this box; `update-certs.sh` in it refreshes
the pair with certbot) and a missing pair is a startup panic, so `run.sh` preflights it and warns
about an expired certificate before starting. `PLAIN=1 ./run.sh` serves HTTP on 8443 instead, which
is only correct behind a TLS-terminating proxy; over plain HTTP the **model list** is readable
without the key (`/v1/models`, the chat UI's discovery route) while completions and embeddings are
not (401 without a valid bearer token).
Its ctx-65536 sibling (`…-cq8`) consumes 108 (measured 121.2 -> 13.5 GiB available, 2026-11-14) and
holds ~110 resident.
See `../LLAMA_STRIX_HALO_KB.md` §12.2 for every measured number.

The `run_*.sh` scripts write one log file per run to `logs/gateway-<timestamp>.log` (last 5 kept)
and set `LLAMA_SERVER_SLOTS_DEBUG=1` / `LLAMA_SERVER_SLOTS_N_DIFF=40`, so every KV prefix mismatch
is printed at WARN into that file.

The accelerator **is** a per-profile property now (`backend.config.executable` + that kind's env,
step A1/A2) — see `agentic-state/BACKEND_ABSTRACTION_DESIGN.md`. Both builds must come from the same
llama.cpp commit while the KV header records one build identity per executable, because KV caches and
the models payload refer to that build (the startup sweep prints one line per build it found).

### Flags

`-p/--port` (8443 in `run.sh`, 11434 in `run_local.sh`; 8080 is the default when `--no-https` is
given and no port is) ·
`-H/--override-host-ip` · `--no-https` · `-k/--api-key` · `-l/--log-request-info` ·
`--llamacpp-execdir` · `--llamacpp-llm-port` · `--llamacpp-embeddings-port` ·
`--memfree-reserve-gib <N>` (guard headroom above a slot's declared footprint, default 8; 6 in both
launchers) · ~~`--vulkan` / `--rocm`~~ (**gone since A2b** — the profile's `backend.config.executable`
is the only thing naming a build; passing one now only logs a warning) · `--eager-embeddings` (start the embeddings backend at boot; **lazy is the default since
D65** — it loads on the first embeddings request and is stopped again when an LLM request arrives) ·
`--no-default-embedding-startup` (accepted, now a no-op — it is the default) · `--no-chatui-model-ensure` · `--chat-pwa` ·
`--nonstream-json-keepalive` (commit a `200 OK` `application/json` chunked response early for
non-streaming chat completions and emit a JSON whitespace byte every 10 s while activation, prefill or
generation is still running; both `run.sh` and `run_local.sh` pass it; streaming uses its SSE keepalive
and the default is off so `503` refusal semantics stay untouched)

KV-cache policy flags — **P2.1 parsed and logged them, P2.2 gave them a directory, P2.3 gave them
the startup sweep, P2.4 hands the directory to the spawned LLM backend, P3.2c/d made saving and
restoring live, P3.3a/b write and validate the §8 manifest, P3.4 added the post-save budget, 3.5
makes `/stop` save, and 4.1 makes SIGTERM/SIGINT save** (the location is created and locked at startup, the filesystem under it is
reported, every `*.slot` / manifest that cannot be restored is deleted before the first spawn,
the language-model `llama-server` receives `--slot-save-path`, and a slot or model switch
saves and restores the slot's blob — the gateway says so in an `info` line right after the
policy line):

| flag | env | default | meaning |
| --- | --- | --- | --- |
| `--kv-cache-root <PATH>` | `MAI_KV_CACHE_ROOT` | `$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server` (Linux), `~/Library/Caches/mai-server` (macOS), `%LOCALAPPDATA%\mai-server\cache` (Windows) | **A3**: the user-scoped root every cache lives under; the store directory is `<root>/llama-cpp`. Emitted on **every** start as `using cache_root '<path>' (kv persistence: <on\|off>, <cap> GiB, <age> days)`, enabled or not. CLI beats env beats the OS default; a relative path resolves against the **executable's directory**, never the cwd. No derivable root (a container without `HOME`) → warn, persistence off for the run |
| `--kv-cache-persistence-location <PATH\|none>` | `KV_CACHE_PERSISTENCE_LOCATION` | `<cache root>/llama-cpp` | where the blobs live — **created, `flock`-ed, swept at startup (P2.2/P2.3) and passed to the spawned LLM backend as `--slot-save-path` (P2.4)**; `none` disables persistence and touches nothing. An explicit path names the store directory **itself** and wins over `--kv-cache-root` (in either flag order). A relative path resolves against the **executable's directory**, never the cwd. Cannot use it (second instance holds `.lock`, path unwritable) → warn, persistence off **for this run**, gateway starts anyway (D30) |
| `--kv-cache-max-gb <N>` | `KV_CACHE_MAX_GB` | `64` | **live as of 3.4**: the post-save blob budget — the startup line prints the number the filesystem actually allows (`min(N, available − reserve)`, reserve = `max(10 GiB, 2 % of the fs)`), and after every successful save the oldest entries (never the one just written) are evicted until the directory total fits it, one `kv-budget: evicted …` log line each |
| `--kv-cache-max-age-days <N>` | `KV_CACHE_MAX_AGE_DAYS` | `6` | **live as of P2.3**: the startup sweep deletes entries not used for N days — age measured from last use, `max(blob mtime, manifest last_used_at)`; a manifest-less, foreign-build, corrupt or weight-changed blob goes regardless of age |
| `--kv-cache-min-tokens <N>` | `KV_CACHE_MIN_TOKENS` | `2048` | **live as of 3.2c**: contexts shorter than this are never persisted; a save is also skipped when the store filesystem has under 1 GiB free after the reserve (3.4) |
| ~~`--kv-cache-profiles <N>`~~ | ~~`KV_CACHE_PROFILES`~~ | — | **removed 2026-11-19.** The slot table is fixed at ten and every slot routes; the startup line says `slots=10 table entries (fixed), routed: slot-1, … slot-9` |

### Environment

| variable | meaning | default |
| --- | --- | --- |
| `MAI_SERVER_APIKEY` / `MAI_SERVER_NO_APIKEY` | client key (`.env`) | — |
| `LLAMACPP_EXECDIR_LLM` | directory containing the versioned trees `build-vulkan-<sha10>/` / `build-rocm-<sha10>/` | `/data0/inference/llama.cpp` |
| `DEFAULT_LLM` | the default language model (model-less requests; the chat route falls back to it) | `qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8-max` |
| `DEFAULT_EMBEDDINGS` | the default embeddings model (model-less `/api/v1/embeddings`; what `--eager-embeddings` starts) | `embeddinggemma2` |
| `SD_CLI_EXECUTABLE` | full path of the `sd-cli` used by `POST /api/sd/{config}` — **no default, no build guess** (the path is what names vulkan/rocm). Unset/unusable → the route answers `503` with that reason | — |
| `LLAMACPP_LLM_PORT` / `LLAMACPP_EMBEDDINGS_PORT` | backend ports | 11440 / 11441 |
| `LLAMACPP_THREADS` / `LLAMACPP_THREADS_BATCH` | CPU threads for tokenization and host-side ops | physical core count (16 here) |

Backend environment is intentionally minimal: the launchers export only
`GGML_VK_VISIBLE_DEVICES=0` (and `RADV_PERFTEST` stays unset so Mesa's default GTT spill is in
effect); ROCm gets nothing (no `HSA_OVERRIDE_GFX_VERSION`, no `HIP_LAUNCH_BLOCKING`; gfx1151 is
native on ROCm 10.2).
The former `environment_args` helper no longer exists; per-profile `backend.config.env`
is merged over the gateway environment by `defaultmodelsservice.rs`.

---

## Operational behaviour worth knowing

* **Non-streaming JSON keepalive (`--nonstream-json-keepalive`, passed by both launchers)** (D106): a
  non-streaming chat completion commits `200 OK`, `Content-Type: application/json`, chunked, before
  model activation, prefill or generation finishes, and the gateway emits JSON whitespace (` `) every
  10 s until the final JSON body arrives. JSON parsers ignore leading whitespace, so this keeps an
  otherwise silent connection alive through proxies/NATs without changing the payload. Because the
  status is already committed, activation refusals/errors arrive in-band as a JSON `error` object
  instead of a `503`; with the flag off the historical status semantics (D68) are unchanged. The
  background task is aborted if the response body is dropped, so a disconnected client cannot leave
  an orphan generation occupying the single slot.
* **The memory guard is fail-closed and it decides by configuration first** (D58-D67):
  * a profile declares `runtime.memory-gib` = **the `MemAvailable` its start consumes** (not the footprint
    it ends up holding — for a fully resident model those differ by ~5 GiB, D67);
  * the start is refused with a `503` when `memory-gib + reserve > MemAvailable`; `MemFree` is reported
    but never used as the gate (it is dominated by reclaimable cache on this box and refused three
    correct starts, D59);
  * before the check, for slots over ⅓ of RAM, the gateway **drops the page cache of the whole
    catalogue** — the target's files, the projector, and every other model the catalogue names
    (`posix_fadvise DONTNEED`, whole shard sets; D58 + D69). Measured: `MemFree 46.0 -> 107.7 GiB` in
    one sweep after a 27B turn. A file that some process has **mapped** is kept (read from
    `/proc/*/maps`): a second gateway on this box can be serving one of them, and in `cpu-moe`/`mmap`
    those pages are the live weights;
  * **`load-mode: mmap` with the experts on the GPU is refused** — above 60 GiB on Vulkan (device loss,
    D60) and at any size on ROCm (it spins at ctx init, D64); `ALLOW_LARGE_MMAP=1` is the cold-box
    override; `mlock` and `cpu-moe` are the safe modes;
  * a **fully resident** slot may not declare less than its GGUF shard-set size (D62);
  * a refusal is **not a crash** (D68): it is attempted **once** (no retry loop) and the answer is a
    `503` whose JSON body carries the reason (`{"error":{"code":"model_refused",…}}`), so a wrong
    `memory-gib` reads as one sentence instead of a mystery `503`. An unresolvable name stays a bare
    `503` with nothing echoed (D13).
* **Embeddings are a lazy, evicted tenant** (D65): no embeddings backend at boot, lazy load on the first
  `/api/v1/embeddings`, and **every LLM activation stops it before the guard runs** — so an embeddings
  backend is never resident while a prompt is processed. A deliberate stop never restarts it. Cost: ~0.5 s
  reload per embeddings request that follows a chat turn.
* **A ctx alias can only shrink the window** (D62): `…-max`, `…-min`, `…-<digits>` are clamped to the
  slot's configured `ctx-size`, so no alias can ask for a context the configuration does not allow.
* **One language model at a time.** Asking for another slot or model stops the current
  process and starts the next. Two concurrent requests for different models cannot both win;
  the later one wins and the earlier one waits for its turn.
* **Names that differ only in payload defaults share the running process** (D75). Two aliases of one
  slot (`…-thinking` vs `…-low-thinking`, i.e. a different `temperature`/`reasoning-effort`) switch with
  **no reload** — the gateway injects those per request. The answer's `model` names the alias that was
  asked for (non-streaming; a streamed answer carries the process's own `--alias` in its chunks, because
  the SSE body is proxied byte for byte). Names that differ in anything a *process* is built from —
  ctx size, KV types, load mode, `cpu-moe`, draft/projector, `reasoning`/`reasoning-budget` — are
  different processes and do reload.
* **No load timeout.** A 93.7 GB model may need minutes. While waiting, the gateway logs
  `waiting for languagemodel backend '…' for 40s (state: Starting)` every 10 s. It gives up only
  when the name cannot be resolved, the backend died four times in a row for the same target, or the
  backend **refused** the configuration once (D68 — that is not a death, and it is not retried).
* **Measured on this machine** (2026-11, ROCm, 262144 ctx — *before* the D56-D67 pass; current numbers
  in `../LLAMA_STRIX_HALO_KB.md` §12.2):
  * `swift15` IQ3_S: load 3–8 s, decode **18.7 t/s at temp 1.0, 22.2 t/s at temp 0.0**;
  * `flash-next` IQ4_XS (93.7 GB): load ~60 s, decode ≈ 21 t/s, GTT ≈ 67 GiB;
  * switching `swift15 → flash-next`, including the answer: 74 s.
* **Decode speed depends on sampling, not only on the backend.** Speculative decoding
  (`draft-mtp`) accepts more draft tokens when the sampler is deterministic: measured draft
  acceptance 0.44 at `temperature 1.0` vs 0.60 at `0.0`. GPU-bound decode is otherwise
  identical across `mlock`/`mmap` and 8/32 vs 16/16 threads.
* **Every unmatched path is logged.** A request no route claims is still answered `404`, but with
  a `warn` line naming method and path. With the slot in the URL, the failure that matters is a
  root-absolute UI call escaping its `/{slot}/chat/` prefix — that would silently fall back to
  the stateless `default` routes, so it has to be visible in the log.
* **The KV-cache directory is claimed at startup** (`--kv-cache-root` / `--kv-cache-persistence-location`, P2.2). Startup
  resolves the user's cache root (`$XDG_CACHE_HOME/mai-server`, `~/Library/Caches/mai-server`,
  `%LOCALAPPDATA%\mai-server\cache`; A3) and reports it on **every** run, enabled or not. The store
  directory is `<root>/llama-cpp` unless a flag names it directly; startup
  creates it, canonicalises it, takes `flock(<dir>/.lock)` for the life of the process and prints what
  the filesystem underneath is worth: type, size, free, usage %, and the budget that is left after the
  reserve. tmpfs / ramfs / overlay get an extra `warn` because blobs there do not survive a reboot.
  A second gateway on the same directory says `another process holds the instance lock …`, runs
  **without persistence** instead of failing, and gets `location='…' - off for this run` in its policy
  line. The lock file is a zero-byte dot-file left behind on exit (the lock itself is gone with the
  process); it is not a blob and the sweep will not treat it as one.
* **The store is swept before the first spawn** (P2.3). While holding the lock and before any
  backend exists, startup walks the directory and deletes every entry that could never be restored:
  missing / unparseable / unknown-format manifest, foreign `llama_build`, model file gone or
  changed in size/mtime, `config_key` inconsistent with its own manifest or its file name, and
  entries idle past `--kv-cache-max-age-days` (plus manifests whose blob is gone). One `info` per
  deletion, then a summary with the per-slot remainder. The current build is asked of **the
  `llama-server` binary itself** (`--version`); if it cannot be read the sweep warns, skips only the
  build rule, and keeps entries it cannot match rather than clearing the store.
* **Leftover backends are reaped at startup.** A SIGTERM/SIGINT no longer leaves children
  behind — the 4.1 shutdown hook saves the current context and stops both backends before the
  server drains — so only `kill -9` leaves `llama-server` children alive (they keep the ports
  and the GTT pool). The next start kills any `llama-server` that uses its own binary *and*
  one of its own ports, and refuses to start on a port that is still taken, with a clear
  message instead of a silent exit.
* **Prompt cache** lives in host RAM (`--cache-ram 4096`, overridable per profile). `cache-reuse`
  is silently disabled by llama.cpp for multimodal models.
* **`--timeout`** passed to `llama-server` is 60000 *seconds*: an idle read/write timeout, not a
  generation limit.

---

## Development

```bash
cargo check --workspace --lib --bins --tests -j 1   # 31 examples excluded
cargo test  --workspace --lib          # 89 gw-server + 83 inference-backends (1 ignored) + 13 staticmodelconfig
cargo test  -p gw-server --bin gw-server         # 16 tests: flags/env, the cache-root resolver and the startup lines — --lib does NOT run bin tests
cargo test  -p gw-server --test chat_ui_integration   # 43 tests, frozen-API + slot-routing guard
cargo test  --release --workspace -- --test-threads=1  # the full gate: 244 tests in five suites

# inspect what the gateway will derive from a model
cargo run -p staticmodelconfig --example inspect_gguf -- /path/to/model.gguf
```

> **What the machine allows is a number, not a prohibition.** Everything (weights, KV cache, the
> desktop, rustc, a second backend) draws from one unified pool, so what you may start depends on the
> memory that is actually free: `free -g`. Compiling and the whole mock-based test suite cost ~1-2 GiB
> and are always fine; a process that loads a large model needs that model's size to be free. One
> non-memory rule: a gateway reaps orphaned backends by binary + backend port, so never give a probe
> ports another instance serves. Details and the ladder: [`AGENTS.md`](AGENTS.md) §1.

Documentation map:

| file | content |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | **how to work in this tree**: what the free memory allows, the verification gates, step discipline |
| [`docs/PLAN.md`](docs/PLAN.md) | decisions, phases, API compatibility contract, measured results |
| [`docs/llamacpp-runtime-audit.md`](docs/llamacpp-runtime-audit.md) | the audit that started this: findings with evidence |
| [`docs/model-onboarding.md`](docs/model-onboarding.md) | **adding a model and comparing builds/backends**: header vs engine, `memory-gib`, bench method, the measured Vulkan-vs-ROCm table |
| [`docs/kv-persistence-and-agents.md`](docs/kv-persistence-and-agents.md) | agent/group/slot design, KV persistence |
| [`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) | **regions not yet examined in depth, and why they matter** |

---

## Known gaps

Short list; details and reasoning in [`docs/unreviewed-areas.md`](docs/unreviewed-areas.md).

1. `localllamacppclient` (650 lines) — partially reviewed: forwarding, keepalive wrapping, path
   mapping and the resumable-stream identity were verified against llama.cpp `184f65360`, but the
   error paths (a 5xx *before* headers, unregistration of a failed stream) are still unverified;
   the UI's "stuck after 503" symptom lives there.
2. `unwrap()`/`expect()` in the process lifecycle (`cmd.spawn().unwrap()`, `kill().await.unwrap()`)
   can panic a task and leave the state machine wedged.
3. `GET /slots` and a `host-policy.json` do not exist yet; host knobs still live in `main.rs`.
4. KV-cache persistence — **phases 1-3 are live and live-verified, phase 4 is closed**
   ([`docs/kv-cache-slots.md`](docs/kv-cache-slots.md)). P2.1 added the
   flags/env and the enabled-subset routing gate, P2.2 the cache directory, its instance lock and
   the filesystem report, P2.3 the startup sweep (manifest type, config key and the full §12 rule
   table are live — nothing survives that could not be restored), P2.4 the `--slot-save-path` in
   the LLM spawn (orphan reaping now runs before the sweep, D33), P2.5 the slot client
   (`GET /slots`, `POST /slots/{id_slot}?action=save|restore`, D35), and P3.1 the KV identity
   state in the model service — `current_profile`, `last_known_cfg` and the per-(slot,
   config key) dirty flags (a chat request marks its slot dirty; a successful save clears
   it). P3.1 also gained the C1b observation (D39): the slot is read after each served request and a
   prefix that shrank — or a busy slot — is WARNed, so interleaving on the one slot is visible in
   the log ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) §21). P3.2a-d landed: the
   canonical model path (D41), the activation lock (D40: latest-wins, client-disconnect cancel),
   `save_kv` / `restore_kv` on the slot client, and the §9 case table wired into
   `ensure_requested_languagemodel_is_served` — a matching configuration does a save + restore
   of the slot's blob **without a restart**, a switch saves the running configuration
   *before* the stop and restores after the wait. **3.2e closed 2026-10-31:** the manual
   swift15 scenario (design §17) ran live — slot-only switch `default` → `slot-2` saved
   `p0__<key>.slot` with no backend restart, the switch back saved `p2__<key>.slot` and
   restored `p0__<key>.slot`, and the prompt-eval skipped the restored prefix
   ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) §19c). **3.3a/3.3b (2026-11-01):**
   a successful save writes the §8 manifest next to the blob (save → previous sidecar deleted →
   `.tmp` + atomic rename), and a present blob is restored only when its manifest
   matches the configuration being restored — build, model size/mtime, and `config_key`
   (missing/corrupt/mismatched → logged, deleted, empty slot; an unverifiable build skips
   without deleting); a successful restore refreshes `last_used_at`. A save that cannot be
   described by a manifest (unknown build identity, model file gone) is left manifest-less
   and keeps the dirty flag set, so a later save can replace it. **The P3.3 deep review
   (2026-11-04) found one defect in that write order**
   ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) §25a) — **fixed in 3.6 (2026-11-04)**:
   §8's step order is restored (the sidecar goes *before* the save, so an interrupted save
   leaves a manifest-less blob, sweep rule 1), the manifest records the blob's length
   (`n_blob_bytes`) which the sweep and the restore check compare against the blob, and the
   save verifies the blob's length before writing the manifest — an interrupted save now
   leaves a manifest-less blob or a blob its sidecar misdescribes, never a restorable-looking
   zombie.
 **3.4 (2026-11-02):** the §13
   budget policy — a save is skipped with a warning when the store filesystem has under
   1 GiB free after the reserve, and after every successful save the oldest entries
   (by `last_used_at`, never the one just written) are evicted until the directory total
   fits the fs-bound budget ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) §24a —
   the live eviction ran in the closeout probe). **3.5 (2026-11-02):** the `/stop`
   short-circuit saves the current context *before* stopping — `save_current_before_stop()`
   under the 3.2b activation lock, inheriting the 3.2c no-op branches (best-effort; a
   failed save never blocks the stop) — and D42 is pinned by a test (`/stop` stops both
   backends; the embeddings backend restarts lazily on the next embeddings request).
   **4.1 (2026-11-05):** graceful shutdown — SIGTERM/SIGINT saves the current
   context (`save_current_before_stop()`, 3.5, best-effort) and stops both backends
   before the server drains in-flight requests — a manual kill no longer silently
   drops the current context, and a signal-killed gateway no longer orphans the
   `llama-server` children. `kill -9` leaves no time for a save (documented, not
   fixed). **Phase 4 is closed** (4.2, the docs/README/unreviewed-areas final pass,
   2026-11-05). **The deep review of the 3.6 fix ran 2026-11-05 — no defect**
   ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md) §26): the delete-failure abort,
   the `None` length semantics, the length reason in both gates and the durability note
   were all re-derived and upheld.
5. Resumable streams are keyed by `conv::model` in **llama.cpp's** replay buffer — there is no
   gateway-side registry and the UI's replay offset is per conversation id in `localStorage`, so two
   slot prefixes sharing one conversation id are not isolated. Phase 4 did not touch it —
   it is an open decision, ask before fixing ([`docs/unreviewed-areas.md`](docs/unreviewed-areas.md)
   §16b, [`AGENTS.md`](AGENTS.md) §5).
6. ~~The admin API can start a backend with arbitrary arguments …~~ **Closed 2026-11-16 (P5.5, D47):**
   the admin API is deleted, so there is no longer a way to start a backend that bypasses the slot
   policy, the activation lock, the §9 case table and the tracked chat model. `/model` (P5.4) is the
   read/write handle that replaced it.

## License

MIT — see [`LICENSE`](LICENSE).