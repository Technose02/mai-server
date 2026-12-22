# llama.cpp usage in mai-server — audit, findings and improvement plan

Audit date: 2026-10-23. Branch: `review/llamacpp-runtime-audit`.
Scope: how `mai-server` (crate `staticmodelconfig` → `gw-server` → `inference-backends` →
`managed-process`) configures and launches `llama-server`, judged against what the
*installed* llama.cpp actually supports, on *this* machine.

Nothing in this document has been applied. The live service was not stopped, restarted,
reconfigured or benchmarked; every statement below comes from read-only inspection
(process table, `/proc`, sysfs, the live HTTP endpoints, the llama.cpp source tree, the
GGUF headers, and `static_config_files/*.json`) plus external sources where noted.

---

## 0. Evidence levels used below

| Tag | Meaning |
| --- | --- |
| **[M]** | measured on this machine during the audit (command output available) |
| **[S]** | read from a source of truth (llama.cpp source/`--help` of the installed build, GGUF header, git) |
| **[X]** | external report, cited; not verified on this machine |
| **[I]** | inference / arithmetic from [M]+[S]; must be confirmed by the measurement in §9 |

---

## 1. The machine (this is the optimisation target)

| Item | Value | |
| --- | --- | --- |
| CPU | AMD Ryzen AI MAX+ 395, 16 cores / 32 threads, AVX-512 (+VNNI, BF16), 1 NUMA node | [M] |
| GPU | Radeon 8060S, `gfx1151` (RDNA 3.5, Strix Halo), RADV `STRIX_HALO` | [M] |
| RAM | 124.9 GiB total, **11.7 GiB available at audit time**, 8 GiB swap (unused) | [M] |
| UMA carve-out (VRAM) | 512 MiB total, 406 MiB used — i.e. *not used at all* | [M] |
| GTT (the real "VRAM") | 115.0 GiB total, **67.8 GiB used** | [M] |
| Kernel/driver | 7.0.0-38-generic, Mesa 26.2.5 (RADV), ROCm 7.2.4 installed | [M] |
| llama.cpp | build **b11829**, ggml 0.27.0, `0.7.0-dev` (commit `184f65360`) | [M][S] |
| Builds present | `build-vulkan` (GGML_VULKAN=ON, `GGML_NATIVE=ON`) and `build-rocm` (`AMDGPU_TARGETS=gfx1151`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_ROCWMMA_FATTN=ON`) | [M] |
| `llama-server --list-devices` | `Vulkan0: … (118272 MiB, 48457 MiB free)` / `ROCm0: … (117760 MiB, 117755 MiB free)` | [M] |

Two consequences that drive everything else:

1. **There is no separate VRAM.** CPU and GPU draw from the same 124.9 GiB. "Offload to GPU"
   means "put the tensor in the driver's GTT pool", not "move it somewhere else". Model size +
   KV cache + prompt cache + OS + editor all compete for one budget.
2. **A GTT-backed, Vulkan-resident allocation is not reclaimable.** When the machine gets tight,
   the kernel cannot page it out; the only relief valve is the OOM killer. The audit found the
   box at 11.7 GiB available (§5.4).

Runtime switch today: **none in the gateway** — since A1/A2 the profile names its binary
(`backend.config.executable`), so there is one launcher (`run.sh`), and `--vulkan`/`--rocm` no longer
exist. (History, for the rest of this audit: it used to be `run_vulkan.sh` (`--vulkan`) /
`run_rocm.sh` (`--rocm`); `AcceleratorBackend` defaulted to **RocM** while the `.env`-based runs used
**Vulkan**.) [S]

---

## 2. Ground truth of the three frequently used models

Read directly from the GGUF headers and the files on disk, compared against what the JSON
configs claim.

| | `qwen3.8-flash-next-thinking-iq4-xs-cq8` | `qwen3.8-27b-thinking-swift15-gsq-rco-iq3` | `kolibri-1-q8-cq8` |
| --- | --- | --- | --- |
| arch | `qwen4exp` ("512x56B") | `qwen35` (27B dense) | `kolibri1` ("384x2.8B") |
| blocks | 48 | 65 | 50 |
| `n_embd` (real / **declared**) | **2560 / 5120** | **5120 / 5120** | **2560 / 5120** |
| `n_params` (real / **declared**) | **177.0 B / 27.3 B** | ~27 B / 27.3 B | ~80 B / 27.3 B |
| size on disk (real / **declared**) | **93.7 GB / 31.4 GB** | **12.1 GB / 31.4 GB** | **83.1 GB / 31.4 GB** |
| experts / used | 512 / 10 (+1 shared) | dense | 384 / 6 (+1 shared) |
| attention | hybrid: `full_attention_interval=4`, SSM layers, `compress_ratios`, sparse indexer (`top_k=2048`) | hybrid: `recurrent_layers`, `full_attention_interval=4` | hybrid: `sliding_window=513` + per-layer pattern |
| KV heads × head_dim | 2 × 256 | 4 × 256 | 4 × 128 |
| MTP (spec decoding) | none in GGUF | **`nextn_predict_layers=1`** | none |
| host-only tensors | `ple.*` per-layer embedding table (`head_vocab_sizes` ≈ 20 M × 16 heads) | — | — |

**Finding D1 (data integrity, high).** *Fixed in P1.1: the stored metadata is gone and is derived
from the GGUF header instead.* `size`, `n_params` and `n_embd` in the configs are not
this model's metadata. All three files carry the *identical* values `31_446_994_944` /
`27_320_697_856` / `5120` — i.e. the numbers of a Qwen3.8-**27B** (~31.4 GB Q6-ish) model, stamped
onto every config. Real deviations are 3× (flash-next), 0.4× (swift15) and 2.6× (kolibri).
The live `llama-server` reports the correct values via `/v1/models`
(`n_embd 2560`, `n_params 176_943_899_520`, `size 93_671_559_680`). [M]

Root cause (readable in `staticmodelconfig/examples/update_static_config_files.rs`):

* the tool hardcodes `LLAMA_SERVER_PORT = 11440` — the **production port** — and then reads
  `GET http://localhost:11440/v1/models`;
* it takes `models.as_list_of_meta_data_and_capabilities().remove(0)` — **entry 0, unverified**,
  never checked against `model_configuration.alias`;
* whatever that entry said is written back into the JSON.

So if the production server (or any other server) is up on 11440, every config gets that
server's model metadata. It is also a silent off-by-one waiting to happen once `llama-server`
returns more than one entry.

**Finding D2 (conceptual, high).** `129` config files describe only **27 distinct model files**;
`31` files point at models that do not exist; `3` more point at a missing `mmproj` (34 unusable in total,
95 loadable). **Those 34 files were deleted in P1.1b** — the directory now holds 95 files, all loadable.
All `95` configs are advertised via `/v1/models`, and `get_models()` multiplies each by up to
**6 context-size aliases** (`-min`, `-tiny`, `-small`, `-moderate`, `-large`, `-max`), so the
client sees 500+ model ids of which ~2/3 cannot start. The UI then requests `-max`
(e.g. `qwen3.8-flash-next-thinking-iq4-xs-max`, seen 13× in the current log). [S][M]

---

## 3. How llama.cpp is used today (actual call chain)

```
run.sh  (was run_vulkan.sh)       MAISERVER_LOG, LLAMACPP_EXECDIR_LLM, DEFAULT_LLM,
  └─ gw-server main.rs            each profile's backend.config.executable -> command + env map
                                  (this audit predates A1/A2: "AcceleratorBackend" was then a
                                   startup switch, which is why the chain below says so)
      ├─ LlamaCppBackendConfig    LLAMACPP_LLM_PORT=11440, LLAMACPP_EMBEDDINGS_PORT=11441,
      │                           LLAMACPP_EXECDIR_LLM=/data0/inference/llama.cpp
      ├─ DefaultModelsService     threads=8, threads_batch=32, parallel=1   (hardcoded, main.rs)
      ├─ StaticModelLoader        JSON -> LlamaCppConfigArgs (1:1 field copy)
      └─ LlamaCppBackend          Command::new("./build-vulkan/bin/llama-server")
                                  --host localhost --port <p> --threads-http 1 --timeout 60000
                                  <all config fields> --parallel <n> --threads <n> --threads-batch <n>
                                  + env_handle
```

The process *is* the configuration: `managed-process` keys its state machine on
`LlamaCppRunConfig` equality (`ProcessConfig: PartialEq`), and `defaultmodelsservice.rs`
restarts the process whenever the requested config differs from the running one. Every field in
`ModelConfiguration` — including `temp`, `top_p`, `top_k`, `min_p`, `presence_penalty`, the
thinking/reasoning switches and the context-size suffix — is therefore part of the **process
identity** and triggers a full model reload + KV loss when it changes.

The live process at audit time [M]:

```
./build-vulkan/bin/llama-server --host localhost --port 11440 --threads-http 1 --timeout 60000
  --alias qwen3.8-flash-next-thinking-iq4-xs-cq8-max
  --model …/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf --api-key <secret>
  --mmproj …/mmproj-BF16.gguf --n-gpu-layers 99 --load-mode mlock --jinja
  --ctx-size 262144 --flash-attn on --batch-size 2048 --ubatch-size 512
  --cache-type-v q8_0 --cache-type-k q8_0 --cache-reuse 256
  --min-p 0.00 --temp 1.00 --repeat-penalty 1.00 --presence-penalty 0.00
  --top-k 20 --top-p 0.95 --parallel 1 --threads 8 --threads-batch 32
env: GGML_VK_NODES_PER_SUBMIT=2  GGML_VK_VISIBLE_DEVICES=0  LLAMACPP_EXECDIR_LLM=…
```

Observed performance of that process [M]: prompt processing **270–400 tok/s**
(2 k–16 k tokens), generation **22 t/s**, model load **≈57 s** (`0.00 → 0.57` in the server log),
`n_slots = 1`, `n_ctx_slot = 262144`, and a **58 s** wall time for one UI chat completion
(model switch inside the request).

---

## 4. What the installed llama.cpp actually supports (and mai-server does not use)

Verified against `llama-server --help` of build b11829 and the source tree. [S]

| Capability | Flag / env | Currently used? | Relevance here |
| --- | --- | --- | --- |
| Auto-fit of unset args to device memory, MoE-aware tensor placement, partial layers | `--fit [on\|off]` (default **on**), `--fit-target`, `--fit-ctx` | **disabled by accident** (§5.2) | central: it is the upstream answer to "which layers fit" |
| Keep MoE experts on CPU | `--cpu-moe`, `-ncmoe/--n-cpu-moe N`, `-ncffn/--n-cpu-ffn N` | no | MoE fallback when a model exceeds the budget |
| Device cache for CPU-resident experts | `--moe-cache-mib N` (backend-agnostic, `src/llama-moe-cache.cpp`) | no | could keep the hot experts of `kolibri`/`flash-next` on the iGPU |
| Per-tensor placement | `-ot/--override-tensor 'regex=BUFT'` | no | deterministic placement of the `ple.*` host table |
| Speculative decoding, model-free | `--spec-type ngram-simple\|ngram-map-k\|ngram-map-k4v\|ngram-mod\|ngram-cache` | no | works on *any* GGUF; agentic/coding text is highly repetitive |
| Speculative decoding, MTP head | `--spec-type draft-mtp` + `--spec-draft-n-max` | yes, for `swift15` only | already correct where the GGUF has `nextn` |
| Per-request chat-template kwargs | request field `chat_template_kwargs` (`server-common.cpp:1476`) | no | replaces the thinking/non-thinking config matrix |
| Per-request reasoning effort | request field `reasoning_effort`, `"none"` disables (§1492) | no | same |
| Per-request sampling | standard OpenAI fields honoured per request | payload is forwarded verbatim (§8) | process-level `--temp/--top-*` are only *defaults* already |
| Prompt cache in host RAM, bounded | `--cache-ram MiB` — **default 8192 MiB** | never set → 8 GiB default | large hidden consumer |
| Idle-slot caching | `--cache-idle-slots/--no-cache-idle-slots` (default on) | never set | needs `--cache-ram`; can hold memory |
| Load modes | `-lm auto\|none\|mmap\|mlock\|mmap+mlock\|dio` (default **auto** = mmap) | `mlock` in 90 configs | §5.3 |
| Metrics / props / slot persistence | `--metrics`, `--props`, `--slot-save-path` | no | observability & warm restarts |
| API key from env/file | `LLAMA_API_KEY`, `--api-key-file` | key on **argv** | §5.6 |
| Multi-model router | `--models-dir`, `--models-preset`, `--models-max` | no | *not needed*: single-user, one resident model (see §11) |

---

## 5. Findings

Severity: **P0** = actively costs us or risks stability · **P1** = wrong/no-op, cheap to fix ·
**P2** = hygiene/observability.

### 5.1 P0 — The process is keyed on things that are per-request

`temp`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`, `seed`,
`chat_template_kwargs`, `reasoning`, `reasoning_effort`, `reasoning_budget` are all
`LlamaCppConfigArgs` fields, hence part of `PartialEq`, hence **reload triggers**. But [S]:

* `gw-server` forwards the chat body almost verbatim (`normalize_chat_completions_payload` only
  drops `max_tokens: -1` and defaults `model`) — the client's own sampling wins anyway;
* `llama-server` accepts `chat_template_kwargs` and `reasoning_effort` **per request**.

So the entire "thinking vs non-thinking", "low/medium thinking", "precise-coding vs general"
alias family is a way to restart a 12–94 GB model in order to change a JSON field.
Concrete cost: ~57 s load + full KV loss per switch (observed: one 58 s chat completion).

### 5.2 P0 — `--fit` is dead because `-ngl 99` is hardcoded

`--fit` is on by default in this build, but `common/fit.cpp:464` throws
`"n_gpu_layers already set by user … abort"` as soon as `--n-gpu-layers` is given. 117 of 129
configs set `n-gpu-layers: 99`. `--ctx-size` is likewise never adjusted when set
(`fit.cpp`, "context size set by user → no change").

What we lose: the fit pass is exactly the feature built for this box — it measures real device
memory, moves **all MoE expert tensors to system memory** when that helps
(`pattern_moe_all`), fills devices with dense layers back-to-front, can place a *fraction* of a
layer (`LAYER_FRACTION_ATTN/UP/GATE/MOE`) and shrinks the context to what actually fits.
On a 124 GiB UMA machine where a wrong `-ngl` means OOM, that is the difference between
"works today" and "works after the next model swap". [S]

### 5.3 P0 — `--load-mode mlock` is the wrong trade on a UMA box

90 configs pin the model (`load-mode: mlock`). Measured consequences on the live process [M]:

* `VmLck = 26.8 GiB` of **anonymous** memory, `VmRSS = 31 GiB`, `VmSwap = 0`;
* `MemAvailable = 11.7 GiB`, `MemFree = 2.3 GiB`;
* `llama-server` holds **67.8 GiB of GTT** *in addition*, so weights are split CPU/GPU and the
  CPU part can never be reclaimed.

`mlock` (not `mmap+mlock`) also disables mmap loading entirely
(`llama-model-loader.cpp:560`), which is the slowest path and the one an independent benchmark of
this very model on this very hardware found to "exhaust memory" [X]. That benchmark's production
profile uses **mmap** and reports 109 GiB available instead of our 11.7 GiB.

The 26.8 GiB host block is not a leak: `qwen4exp` carries a per-layer embedding table (`ple.*`,
16 heads × ~20 M vocab) that the Vulkan backend cannot execute, so it stays host-resident
[I: 26.8 GiB measured ≈ the 26.8 GiB table documented for the Q4_K_XL variant [X]].

### 5.4 P0 — No memory guard, and the budget is already at the edge

Model (93.7 GB) + 8 GiB default `--cache-ram` + prompt-cache entries + 26.8 GiB pinned host part
+ OS/desktop ≈ the whole machine. `MemAvailable` was 11.7 GiB with a second model's worth of
desktop apps open. There is nothing in the gateway that (a) refuses to start a model that cannot
fit, (b) reduces `--cache-ram` on big models, or (c) reports the projected footprint before
committing. A `mlock`ed model cannot be shrunk after the fact.

### 5.5 P1 — Flags and settings that are no-ops or counter-productive in *this* build

| Setting | Reality in b11829 | |
| --- | --- | --- |
| `jinja: true` (121 configs) | `--jinja` is **default on** | no-op [S] |
| `no-context-shift: true` (25) | context shift is **default off** | no-op [S] |
| `cache-reuse: 256` (94) | `"cache_reuse is not supported by multimodal, it will be disabled"` — logged for every config with `mmproj` (all three focus models) | dead [M] |
| `cache-type-k/v: q8_0` | saves ~1.7 GiB (flash-next), ~8 GiB (swift15), ~3 GiB (kolibri) because all three are hybrid (SSM/SWA) with few full-attention layers | low value, and it is the *only* reason the `-cq8` alias family exists [I] |
| `--threads 8` (hardcoded) | CPU work still exists: the `ple.*` `get_rows`, SSM/host ops. 8 of 16 physical cores may under-serve it | candidate A/B [I] |
| `--threads-batch 32` (hardcoded) | 32 threads on 16 cores = SMT oversubscription; the same-hardware benchmark found "16 → 32 threads substantially reduced performance" | likely harmful [X] |
| `--batch-size 2048 --ubatch-size 512` (114) | the same benchmark found `2048/512` **slower** than `512/128` on this model | must be measured per model [X] |
| `--timeout 60000` | unit is **seconds** → 16.7 h. `LLAMACPP_LLM_TIMEOUT_SECS` looks like a ms value | ambiguous, pick deliberately [S] |
| `--threads-http 1` (hardcoded) | default is `-1` (auto) | pointless pin [S] |
| `--no-warmup` (2 configs) | warmup is cheap insurance | keep default |
| `--parallel 1` | **correct** for the stated single-user use case | keep [M] |

### 5.6 P1 — Environment variables: two dead, one harmful, two redundant

Set by `AcceleratorBackend::environment_args()` (`gw-server/src/main.rs:120`):

| Variable | Exists in b11829? | Verdict |
| --- | --- | --- |
| `GGML_HIP_ENABLE_UNIFIED_MEMORY=1` | **no** — full-repo grep finds only `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (`ggml-cuda/ggml-cuda.cu:157`) | **dead**. *The metadata updater example already uses the correct name* — `main.rs` was never updated [S] |
| `GGML_VK_NODES_PER_SUBMIT=2` | **no** — the real knob is `GGML_VK_MAX_NODES_PER_SUBMIT` | **dead** (typo) [S] |
| `HIP_LAUNCH_BLOCKING=1` | yes (HIP runtime), but it serialises kernel launches | **harmful debug flag** that was probably added while chasing a hang [S] |
| `HSA_OVERRIDE_GFX_VERSION=11.5.1` | yes | **no-op here**: `11.5.1` *is* `gfx1151`, the build already targets `gfx1151` and the runtime reports `gfx1151`. Harmless, but implies a workaround that is no longer needed. (Note: gfx1151 only became a fully supported target upstream in ROCm 7.14 [X]; this box runs 7.2.4 with a native `AMDGPU_TARGETS=gfx1151` build.) |
| `RADV_PERFTEST=nogttspill` | yes, still present in Mesa 26.2.5 | **remove (done 2026-12-22)**. No measured benefit, and it makes VRAM-domain BOs VRAM-only; when the 512 MiB carveout fills under long prefill the kernel returns `-ENOMEM` (`Not enough memory for command submission`) and Mesa turns that into `VK_ERROR_DEVICE_LOST` -> `device lost on Vulkan0` -> `Compute error`. Mesa's default `gtt_spill` lets those allocations fall back to GTT. |
| `GGML_VK_VISIBLE_DEVICES=0` | yes | keep (harmless, explicit) |
| `LLAMACPP_EXECDIR_LLM` | **mai-server's own** var | keep |

Full list of env knobs that *do* exist in this build, for future use:
`GGML_VK_*` (48 names incl. `GGML_VK_PREFER_HOST_MEMORY`, `GGML_VK_ALLOW_SYSMEM_FALLBACK`,
`GGML_VK_SUBALLOCATION_BLOCK_SIZE`, `GGML_VK_FORCE_MAX_ALLOCATION_SIZE`,
`GGML_VK_ENABLE_MEMORY_PRIORITY`, `GGML_VK_MEMORY_LOGGER`, `GGML_VK_PERF_LOGGER`),
`GGML_CUDA_*` (10 names: `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `GGML_CUDA_DISABLE_GRAPHS`, …). [S]

### 5.7 P1 — API key on the command line

`--api-key <secret>` is visible to every local user via `ps`/`/proc/*/cmdline` (the audit read it
that way). `llama-server` supports `LLAMA_API_KEY` in the environment and `--api-key-file`;
`env_handle` already exists in `LlamaCppRunConfig`, so this is a 5-line change. [S][M]

### 5.8 P1 — A missing model means 3 minutes of failed spawns

`ensure_requested_languagemodel_is_served()` polls every 500 ms and re-sends `StartProcess`.
`ProcessStateManager` deduplicates while `Starting`, but a model whose file is missing dies
immediately → `Stopped` → respawn 500 ms later, ~360 times, for the full 3-minute timeout, before
the client gets a 503. With 31 such configs advertised, a stray UI click is enough. [S][M]

### 5.9 P2 — Observability and restart cost are unmanaged

No `--metrics`, no `--props`; the gateway cannot see tokens/s, queue depth or memory. Load time
(~57 s here) is not reported anywhere, and a model switch is invisible except as a slow request.

---

## 6. What is actually fine (do not "fix" it)

* **One resident model, one slot.** `--parallel 1` matches the single-user requirement. Do not
  add slots, do not enable `--kv-unified`, do not adopt `--models-max`/router mode. The
  `2-slot` wins published for this hardware [X] are explicitly *throughput* wins under
  concurrency and irrelevant here.
* **One process per model, killed on switch.** Correct on a 124 GiB UMA box: keeping two
  multi-GB models resident is how you lose the machine.
* **Vulkan as the default backend for these models.** Our own numbers (22 t/s generation) beat
  the published ROCm result for the same model on the same hardware (1.79 t/s) by an order of
  magnitude, and Vulkan loaded 2.8× faster with far less GTT [X][M]. Keep ROCm as an option,
  not as the default.
* **MTP speculative decoding for `swift15`.** The GGUF has `nextn_predict_layers=1`, the log
  confirms `creating MTP draft context …`, and `--spec-draft-n-max 3` is a sane start.
* **Prompt-cache reuse through slot LCP** is already working (`selected slot by LCP similarity`
  in the log) — but it needs an explicit `--cache-ram` budget (§5.4).
* **Embeddings on a second port/process** is fine and correctly separated.

---

## 7. Target design

### 7.1 Split the config into four objects with different lifetimes

```
ModelIdentity      model_path, mmproj_path, model_draft, alias(canonical)
ConstructionParams ctx_size, n_gpu_layers/fit, batch/ubatch, cache-type-k/v,
                   cache_ram, load_mode, parallel, threads, spec-type   -> PROCESS KEY
RequestDefaults    temp, top_p, top_k, min_p, presence_penalty, seed,
                   chat_template_kwargs, reasoning, reasoning_effort,
                   reasoning_budget, stop                                   -> INJECTED INTO BODY
Capabilities       completion/multimodal/embeddings, n_ctx_train, n_params, size -> ADVERTISED
```

Rules:

1. Only `ModelIdentity` + `ConstructionParams` may restart a process. Everything else must be
   applied to the request payload (exactly like `model` already is) so the client can still
   override it.
2. **The existing alias scheme is frozen.** The `-min/-tiny/…/-max` aliases stay accepted and keep
   selecting the process context, because the chat UI uses them. Agent names are *added* beside
   them; no existing name is redirected or removed (see PLAN.md §3.1).
3. The new agent names are plain strings without suffix semantics. `ContextSizeAwareAlias` stays
   for the legacy aliases — including its quirk that an alias ending in a digit is read as a
   `Custom(n)` context (`ornith1.5-35b-a3b-fast-0` → `-c 0`) — because changing that would change
   existing behaviour.
4. Advertise only models whose files exist, and advertise their **real** metadata.

### 7.2 Policy for this machine (single-user, UMA)

| Concern | Policy |
| --- | --- |
| Placement | let `--fit` decide (`--fit on`) *or* pin explicitly with `-ot` and `--fit off`; never leave `-ngl 99` in place while assuming fit works |
| Load mode | `auto` (mmap) by default; `mmap+mlock` only for models that fit with ≥ 15 GiB to spare |
| KV | keep `q8_0` where it measurably helps; stop treating it as an alias dimension |
| Prompt cache | explicit `--cache-ram` (2–4 GiB), `--no-cache-idle-slots` |
| Threads | `--threads` ≤ physical cores (measure 8 vs 16); `--threads-batch` ≤ 16, never 32 |
| Batch | measure `2048/512` vs `1024/256` vs `512/128` per model; do not assume |
| Speculation | MTP where the GGUF has `nextn`; `ngram-simple` for agentic workloads on models without it |
| Concurrency | always 1; remove `--parallel` from the config surface and the `/api/{n_parallel}/` routes (they only cause restarts) |
| Memory guard | refuse to start when `size + projected KV + cache_ram + safety` > `MemAvailable`; log the projection |

---

## 8. Phased plan

Each step is independently shippable and reversible. "Verify" = the acceptance criterion.

### P0 — correctness and safety (no behaviour change for clients)

1. **Stop stamping foreign metadata.** In `examples/update_static_config_files.rs`: bind a
   *free* port (not 11440), match the returned entry by alias (not `remove(0)`), assert
   `meta.n_params > 0`, and refuse to write if the alias does not match.
   *Better:* read metadata offline from the GGUF header (the parse is ~30 lines, see the audit
   script) — no server, no port, no collision. Verify: `size`/`n_params`/`n_embd` of the three
   focus models equal the §2 table.
2. **Do not advertise unloadable models.** In `StaticModelLoader::create_adapter` filter with
   `Path::is_file()` for `model_path` and `mmproj_path`, log a single warning per skipped file.
   Verify: `/v1/models` contains no alias whose model file is missing (31 + 3 configs drop out).
3. **Fail fast in `ensure_requested_languagemodel_is_served`.** A missing file → immediate
   `Err(())` + 503 with a reason, instead of 360 spawn attempts. Verify: request a known-broken
   alias → 503 in < 1 s.
4. **Take the API key off argv.** Use `env_handle` → `LLAMA_API_KEY` (or `--api-key-file`).
   Verify: `tr '\0' '\n' < /proc/<pid>/cmdline` no longer contains the secret.
5. **Add a memory guard** before spawn: `MemAvailable >= size + kv_estimate + cache_ram + 8 GiB`.
   Log the projection on every start. Verify: log line shows the numbers; a deliberately absurd
   config is refused instead of OOM-killing the box.
6. **Fix/replace the dead env vars** (`GGML_HIP_ENABLE_UNIFIED_MEMORY` →
   `GGML_CUDA_ENABLE_UNIFIED_MEMORY`; `GGML_VK_NODES_PER_SUBMIT` →
   `GGML_VK_MAX_NODES_PER_SUBMIT` or delete), **remove `HIP_LAUNCH_BLOCKING`**, keep
   `GGML_VK_VISIBLE_DEVICES=0`, and make `HSA_OVERRIDE_GFX_VERSION` conditional on the runtime
   *not* reporting `gfx1151`. Verify: `llama-server` startup banner / `--list-devices` unchanged,
   ROCm generation speed measurably better (§9).

### P1 — remove the reloads (the actual win)

7. **Split `ModelConfiguration` per §7.1**, and move `RequestDefaults` injection into
   `normalize_chat_completions_payload` (next to the existing `model` default).
   Verify: switching `thinking → non-thinking` on the same model **does not** restart the
   process (`GET /props` model alias and PID unchanged) and the response differs.
8. **Add agent routes beside the existing ones** (`/agent/{agent}/v1/…` + `GET /agents`) and keep
   the alias matrix, the ctx suffixes and `/api/{n_parallel}/…` untouched. Verify: every existing
   route answers exactly as before, and `/v1/models` is unchanged.
9. **Make `ConstructionParams` explicit and minimal** — remove `jinja`, `no_context_shift`,
   `cache_reuse` (for multimodal), `proto`-style dead fields from the JSON schema, and drop
   `--threads-http 1`. Verify: `cargo test -p gw-server` and the CLI arg dump
   (`info!("spawning llama-server with command: {:#?}", cmd)`) contain no no-op flags.
10. **Fix the timeout semantics** (`--timeout` is seconds): decide 3600 (default) or e.g. 14400
    for 256 k prefills, and name the constant accordingly.

### P2 — tune *this* machine, measured

11. **Placement experiment** on the three focus models: `--fit on` (no `-ngl`) vs `-ngl 99
    --fit off` vs explicit `-ot 'ple.*=CPU'` + `-ngl 48`. Record `VmLck`, GTT, `MemAvailable`,
    load time, pp/tg. Expect the `ple` table to stay on CPU either way; the question is whether
    *all* 48 blocks fit comfortably.
12. **Load mode**: `mlock` vs `auto` (mmap) for each of the three, same metrics. Expect a large
    `MemAvailable` win for mmap at some cost in load/tg (the whole point is to know).
13. **Threads/batch matrix**: `8/8`, `16/16`, `8/4`, with batch `2048/512` vs `512/128`.
14. **Speculation**: `flash-next` and `kolibri` with `--spec-type ngram-simple` (and
    `ngram-mod`) on a real agentic prompt set; keep only what beats baseline by a clear margin.
15. **`--cache-ram`**: 8192 (today) → 2048/4096 + `--no-cache-idle-slots`; measure repeated-turn
    latency and `MemAvailable`.
16. **MoE-specific fallbacks** for models that do not fit: `--n-cpu-moe N`,
    `--moe-cache-mib 2048`, `--no-op-offload`. Only relevant above ~110 GiB of weights.

### P3 — observability

17. Add `--metrics` and scrape `llama-server`'s `/metrics`; log load duration, tg/pp and peak
    GTT per start; expose "model X is loading (est. 60 s)" to the UI instead of a silent stall.
18. Optional `--slot-save-path` to survive a restart of the *same* model.

---

## 9. Measurement protocol (must be used for every step in P2)

Read-only on the live service: run experiments as **separate** `llama-server` instances on spare
ports (11450+), one at a time, after `stop` of the production backend *or* while the live model is
not pinned — never two 90 GB models at once.

For each run record:

| Metric | How |
| --- | --- |
| prompt eval tok/s, gen tok/s | `slot print_timing` lines, or one fixed 4 k prompt + 256 tokens |
| load time | server log `0.00 → srv load_model: initializing` |
| GTT | `cat /sys/class/drm/card*/device/mem_info_gtt_used` |
| pinned host memory | `grep VmLck /proc/<pid>/status` |
| headroom | `grep MemAvailable /proc/meminfo` |
| placement | `--log-verbosity 4` and check the `load_tensors:` buffer-size lines per backend |
| correctness | same prompt, `--temp 0`, compare output byte-for-byte where applicable |

Cheap and safe: `llama-bench -m <model> -p 512,4096 -n 128 -ngl …` in `build-vulkan/bin`
(loads the model, prints pp/tg, exits) — do one model at a time.

---

## 10. Proposed starting point per focus model (to be validated by §9)

```bash
# 1) qwen3.8-flash-next (qwen4exp, 93.7 GB, hybrid attn, no MTP, huge host-side ple table)
--model …/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
--mmproj …/mmproj-BF16.gguf
--alias qwen3.8-flash-next-thinking
-c 262144  -fa on  -ctk q8_0 -ctv q8_0
-lm auto                      # mmap; do NOT pin 27 GiB of ple table
-fit on                       # no -ngl -> let fit place the 48 blocks
-ot 'ple.*=CPU'               # make the host placement deterministic
--cache-ram 2048 --no-cache-idle-slots
-t 16 -tb 16  -b 512 -ub 128  # to be A/B'd against 2048/512
--spec-type ngram-simple      # to be A/B'd; MTP is not in this GGUF
```

```bash
# 2) qwen3.8-27b-thinking-swift15 (qwen35, 12.1 GB dense, MTP present)
--model …/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
-c 262144 -fa on -ctk q8_0 -ctv q8_0
-lm auto  -fit on  -ngl 99 -fit off     # small enough to pin fully – decide by measurement
--spec-type draft-mtp --spec-draft-n-max 3
--cache-ram 2048 --no-cache-idle-slots
-t 16 -tb 16
```

```bash
# 3) kolibri-1 (kolibri1, 83.1 GB, 384 experts/6 used, sliding window 513)
--model …/Kolibri-1-Q8_0.gguf
-c 262144 -fa on -ctk q8_0 -ctv q8_0
-lm auto  -fit on
--cache-ram 2048 --no-cache-idle-slots
-t 16 -tb 16
# if it does not fit: --n-cpu-moe 8 --moe-cache-mib 2048
```

Sampling/template defaults move out of the process entirely (§7.1) — e.g. the UI sends
`temperature/top_p/top_k/min_p` and, for thinking toggles,
`"chat_template_kwargs": {"enable_thinking": false}` or `"reasoning_effort": "none"`.

---

## 11. Explicit non-goals (and myths to avoid)

* **More slots / `--parallel > 1` / `--kv-unified`** — single-user requirement. The published
  concurrency wins for this hardware do not apply, and slots multiply KV memory.
* **Upstream router mode (`--models-dir`, `--models-max`)** — would duplicate the gateway's
  model manager and keep models resident; contradicts §6.
* **ROCm as the default** — measured (and published) to be much slower for `qwen4exp`-class
  graphs on this GPU; fix the env vars, keep the option.
* **`--cpu-moe` as a general memory saver** — on UMA it does not save RAM (same pool), it only
  moves compute to a slower unit; use it solely as an overflow valve.
* **`q8_0` KV as a memory strategy** — all three focus models are hybrid (SSM/SWA), so full
  attention is a minority of layers and the KV cache is a single-digit-GiB item next to an
  80–94 GB model. Do not build alias families for it.
* **`HSA_OVERRIDE_GFX_VERSION` as a fix** — `11.5.1` *is* `gfx1151`; it is a no-op here and any
  real gfx1151 problem in ROCm is a runtime-version question (7.14+), not an env var [X].
* **Bigger `-b/-ub` as a free win** — the one same-model, same-hardware study measured the
  opposite direction; treat it as a measurement item, not an assumption.

---

## 12. Open questions to close during P2

1. How much of the 93.7 GB `flash-next` actually sits in GTT, and does `--fit on` place it better
   than `-ngl 99`? (log-verbosity 4 + `GGML_VK_MEMORY_LOGGER`)
2. Is the 26.8 GiB pinned host block *exactly* the `ple` table, i.e. does `-ot 'ple.*=CPU'`
   reproduce today's placement deterministically?
3. How much does `mlock` actually buy in tg for these models (vs mmap reclaim)?
4. Does `ngram-simple` help the real agentic prompt mix on `flash-next`/`kolibri`?
5. Is `-b 512 -ub 128` really faster than `2048/512` on *this* box (opposite of the current
   assumption)?
6. Which of the 27 real models are worth keeping at all? (129 configs, 27 files, 3 in daily use)

---

## References

* llama.cpp build b11829 (`/data0/inference/llama.cpp`, commit `184f65360`):
  `common/fit.cpp`, `common/common.cpp`, `src/llama-model.cpp`,
  `src/llama-model-loader.cpp`, `src/llama-moe-cache.h`, `tools/server/server-common.cpp`,
  `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`.
* Mesa `docs/envvars.rst` (RADV perftest list) and `libvulkan_radeon.so` 26.2.5.
* [Qwen3.8 Flash Next: ROCm vs Vulkan on Strix Halo](https://www.soothill.io/blog/2026/08/27/qwen38-flash-next-rocm-vulkan-strix-halo/)
  — same model family, same GPU, same 128 GB class machine; source of the load-mode, layer-ladder,
  `-b/-ub` and thread-count observations.
* [llama.cpp on Strix Halo: Vulkan versus ROCm](https://www.soothill.io/blog/2026/08/03/llamacpp-vulkan-vs-rocm-strix-halo/).
* ROCm issue tracker on gfx1151 support status (7.14 as the native-support release).