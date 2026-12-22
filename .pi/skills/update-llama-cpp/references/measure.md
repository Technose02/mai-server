# Measuring a build and a config — what to read and what is already decided

## 1. Load gate

Capture the production argv once per profile (`ab.sh <profile> --capture`): the harness starts a
gateway on 18443 with backend ports 11999/11988, asks `/slot-1/api/v1/chat/completions`, and saves
the spawned `llama-server` cmdline to `archive/evidence/argv_<profile>.txt` (also copied to
`data/argv_<profile>.txt`). It also starts the embeddings backend — budget for that load.

`probe-load.sh` runs that argv with a different binary on the arm port (11443) and prints:

| line | read it for |
| --- | --- |
| `model buffer = Vulkan0 (15718 MiB)` | weights in a device buffer: robust on a live desktop (`mlock`) |
| `model buffer = CPU_Mapped` | file pages registered as userptr: fragile under desktop pressure (`mmap`) |
| `offloaded N/N tensors to GPU` | partial offload → the CPU is reading the file pages |
| `using flash attention` / `use mlock = 1` / `kv_cache …` | the flags the config really applied |
| `uma:1 rebar:1 fp16: dot2 bf16:0 fp4:0 warp 64 KHR_coopmat` | Vulkan device capability (Vulkan build) |
| `gfx1151, VMM: no, Wave 32, VRAM 117760 MiB` | ROCm device (VMM: no = the pinned path only) |
| `check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' not found` | GGUF header vs engine mismatch (kolibri-1.1) |
| `amdgpu_vm_validate() failed` / `Not enough memory for command submission` / `vk::DeviceLostError` | device loss — stop, do not retry |
| spinning in context init, never `model loaded` | ROCm `MODE=gpu` on a big model (KB §7.1) — not a candidate |

Zero device lines + `model loaded` + the expected `model buffer` = gate passed. Record
`memory-gib` = the `MemAvailable` delta of that load; it is what a start *consumes* (D67), so it
changes with the build and with the load-mode.

## 2. Build-vs-build

`ab.sh` (the gateway-spawned harness) measures prose and structured decode at temp 0, 200 tokens,
median of 2, plus prefill, and appends `archive/evidence/bench.csv`:
`date,build,executable,profile,arm,decode_prose,decode_structured,prefill_tps,note`.
`previous_row(profile, arm, backend_of(exe))` is the comparison base: newest earlier row for the
**same** profile, arm and backend. `--gate [--max-regression 5]` fails when decode-prose drops more
than that. Read the ledger before appending — a four-row reading of a twelve-row ledger is how a
regression survived a session.

History on this box (from that ledger): flash-next Vulkan 23.08/32.71 t/s prose/structured,
prefill 144.3 at `b94959a64`; ROCm 18.08/18.22 prefill 176.1; the ngram arm of the same profile
21.84/**35.49**; swift15 21.15/20.78 prefill 142.6 (acceptance 0.54185); kolibri-1-q8 41.32/40.04
prefill 271.6. flint, inkling, gsq-rco, byteshaped, ternary have **no rows** — capture a baseline
before any A/B, otherwise the gate has nothing to compare to.

## 3. Depth changes the answer

Prefill measured at depth 8192 reads 257.57 t/s, at depth 24576 reads 199.96 t/s on the same model.
Report the depth with the number (`data/bench-log.csv` has a `depth` column). Shallow numbers are a
different test, not a faster model.

## 4. Tuning grid (one variable per row)

| knob | how | what moved here |
| --- | --- | --- |
| backend | `--executable` swap (Vulkan ↔ ROCm tree) | inkling: Vulkan 1.55× prefill, 1.27× decode vs ROCm. 104 GiB MoE: Vulkan 22.1 vs ROCm 16.9 t/s. ROCm `-lm none` ("pinned"): 16.9 t/s, 111 GiB resident, best prefill 389 t/s |
| load-mode | `--mlock` / `--mmap` / `--no-mmap` | speed identical (16.14 vs 16.05 t/s); only the buffer line differs and `mmap` is what froze the box twice |
| KV types | `-ctk/-ctv f16|q8_0|iq4_nl` | q8_0/q8_0 is the shipped default at ctx 262144; a wider cache costs GiB per token |
| ctx | the alias suffix is the transport: `-max` 262144, `-262k`, `-65k`, `-min` 8192 | KV scales with ctx; a probe of a big model can use a smaller-ctx alias of the same file |
| `--n-gpu-layers` | 99 / 0 (`cpu-moe`) / a split | `cpu-moe` is the only desktop-safe shape above ~60 GiB with mmap |
| threads | `-t 16` / `-t 8` | only for CPU-heavy MoE shapes |
| speculative | `--spec-type draft-mtp --spec-draft-n-max N`, `ngram-simple` | `ngram-simple` +62 % on structured text — shipped (D77) on the mlock 104 GiB slot **only** |
| `--cache-reuse` | 256 (default) / off | prefix reuse, measured on the chat slot |
| request defaults | payload, not process identity (temp/top-k/top-p, `chat_template_kwargs`, `reasoning_effort`) | never a build or config decision |

### The ctx-vs-declaration trap (cost me a refusal, 2026-11-30)

`runtime.memory-gib` is the `MemAvailable` a start consumes **at the profile's own ctx**. A probe at a
smaller ctx needs less, so the ladder refuses a legitimately small run:

```
LADDER: refuse - this load needs ~108 GiB of declaration plus margin; only 115.21 GiB available
```

Pass `--need-gib <n>` (`bench.sh`, `probe-load.sh`, `ab.sh`, `gateway-check.sh`) and, for the arm
server, `--ctx <n>` (rewrites the captured `--ctx-size`). Measured: kolibri-1-q8 declared 108 GiB at
ctx 262144 loaded at ctx 65536 with a 78 947 MiB Vulkan0 buffer and `115.4 -> 37.3` GiB of
`MemAvailable` (≈78 GiB consumed) — it fits a 116 GiB box, it just must not be declared at 262 144.

### Endpoint shapes that bite (verified against the installed tree)

| wanted | endpoint | body field |
| --- | --- | --- |
| token count | `POST /tokenize` | **`content`** (`tools/server/server-context.cpp` — `body.count("content")`), `add_special` |
| completion | `POST /completion` | `prompt` (`{"prompt": "..."}`), not the chat shape |
| chat | `POST /slot-N/api/v1/chat/completions` | `messages` + `model` |

A chat-shaped body sent to `/tokenize` answers `{"tokens":[]}` — it is not an error, it is a silently
wrong measurement. And the gateway needs a moment to bind: a `curl` issued immediately after `setsid`
answers `000` (connection refused), so poll `/health` until it answers (the scripts do).

## 5. Failure shapes

| symptom | cause | action |
| --- | --- | --- |
| `Not enough memory for command submission` + `amdgpu_vm_validate() failed` | `mmap` userptr pages under desktop pressure, or a second GPU stack beside production | stop; `mlock`; one GPU stack |
| `check_tensor_dims: tensor … not found` | GGUF header vs engine (new model class) | check upstream for the fix; do not build a config |
| `Failed to allocate pinned memory` | a shard set that cannot be pinned | `cpu-moe` or a smaller ctx alias |
| hangs in context init, no `model loaded` | ROCm `MODE=gpu` at any ctx | not a serving backend (D52) |
| `error deserializing payload … trailing characters` | chat body passed inline and truncated | write it to a file (`payload()`) |
| gateway answers 503 with a memory reason | the guard refused the load (one attempt, reason in the body, D68) | free memory or a smaller shape — not a bug to retry |
| `/chat/` answers 415 | curl without `--compressed` | header quirk, not a failure |

## 6. Cost per target (weights, so the ladder decides)

| profile | shard set | declared memory-gib | note |
| --- | --- | --- | --- |
| qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 | ~111 GB | 111 | cold-box only; `cpu-moe`/`lowram` variants are the desktop shapes |
| flint-q8-cq8 | ~42 GB | 56 | |
| inkling-2-mini-ud-q8-k-xl-cq8 | ~23 GB (+ mmproj F16) | 29 | multimodal |
| qwen3.8-27b-swift15 / gsq-rco / byteshaped | ~12-13 GB | 25-26 | draft-mtp arms |
| ternary-bonsai-2.5-27b-q2-0-mtp | ~8 GB | 28 | the default chat model |
| kolibri-1-q8 | 77.4 GiB | 108 at ctx 262144 | Kolibri 1.0; 78 GiB resident at ctx 65536 (measured 2026-11-30) |

## 6b. Measured on 2026-11-30 (the run that tested these scripts)

| row | build | depth | result |
| --- | --- | --- | --- |
| ternary-bonsai decode prose / structured | `b94959a64` (pinned) | 24576 | 19.18 / 32.78 t/s, pp 140.4 |
| same | `9a278b02b8` (b12855) | 24576 | 21.96 / 34.25 t/s, pp 142.4 — **+14.5 %** |
| same | `bf062c6018` (b12858, tip of that hour) | 24576 | 21.97 / 34.50 t/s, pp 138.9 — −0.9 % vs b12855, gate passed |
| same, `-ctk/-ctv q4_0` | `9a278b02b8` | 24576 | tg 18.46 (+1.7 %), pp512 195.31 (**−12.3 %**), pp8192 183.57 (−15.5 %) → keep `q8_0` |
| same | `808d1fed52` (b12863) | 24576 | 22.07 / 35.30 t/s, pp 142.3 — **+1.1 %**, gate passed; adopted |
| kolibri-1-q8 pp512 / tg64 | `b94959a64` (b12557, pinned) | 2048 | 1041.34 / 38.91 t/s |
| same | `9a278b02b8` (b12855) | 2048 | 1044.92 / 39.14 t/s — +0.6 % (noise) |
| same | `bf062c6018` (b12858) | 2048 | 1039.33 / 38.60 t/s — parity |
| same | `808d1fed52` (b12863) | 2048 | 1044.29 / 39.83 t/s — +1.1 % |

A catalogue edit needs **no rebuild**: the directory is resolved at compile time
(`gw-server/src/main.rs:495-496`) but `staticmodelconfig::load_profiles` reads the JSON at run time —
verified: a `gw-server` binary built 07:23 spawned the newly pinned `build-vulkan-808d1fed52` after
`adopt.sh` at 10:58 (`spawning llama-server with command: program: …/build-vulkan-808d1fed52/…`).

Reading: the b12855 step is what gains 14 % on bonsai and nothing on kolibri (its decode is dense-expert bound, not attention-shader bound); the next two tips are neutral on both shapes.
A tip that only refactors `ggml-vulkan` flash-attention shaders is expected to be neutral; adopt it
for the fix, not for a number.

## 6c. Build lifecycle and fork pins

* `builds-audit.sh` writes `data/build-status.tsv` (tree, build, backend, size, pinned-by, status).
  IN-USE = a catalogue executable points into it · `data/forks.tsv` names its commit · a running
  backend uses it. Everything else is `YOUNG(<age>d)` or `ARCHIVE-CANDIDATE(<age>d)`.
* `--archive [--min-age-days N]` moves candidates to `/data0/inference/llama.cpp-archive/` (sibling of
  the llama.cpp tree, so no catalogue path can reach it), appends `data/build-archive.tsv`, rescans, and
  prints a NOTICE. It refuses referenced/running trees and never deletes — the maintainer does that.
* Keep a tree for one cycle after repointing the profile that used it: it is the rollback target.
* Archiving a build is not a KV risk for other profiles: the startup sweep only drops blobs whose
  `llama_build` matches no *pinned* build, and an archived tree is by definition unpinned.
* `fork-build.sh` / `fork-check.sh` handle the PR-pinned case: fetch into `refs/forks/<user>/<branch>`
  (no branch, no HEAD move), versioned build, marker string for migration detection
  (`src/models/kolibri1.cpp:n_layer_dense_lead` for kolibri-1.1).

**Multi-test `llama-bench` runs can lose the Vulkan device.** Measured on kolibri-1.1 (b12572): two of
four invocations that ran `PP=512,2048,8192` in one process died with `vk::DeviceLostError` /
`vk::Queue::submit: ErrorDeviceLost`, while every single-test run and the serving `llama-server` were
fine. One PP per invocation on the 74 GiB shape, and re-run before believing a prefill delta
(same command, depth 0: 984.15 vs 657.82 once).

## 7. Decisions this skill must not re-open (from docs/PLAN.md)

> **ROCm 10.2 note (2026-12-21):** the box now runs ROCm 10.2.0 with native gfx1151 support and
> `amd-ttm` unified memory. All ROCm numbers and failure shapes below (D52, `MODE=gpu` hangs, fatal
> `mmap` + GPU experts) were measured on ROCm 7.2.4 and must be re-measured on a fresh
> `build-rocm-<sha10>` before they are used to reject or accept ROCm. Never set
> `HSA_OVERRIDE_GFX_VERSION` on 10.2 (native gfx1151).

- Vulkan for LLM serving; ROCm is not a serving candidate (D52) — keep it only for prefill-heavy work
  (provisional until re-measured on ROCm 10.2).
- `mlock` default for GPU-offloaded slots; `mmap` + GPU experts refused (> 60 GiB Vulkan; ROCm fatal
  observation from 7.2.4) — `ALLOW_LARGE_MMAP=1` is the operator's deliberate cold-box override.
- No wall-clock timeouts on load/save/restore; a refusal is attempted once with its reason (D20/D68).
- `slots.count` stays S=1; a stream-key registry, if ever built, is keyed by slot (D70-D72).
- Do not re-add the eager SD restore in `stablediffusionrouter.rs`; the pool guard lives until the
  `sd-cli` child exits (D51/D78).
- Adoption is a separate commit from the measurement. **No rebuild is needed** for a repoint (measured
  2026-11-30, see §6b), but the operator restarts `./run.sh` when he wants the new state to serve.
- A fork build (a profile pinned to a PR head) never outlives its reason: `fork-check.sh` runs first in
  every cycle and the profile moves to mainline the day the support merges.
- A build tree is **moved, not deleted**, once nothing references it (`builds-audit.sh --archive` →
  `/data0/inference/llama.cpp-archive/`); the maintainer removes it later. Report the moves.
