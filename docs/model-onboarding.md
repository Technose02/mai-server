# Onboarding a model: engine, memory, speed, backends

**The off-catalogue shelf:** anything under `static_config_files/archived/` is ignored by every
loader, analyzer and skill — running, inventory, llama.cpp updates. Moving a file there is the way
to take a profile out of service.

The procedure this repo uses when a model enters `staticmodelconfig/static_config_files/`, and the
measurements that decide each field of the file. It came out of D81 (Inkling 2 Mini, 2026-11-24), where
every step had to be discovered; D82 wrote it down so the next model is a checklist instead of an
investigation.

Three questions decide a new profile, in this order:

| question | decided by | ends up in |
| --- | --- | --- |
| **Can the engine load it?** | the GGUF header vs the engine tree | `backend.config.executable` |
| **What does it cost?** | `MemAvailable` before/after a real start | `runtime.memory-gib` |
| **How fast, on which backend, at what depth?** | `llama-bench` with the profile's own flags | `runtime.*`, and the backend choice |

Harnesses: [`tools/probes/gateway-load-probe.sh`](../tools/probes/gateway-load-probe.sh),
[`tools/probes/bench-build.sh`](../tools/probes/bench-build.sh),
[`tools/probes/mkpayload.py`](../tools/probes/mkpayload.py) — all bounded jobs (`trap` teardown, hard
`timeout`, they print `CLEAN`), because a probe left running starves the operator's own model
(AGENTS §1 D).

---

## 1. Read the file, not the model card

The GGUF header is the only authority about loadability. Dump it with the build tree's own tool —
a hand-written GGUF reader desyncs, because llama.cpp writes an array as element type (`u32`) **then**
count (`u64`), `ggml/src/gguf.cpp:583-587`:

```bash
/data0/inference/llama.cpp/build-<backend>-<sha>/bin/llama-gguf <file>.gguf r n   # keys, n_tensors, tensor names
```

Check four things:

* **`general.architecture`.** Every arch-specific key is prefixed by that string
  (`inkling2_loop.block_count`, not `inkling2.block_count`). `staticmodelconfig/src/model/ggufmeta.rs`
  reads `{arch}.block_count` / `…embedding_length` / `…context_length` generically, so **a new
  architecture needs no Rust change** as long as the prefix matches what the engine registered.
* **`block_count` vs the tensor indices that exist.** A mismatch means the file uses a layout the
  engine does not know. This is exactly what nearly shipped: unsloth's root
  `Inkling-2-Mini-UD-Q8_K_XL.gguf` says `block_count 48` but ships tensors only up to `blk.23`, has
  `inkling2.loop.core_start/core_end`, and no `blk.N.loop_msg_query` — mainline answers with
  missing-tensor errors, and **renaming the file cannot fix it**. The same weights in
  `Mainline_Support/` are `inkling2_loop` with 744 tensors including the loop tensors
  (`loop_msg_query {2304,4}`, `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`). Lesson: **a repo can ship one
  model in two layouts**; find out which one you downloaded before anything else.
* **The tensor names against the model class.** `src/models/<arch>.cpp` lists what `create_tensor()`
  expects; diff that list against the dump. A missing name is an engine-version problem, not a
  quantization problem.
* **Quant histogram.** Counts per type tell you what the kernels will see. Inkling 2 Mini Q8_K_XL:
  374 `f32` + 330 `bf16` + **40 NVFP4** (the expert matrices). Cross-check those types against the
  device's capability line (§4).

Two traps that cost time here:

* `.gguf_file` — unsloth's suffix is deliberate ("so that tools listing this repo do not mix the two
  layouts"; their README says rename after download). The loader ignores extensions; the file was
  renamed to `.gguf` on 2026-11-24 for consistency, and the profile points at the renamed path.
* A **split GGUF's shard 1 is ~10 MB of metadata** (AGENTS §3). Size a model by its whole shard set,
  never by the file the config points at.

## 2. Decide the engine before downloading the weights

Ask: does the pinned build know this architecture?

```bash
ls /data0/inference/llama.cpp/src/models/ | grep -i <arch>            # checkout
git -C /data0/inference/llama.cpp log --oneline -- src/models/<arch>.cpp   # when it landed
grep -n "create_tensor" /data0/inference/llama.cpp/src/models/<arch>.cpp   # what it demands
```

If it does not, the profile needs a **newer engine**, and adopting it is a decision, not a side
effect. D81's rule: build the new tree, point **the new profile** at it, and leave the rest on their
pinned build — 122 Vulkan/OpenCL commits between `b94959a64d` (build 12557, the other 49 profiles)
and `af5c58347f` (build 12679) is its own measured pass. The per-profile `executable` is load-bearing:
`inference-backends/src/llamacpp/mod.rs:96` spawns exactly that path, and a missing binary fails
**when the profile is loaded** — nothing validates it at startup.

Build a versioned tree with the canonical scripts (worktree-based: they never touch the checkout, never
rebuild in place, and append a row to `/data0/inference/llama.cpp/builds.csv`):

```bash
cd /data0/inference/llama.cpp && ./build_vulkan_versioned.sh --no-fetch <sha10>   # → build-vulkan-<sha10>
cd /data0/inference/llama.cpp && ./build_rocm_versioned.sh   --no-fetch <sha10>   # → build-rocm-<sha10>
```

`--no-fetch` when you already fetched the ref; without it the script fetches tags first. Exit 0 means
the tree exists and is complete, exit 2 means it exists but has no `bin/llama-server` — remove it and
re-run. Both scripts print the two follow-up commands for a catalogue-wide pass
(`bench_profiles.py --argv-file … --executable …`, then `apply_profile_configs.py --executable …`) —
see §6.

Also check the **upstream PR history**, not just the file's existence: `inkling2.cpp` landing was not
enough, it needed #32694 *and* #32704, because without the latter the second and third pass through the
looped layers lose the per-expert NVFP4 scales (unsloth measures perplexity 130 instead of 7.65). A
build that "loads" a model can still be wrong about it.

**A model class can be newer than the build the catalogue already pins.** Qwen4-35B-A3B (D90) is
`qwen4exp`, and the `qwen4` model class landed in PR #33626 (`74e7f4465`). String-scanning each pinned
`libllama.so` showed `build-vulkan-59b716523f` (b12973) carries `qwen4` *and* `qwen4exp`, while
`ee4671584c`, `5f4d222898` and `08dc1cea9e` carry only `qwen4exp` — so the profile had to pin
`59b716523f`, the tree the rest of the current catalogue already uses. The check is one `grep`:

```bash
strings -a /data0/inference/llama.cpp/build-vulkan-<sha>/bin/libllama.so.1 | grep -oE '^qwen[0-9]+[a-z0-9_]*$' | sort -u
```

A model that *loads* is not a model that *answers correctly* (the Inkling lesson above) — but a model
whose arch string is absent from the binary will not load at all, so check the arch string first.

## 3. Prove the load through the gateway, on a bounded job

`tools/probes/gateway-load-probe.sh` starts a spare-port gateway (`--no-https --port 18443`, backend
ports 11999/11988 — AGENTS §1 rule A: a gateway reaps orphans by binary + backend port, so a probe must
never use the ports another instance serves), loads the profile by alias, sends one request, prints the
`MemAvailable` delta, greps the load lines, tears the group down and prints `CLEAN`.

Flags that are easy to get wrong:

* `--override-host-ip 127.0.0.1` **and** an explicit `--api-key`: a gateway not bound to localhost
  without `--api-key` mints a **random** key (`gw-server/src/main.rs:876-895`), and every request then
  answers 401 from `securitymw`.
* Send bodies as files (`curl -d @payload.json`). Inlining a 50 KB body through a shell substitution
  produced `error deserializing payload (expected json object): trailing characters at line 1 column
  54766`.
* `--no-default-embedding-startup --no-chatui-model-ensure --memfree-reserve-gib 6` unless the probe is
  about loading those models on purpose.

What the load log answers, and why each line matters:

| line | what it settles |
| --- | --- |
| `Vulkan0 model buffer size = 20913.27 MiB` / `CPU_Mapped` | **buffer placement**: `Vulkan0` = device buffer (robust), `CPU_Mapped` = userptr file pages (fragile under desktop pressure, the two freezes of D55). `mlock` gives `Vulkan0`. |
| `offloaded 49/49 layers`, `type nvfp4: 40 tensors` | the quant types the backend accepted, and that nothing fell back to CPU |
| `non-SWA 262144 cells: 4352.00 MiB`, `SWA 1536 cells: 127.50 MiB` | what context actually costs (§5) |
| `n_ctx_slot = 65536` | the alias codec resolved the ctx suffix as intended |
| `loaded multimodal model, '…/mmproj-F16.gguf'` + `W cache_reuse is not supported by multimodal, it will be disabled` | vision is wired; prompt-cache reuse is silently off for that profile |
| `W chat template supports preserving reasoning, it is enabled by default` | answers may arrive in `reasoning_content` with `content` empty — a caller-side trap |
| `W ggml_vulkan: Failed to allocate pinned memory` | seen twice per inkling load; load still succeeds (§7, unreviewed) |

Never judge a load from the log alone: `free`/`/proc/meminfo` and the buffer line are the evidence.

## 4. Backend choice: measure, do not inherit

Policy D52 says Vulkan for LLM serving on this box, and it is worth re-checking per model, because that
policy came from a 104 GiB model. Two facts to know first:

* The HIP backend has **no kernels of its own** — `ggml/src/ggml-hip/CMakeLists.txt:60-74` globs
  `../ggml-cuda/*.cu`. So "ROCm supports X" means "the CUDA source compiles on ROCm", and
  device-gated features (`BLACKWELL_MMA_AVAILABLE`, etc.) have no device code on `gfx1151`. NVFP4 at
  `af5c58347f` appears only in `common.cuh` / `convert.cu`.
* The device capability line says what the driver offers. Vulkan: `uma: 1 | rebar: 1 | fp16: dot2 |
  bf16: 0 | fp4: 0 | warp size: 64 | matrix cores: KHR_coopmat`. ROCm: `gfx1151 (0x1151), VMM: no,
  Wave Size: 32, VRAM 117760 MiB`. With `fp4: 0` and `bf16: 0` the 40 NVFP4 and 330 BF16 tensors are
  dequantized, not MMA'd — which is a reason to compare quants, not only backends.

Measured for Inkling 2 Mini Q8_K_XL, same build (12679), same flags, **live desktop** (gnome-shell +
firefox + compositor holding the GPU), `-d 24576`:

| backend | load mode | pp512 | pp2048 | pp8192 | tg128 |
| --- | --- | --- | --- | --- | --- |
| Vulkan | `mlock` | 199.96 | 200.26 | 191.12 | **15.38** |
| ROCm | `mlock` | 133.12 | 130.16 | 122.19 | 12.16 |
| ROCm | `none` (pinned) | 133.84 | 129.93 | 121.76 | 11.69 |

Vulkan wins **1.55× prefill, 1.27× decode**, and ROCm's historical fast path (`-lm none`, the one that
beat Vulkan on the 104 GiB MoE) is *not* faster here. ROCm also did **not** hang at context init for a
21 GiB model — the D64 hang belonged to `mmap` + GPU experts on the 104 GiB shape, so do not read a
hang as a backend property without re-testing at the actual size.

Rules that keep a comparison honest:

* **One variable per run.** Build, load mode, cache types, `fa`, `ngl` — change one, run again.
* **Serial runs.** A second GPU stack alongside the live backend is the measured device-loss scenario
  (AGENTS §1 C).
* **Match the profile's flags**, or the number belongs to a configuration nobody runs: `-ngl 99`,
  `-fa on`, `-b 2048 -ub 512`, `-ctk/-ctv` = the declared cache types, `-lm` = the declared load mode,
  `-t 16`.
* **Depth is part of the number.** `llama-bench -d <depth>` puts the KV cache at a real position;
  Vulkan pp512 at `d 8192` is 257.57 vs 199.96 at `d 24576` — a shallow benchmark flatters a model whose
  full-attention layers pay per position.
* `llama-bench` prints only the device lines on stderr; get buffer/tensor/KV lines from
  `gateway-load-probe.sh`.
* Cleanup by exact process name (`pkill -9 -x llama-bench`). A `-f "$(basename "$EXE")"` pattern matches
  the probe script's own command line, so the trap kills the script: exit 137, no `CLEAN`.

Through the gateway (the shape a client sees): pp 257.7 t/s on an 11 573-token prompt, tg 14.11, then
14.81 with 11 057 tokens cached; pp 287.4 / tg 14.9 on a 2 022-token prompt at ctx 65536; pp 57.0 / tg
16.5 on a 31-token prompt. A 640×640 PNG is described correctly (`mmproj-F16`, pp 208.1 / tg 15.88).

## 5. `memory-gib` is the `MemAvailable` a start consumes (D67)

Measure it, don't derive it: `gateway-load-probe.sh` prints `MemAvailable` before and after, with the
desktop running. `MemFree` is not the number, and neither is the weight size — the loader streams the
file through the page cache while the driver allocates KV, activations and the mmproj.

Inkling 2 Mini: **26.70 GiB** (ctx 131072 alias) and **30.10 GiB** (ctx 65536 alias) on a live desktop,
28.54 GiB on a quiet box → declared **29**, with the spread recorded in §42. The reserve
(`--memfree-reserve-gib`) is separate and stays 8 in production.

Context is cheap for a windowed model, and that changes the file's shape. 40 of Inkling's 48 cache
slots are SWA at window 1024, and master computes the windowed cache as
`size_swa = PAD(min(n_ctx, n_swa + n_ubatch), 256)` (`src/llama-kv-cache-iswa.cpp`) — **1536 cells ≈
127.5 MiB at any context**. Only the 8 full-attention slots pay: 4352 MiB at 262144. So one profile at
`ctx-size 262144` plus the alias suffixes covers every window: `staticmodelconfig/src/model/contextsizeawarealias.rs`
maps `-max 262144 / -large 131072 / -moderate 65536 / -small 32768 / -tiny 16384 / -min 8192`, clamped
to the profile's `ctx-size` (D62). pp/tg measured identical at equal prompt length on 262144 and
131072 — **the context flag costs memory and headroom, not speed.**

Load-mode policy is unchanged and not negotiable: `mlock` wherever the shard set fits pinned (≤ ~60
GiB), `cpu-moe` when it does not, `mmap` + GPU experts refused (D60/D64).

## 6. Comparing llama.cpp versions across the catalogue

The question "would build 12679 be better for the other 49 profiles?" is a measurement task, not an
edit. Method, per profile:

1. Capture the argv the gateway spawns for that profile (`tools/probes/p33-coldbox.py` already does
   this: it starts a spare-port gateway and records the production argv).
2. Bench that argv on the pinned build and on the candidate with `tools/probes/bench-build.sh`
   (or `/data0/dev/qwen38_flash_next_examination/bench_profiles.py --argv-file <argv.txt> --executable
   <build>/bin/llama-server`, which the versioned build scripts print as their follow-up).
3. Compare pp and tg at a realistic `-d`, plus the `MemAvailable` delta per start, then — and only then
   — rewrite `backend.config.executable` in bulk (`apply_profile_configs.py --executable …`).
4. Keep the row honest: same model file, same flags, one build per run, production backend stopped.
   `/data0/inference/llama.cpp/builds.csv` is the ledger of what exists —
   `date,sha,backend,path,"version: 1.0.0-dev (build 12557, commit b94959a64)",bytes` — so read it
   before assuming a build's identity (`b94959a64d` = 12557, `af5c58347f` = 12679, `dd6b945be2` = 12315
   at `0.9.0-dev`).

**Queued (operator, 2026-11-24): this pass is not run yet.** It is the open task in
`agentic-state/HANDOFF-NEXT-SESSION.md`; the inkling profile ships on 12679 while the other 49 stay on
`b94959a64d` (45 Vulkan + 4 ROCm) until it says otherwise.

## 6b. A profile mainline cannot load yet: the fork pin, and the build lifecycle

When the model's architecture exists upstream only inside an **open PR**, the profile is pinned to a
build of that PR's head. This is the one legitimate exception to "a profile pins a tree the update
cycle produced" (kolibri 1.1, PR #32891, `build-vulkan-5f4d222898` / `b12572-5f4d22289`):

1. **Fetch without moving anything.** `git -C /data0/inference/llama.cpp fetch --no-tags <fork-repo>
   '<branch>:refs/forks/<user>/<branch>'`. This creates a ref, no branch, and leaves `HEAD`/`master`
   where the operator left them — the versioned build script then builds `build-<backend>-<sha10>` from
   the ref like any other commit. Never merge, never `git pull`, never repoint another profile at it.
2. **Record the trigger for migrating away.** `data/forks.tsv` in the skill holds profile · repo ·
   branch · ref · commit · why · marker (`file:string`, e.g. `src/models/kolibri1.cpp:n_layer_dense_lead`).
   The marker is what makes the migration detectable when the merge arrives rewritten rather than
   fast-forwarded.
3. **Check it first, every cycle.** `fork-check.sh` (skill) tests `merge-base --is-ancestor <commit>
   origin/master` or greps the marker in `origin/master`'s copy of the file. `MAINLINE-READY` (exit 3)
   blocks the cycle: build mainline, load gate, A/B, `adopt`, delete the row, archive the fork trees.
4. **Say it as FORK-PINNED in the report**, with the migration condition — never as an upgrade.

**Build trees are book-kept and moved, never deleted.** `builds-audit.sh` classifies every
`/data0/inference/llama.cpp/build-{vulkan,rocm}-*` as IN-USE (a catalogue executable points into it, a
`forks.tsv` commit names it, or a backend runs from it) or `YOUNG` / `ARCHIVE-CANDIDATE`, and
`--archive [--min-age-days N]` moves the dead ones to `/data0/inference/llama.cpp-archive/` — a sibling
directory no catalogue path can reach — appending `data/build-archive.tsv`. The maintainer removes them
later; the tool never does. Keep the tree a profile was just moved off for one cycle as a rollback
target. Archiving is KV-safe: the startup sweep only drops blobs whose `llama_build` matches no
*pinned* build, and an archived tree is by definition unpinned.


## 7. What a new profile file must say

* **Only what differs.** The knobs that are constant across the shipped catalogue are serde defaults in
  `RuntimeParams` (`jinja` true, `flash-attn` on, `n-gpu-layers` 99, `batch-size` 2048, `ubatch-size`
  512, `cache-reuse` 256). Setting one explicitly is how a genuine exception stays visible.
* `capabilities` are derived when absent; add `mmproj-path` for vision and `lora-path` for a LoRA (and `lora-scale` when the card calls for a non-default strength — e.g. AtomicChat Muse Glimmer applies at 1.1; at 1.0 it loads but has no censoring effect)
  adapter (`--lora` is passed to llama.cpp; the adapter path is part of the process group key and
  of the KV-cache config key, so a LoRA variant never shares a process or a saved KV with its base). `vocab-type` is explicit for a
  BPE model (`tokenizer.ggml.model = gpt2` → `2`).
* `request-defaults` are payload defaults (temperature/top-k/top-p/min-p/penalties), never process
  identity; sampling comes from the model card (`general.sampling.*`). `reasoning` / `reasoning_budget`
  stay process flags because llama.cpp has no other way — a template `effort_map` is a payload thing, so
  expose it as aliases (inkling: `none 0.0 / low 0.2 / medium 0.7`, unset 0.9).
* The ctx suffix in the alias name **is** the transport for context size (§5, D19) — keep it.
* `memory-gib` from §5. Aliases from §5 and the template.
* Docs change in the same commit: a `docs/PLAN.md` decision entry, a `docs/unreviewed-areas.md` section
  naming what was **not** verified, README if the surface changed (`tools/probes/README.md` if a new
  harness shipped).
## 8. Learnings this session added, in one line each

* Two layouts of one model in one repo: read the header before you trust the filename.
* An engine that loads a model is not an engine that loads it *correctly* — check the PR chain.
* The `.gguf_file` suffix is a listing hint, not a loader requirement; rename after download.
* `fp4: 0 | bf16: 0` in the device line means the quantized tensors are dequantized: compare quants.
* Depth changes every number: report pp/tg **with** the `-d` they were measured at.
* Bench flags must equal profile flags, or the table is fiction.
* `cache_reuse` is disabled by multimodal — a profile that declares it gets it silently.
* A probe's teardown must match process names exactly, or the trap kills the probe instead.
* Payloads go in files, not shell substitutions.
* A per-profile `executable` is only checked when the profile loads: a typo is a runtime 500, not a
  startup error.

## 9. Still unverified for Inkling 2 Mini

See [`unreviewed-areas.md`](unreviewed-areas.md) §42: which NVFP4 kernel actually runs, whether
Q4_K_XL is better than Q8_K_XL here, the cause of the two `Failed to allocate pinned memory` lines, KV
save/restore of an `inkling2_loop` context (the loop control tensors are not in the blob), the effort
aliases as behaviour, and whether `memory-gib 29` holds under a heavier desktop.
