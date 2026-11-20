# Prompt for the next session (paste as the first message)

---

You are continuing work on the **mai-server gateway** in `/data0/dev/rust/mai-server-vibe`
(crate `gw-server`; catalogue in `staticmodelconfig/static_config_files/`; catalogue tooling in
`/data0/dev/qwen38_flash_next_examination/`; llama.cpp checkout and build trees in
`/data0/inference/llama.cpp/`).

**Read these first, in this order, and do not re-derive what they already measured:**

1. `agentic-state/HANDOFF-NEXT-SESSION.md` — rewritten 2026-11-20. State, vocabulary, the rules **as
   implemented**, the ordered open work, the twelve traps, and the ten-minute verification recipe.
2. `agentic-state/BACKEND_ABSTRACTION_DESIGN.md` — the architecture plan. **§0 vocabulary, §6b
   embeddings, §6c SD is not an engine, §6d why there is no global vulkan/rocm switch, §7 config shape,
   §8c upgrading the engine safely, §8d build trees, §9 the step list, §9b the decisions (all answered
   except one).**
3. `agentic-state/README.md` — what is live there versus `archive/` (archive = evidence, never
   instructions).
4. `/data0/dev/qwen38_flash_next_examination/LLAMA_STRIX_HALO_KB.md` — §3 decode law, §7.13 the
   page-cache/guard diagnostic, §12.2 every measured configuration, §20 the incident log.
5. `AGENTS.md` (working rules, especially §1 memory/ports/teardown and §2 step discipline) and
   `docs/PLAN.md` §2 (decisions; the status block at the top) and `docs/unreviewed-areas.md` §31–§41.

**State you inherit** — branch `chat-model-tracking`; gates `163 + 13 + 43 + 26 (+1 ignored) + 13`,
`cargo fmt --all --check` empty (pinned toolchain 1.98.0); **no untracked files**. Catalogue: 49
profiles = 49 process groups, 106 model ids, 589 `/v1/models` entries; every file carries
`"backend": {"kind": "llama-cpp", "config": {"executable": …}}` — **45 Vulkan, 4 ROCm** (the four
`qwen3.8-flash-next-ud-q4-k-xl-*` profiles). Engine: llama.cpp `b94959a64` (build 12557) in
`build-{vulkan,rocm}-b94959a64d/`; the `dd6b945be` trees and the original `build-*` dirs remain as
rollback. Verified at handover: the Flash-Next 262k profile serves at **~16.8–18.1 t/s** on ROCm and its
slot switch **saves and restores** (3182 tokens, 500 MB blobs).

**YOUR TASK, in this order** (each its own commit, gates green, docs in the same commit):

1. **Verify, don't trust**: run handoff §5 (gates, fmt, `./run_rocm.sh`, `/chat/` 200,
   `journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate` == 0, the alias line), and add the
   deliverable check: `bench_profiles.py --profile qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 --gate`
   (expect ~18 t/s ROCm, no regression).
2. **A3** — `cache_root`: `$XDG_CACHE_HOME`/`~/.cache`, `~/Library/Caches`, `%LOCALAPPDATA%`;
   `--kv-cache-root` + `MAI_KV_CACHE_ROOT`; **always logged at startup**; delete unusable (alias gone,
   unreadable header, other build) and aged entries. Design note §4 and §9-A3.
3. **B1** — `SlotCacheOutPort` + move `KvCacheStore`/manifest/sweep into the llama.cpp engine
   (`inference-backends::llamacpp::slotcache`); 49 store tests travelled. §9-B1. **DONE 2026-11-20**
   (B1a `9133f6d`, B1b `aaa7869`, B1c): the port is `SlotCacheOutPort`, and the gateway has no
   `.slot` / `manifest.json` / `config_key_of` left. **Next: B3, then B2.**
4. **C1** — `EngineLaunch`/`EngineState`: get `LlamaCppConfigArgs`/`LlamaCppProcessState` **out of the
   port signatures** (measured: 239 `LlamaCpp*` refs in gw-server, two of them in traits). §9-C1; it
   depends on B1 because `config_key` moves with the store.
5. Then **B2/B3** (`start(target)`/`stop()`, embeddings arm, `stop()` persists), **C2** (rename;
   acceptance `rg '\bLlamaCpp' gw-server/src` matches nothing outside the loader's `kind` arm) and
   **C3** (a fake engine served through the API routes).

**HARD RULES — each already cost a session** (handoff §4 has all twelve):

* **The profile names its binary.** No `--vulkan`/`--rocm` exists; a launcher passing one only warns.
  Never reintroduce a global accelerator flag or a default engine: `backend` is required and its
  executable is validated at load.
* **`--kv-cache-profiles` is gone** — the slot table is fixed at ten, `slot-1…slot-9` all route.
* **Never bind 8443/11440/11441** for a probe: `--no-https --port 18443 --llamacpp-llm-port 11999
  --llamacpp-embeddings-port 11998`. Kill by the PID you spawned, never by `pgrep -f`. Long runs are
  detached (`setsid nohup … &`), polled, with `trap` teardown (see `tools/probes/p5-0-job.sh`).
* **`load-mode: mmap` with the experts on the GPU is a fault** (Vulkan device loss, ROCm hang). `mlock`
  and `cpu-moe` only; `ALLOW_LARGE_MMAP=1` is the cold-box override. Vulkan cannot run the 16 GiB
  cpu-moe cache at all.
* **`memory-gib` is the MemAvailable a start consumes** (D67). Do not "fix" a refusal by lowering a
  declaration below the GGUF size — D62 refuses that.
* **A refusal is one attempt with its reason in the 503 body** (D68). Do not reopen D70 (B3 borrow),
  D71 (S=1), D72 (stream keys = profile), D75 (aliases share a process), D78 (the borrow lives until
  the child exits).
* **Edit narrowly.** A blanket text replace already corrupted docs and a source file; compile between
  steps and prefer a replayable script over line surgery. `set -o pipefail` plus a non-matching glob
  kills a script silently.
* **Keep a build tree, not a binary** (a 17 kB stub over shared libs with an absolute `RUNPATH`); the
  `ldd` guard must show every `libllama*`/`libggml*` inside the tree (`tools/llama-build/`).
* **Adopt a build with `adopt_build.py`** (it preserves the per-profile backend split), and only after
  `bench_profiles.py --gate` shows no >5 % decode loss on the same backend.
* The shell is `dash`: `source .env` fails silently — use `bash -c 'set -a; . ./.env; set +a; …'`.
  `agentic-state/` is gitignored; `git add -f` only the handoff and the design note. Never `git add -A`.

Report **what** changed, **why**, and **how it was verified** — then stop.