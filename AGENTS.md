# AGENTS.md — how to work in this repo

Read this before touching anything. It exists because a slot twice OOM-killed the production
`llama-server` from this tree, and because the work is done in small verifiable steps against a
design doc, not ad hoc.

Authoritative documents, in reading order:

| file | content |
| --- | --- |
| `agentic-state/PROGRESS.md` | task list, exact current step, resume recipe |
| `docs/kv-cache-slots.md` | KV-cache slot design (§4 routing, §5 slots, §10-13 flags/policy, §17 phases) |
| `docs/PLAN.md` | decision log D1-D82 (no D34) + the OPEN lines, §3.1 API compatibility contract, measured results (§3's `/slot/…` paragraph is the pre-slot design — superseded by D23 and the status block's DROPPED line) |
| `docs/llamacpp-runtime-audit.md` | why the runtime looks the way it does (evidence) |
| `docs/model-onboarding.md` | **adding a model**: GGUF header vs engine compatibility, versioned builds, how `memory-gib` is measured, how builds/backends/quantizations are compared (harnesses in `tools/probes/`) |
| `docs/unreviewed-areas.md` | what is **not** verified |
| `README.md` | operator-facing surface, flags, behaviour |

`agentic-state/` is gitignored working state: it is written for the *next* session, which has no
memory of this one. Never commit it, never delete it. `PROGRESS.md` is the **only** live handoff;
`SESSION-LOG.md` is append-only history (one row per step: what, why, how it was verified) and
`README.md` in that directory says what is live and lists `archive/` — the closed review reports
and the step sketches that shipped. Nothing in `archive/` is an instruction; when a report closes,
its findings move to `docs/unreviewed-areas.md` and its decisions to `docs/PLAN.md` first.

---

## 1. Free memory decides — not process names

Ryzen AI MAX+ 395 / Radeon 8060S, 124.9 GiB unified memory, **no separate VRAM** (GTT is the pool,
~115 GiB). Weights, KV cache, the desktop, rustc and any second backend draw from that one pool; when
it runs out the kernel picks a victim by size and `oom_score_adj`, and the resident model is normally
the biggest thing there.

Nothing in this section is conditional on *whether* a `gw-server`/`llama-server` is running. It is
conditional on **how much memory is free** and **how much the thing you want to start needs**. Two
independent checks:

**A. Port identity — always, regardless of memory.** A gateway reaps orphaned backends by *binary +
backend port*: a second instance whose `--llamacpp-llm-port` / `--llamacpp-embeddings-port` match a
live one **terminates that live backend**. So a probe never uses the ports another instance serves
(default 11440/11441) — it takes spare ones (`--llamacpp-llm-port 11999
--llamacpp-embeddings-port 11998`). Free RAM does not make this safe; it is an identity problem.

**B. Headroom — the ladder below.** Add up what the new process will load (its model, its KV cache)
and compare with `available`. **The gateway does this itself now** (D59): every profile declares
`runtime.memory-gib` = the `MemAvailable` its start consumes, the guard refuses with a `503` when
`memory-gib + --memfree-reserve-gib` does not fit, and it drops the target model's page cache first
(D58). Two shapes are refused outright, because they cost three desktop sign-outs: **`load-mode: mmap`
with the experts on the GPU** — above 60 GiB on Vulkan (D60), at any size on ROCm where it hangs at ctx
init (D64); `ALLOW_LARGE_MMAP=1` is the deliberate cold-box override. `mlock` and `cpu-moe` are the only
desktop-safe modes.

Sizes to plan with on this machine: flash-next IQ4_XS 93.7 GB weights / ~110 GiB GPU-side, `swift15`
~10 GB, `bge-m3` 1.2 GB, `sd-cli` + krea-2 measured **fatal at 17 GiB available**.

```bash
free -g | awk 'NR==2{a=$7} NR==3{printf "available %d GiB, swap used %d/%d GiB\n", a, $3-$4, $2}'
```

| available | builds and mock tests | starting something that loads weights |
| --- | --- | --- |
| **≥ 40 GiB** | everything, including `--all-targets`, examples, `cargo test … -- --ignored` | yes if it fits with margin: a second gateway with a small model, an `sd-cli` example, `run_krea2_job_works` — spare ports per rule A, and leave ≥ ~10 GiB spare |
| **12-40 GiB** | everything except a release link | only small ones that fit twice over (`bge-m3` 1.2 GB, `swift15` ~10 GB with care); nothing from the 90 GB class, no sd-cli |
| **< 12 GiB** or swap ≥ 90 % | check / test the crates you touched, `-j 4` | nothing — finish the edit, run the cheap gates, tell the operator what you wanted to measure |

Compiling is *never* the constraint: the workspace is mock-based (`chat_ui_integration.rs`: "mocks
(zero RAM, no llama-server processes)"), `cargo check --workspace --all-targets` is seconds when warm,
and the whole gate set in § 4 costs ~1-2 GiB peak — measured green with 16 GiB available.

What **was** fatal: `cargo test --workspace --lib` execing `sd-cli` (krea-2) at 17 GiB available,
which is why that test is `#[ignore]`d. Note that `cargo test --workspace` reaches every crate's tests
and `cargo run -p … --example …` runs a real generator — both are ordinary commands whose cost is a
model, so the ladder is what makes them safe, not a ban.

**C. GTT — the pool `free` cannot see.** The ladder above measures system RAM. On this
unified-memory machine the binding resource for a *second backend* is the ~115 GiB GTT pool,
which the resident backend's weights/KV/activations/driver state already draw from and which
`free -g` does not report. Measured failure mode (2026-11-01, `unreviewed-areas.md` §22):
production on `build-vulkan` lost its device (`radv/amdgpu: Not enough memory for command
submission` → `vk::DeviceLostError` → SIGABRT) while a 92 k-token prompt was re-prefilling —
and the 3.2e probe had run a *second, different* GPU stack (`build-rocm`) alongside it hours
earlier. Standing rules (full analysis in §22):

* A probe uses the **same llama.cpp build as the production backend currently serving**
  (check `pgrep -a -f llama-server` first; the active build is standing state in
  `agentic-state/PROGRESS.md`) — never a second, *different* GPU stack while production is live.
* Prefer running any weights-loading probe with the **production backend stopped**
  (the operator's call). If it must run alongside: minimal GPU-side footprint — a smaller-ctx
  alias of the same model (KV scales with ctx) and no `--cache-ram`.
* `free -g` ≥ the rung is **necessary, not sufficient** for "starting something that loads
  weights".

Optional hardening: `printf -- -900 > /proc/$!/oom_score_adj` in `run_*.sh`, so a process that
overreaches kills itself instead of the model.

**D. A live probe is a bounded dispatched job — never a background process the slot leaves running.**
Started inside one tool call, with its own `trap` that kills the gateway's process group and any
`llama-server` serving the *probe* ports, and a `timeout` hard cap: **5 minutes maximum**, the tool call
returns only after the job has printed `CLEAN` (no `gw-server`, no probe-port backend) and a post-call
sweep has confirmed it. The reason is measured, not theoretical: on 2026-11-11 a probe gateway plus its
12 GB backend were left running while the slot kept working, and the operator's own driving model
starved to ~0.8 t/s. `free -g` says how much room there is; it says nothing about who is *using* it
while you type. A fire drill of the teardown (gateway up, no request sent, group-killed) runs before
any weights move. Working harnesses: `tools/probes/p5-0-job.sh` (the 133 s P5.0 job, `timeout` never
fired) and `tools/probes/gateway-load-probe.sh` (the generic one: any profile through the gateway on
spare ports, printing the `MemAvailable` delta, the load lines and `CLEAN`) — both tracked.

## 2. Step discipline

* One step per commit, message prefix `P3 step N: …` for a step; the commits a step leaves behind
  (`docs:`, `fix:`, `review:`) carry that prefix instead — both shapes are in the history and both
  are fine. Every commit green: the gate set is § 4, there is no script to run.
* Small commits. Report **what** changed, **why**, and **how it was verified** — then stop.
* Docs change in the same commit as the behaviour they describe (PLAN status block, README
  surface/flags, `unreviewed-areas.md` for new findings).
* **`cargo fmt --all --check` is a gate** (operator decision 2026-11-16: pin the toolchain, then do
  the repo-wide pass once). `rust-toolchain.toml` pins `rustc 1.98.0` + `rustfmt 1.9.0-stable`, the
  whole tree was formatted in one commit, and **the check must stay empty** — measured clean over 14
  files/39 hunks, then 0. Within a feature change still format only the files you touch; a repo-wide
  reformat is its own commit, and re-pinning the toolchain (which can change rustfmt's opinion) is an
  operator decision, never a side effect of `rustup update`.
* Never `git add -A`: `agentic-state/` is gitignored on purpose, and so are the root harness dumps
  (`latest_checkpoint.jsonl`, `not-yet-finished.jsonl`) since 2026-10-26. The rule still matters —
  it is what keeps a *tracked* accident (someone else's in-progress `static_config_files/*.json`
  edit, say) out of the index.
* No timeouts, guards or refactors the operator did not ask for. No scope creep. Decisions already
  in `docs/PLAN.md` (D1-D35, plus the OPEN lines) are not reopened without asking.
* Verify before asserting: read the installed source / `--help` / `/proc` / sysfs / the live logs /
  the upstream llama.cpp tree (`/data0/inference/llama.cpp`, build 11829 = commit 184f65360). Not
  blog posts, not comments, not memory. If a previous claim of yours turns out wrong, say so plainly
  with the evidence — that has happened here more than once.

## 3. Facts that must not be re-learned

* Exactly one `llama-server` (`--parallel 1`, `id_slot 0`); a model switch is stop + start.
* **The slot table is fixed at ten and every slot routes** (`slot-1`…`slot-9`; the chat slot has no URL,
  D43). The `--kv-cache-profiles` flag is **gone** (2026-11-19) — there is no count to configure, so no
  launcher passes one and `/{profile}/…` is always `/{slot}/…` with all nine live.
* **Stable diffusion borrows the pool — P6.1/P6.2 landed 2026-11-14 (D51).** `/api/sd/{config}` (the only
  SD route, root-only) spawns `sd-cli` per request, which needs the whole pool, so the route **borrows**
  it: one `ModelsServiceInPort::borrow_pool_for_render` takes the D40 activation lock **as an owned guard
  moved into the response body**, saves the running slot's KV, stops **both** backends and clears the
  KV claims. The restore is deliberately **lazy** — the next chat request reloads and restores through the
  §9 case table, because `process_prompt` returns while the job is still streaming (§29b). **Only one
  render at a time** and no LLM may load during one (a chat request waits on the same lock — §29d). Do
  **not** re-add the commented-out eager restore in `stablediffusionrouter.rs`: that was the bug. Measured:
  a 2.5 k-token chat context survived a full render (save → render → reload → `kv-restore: restored 4487
  tokens`, only 517 re-prefilled), two concurrent renders serialized, 0 device errors. `KV-LOSS C3` is
  closed; the open questions (a dropped SSE body vs the child, §29e) are in `unreviewed-areas.md` §35.
* **No wall-clock timeouts** on load/save/restore (D20). The wait ends on success, an unresolvable
  name, or 4 consecutive backend deaths. A **deliberate refusal** ends it once, with its reason in the
  `503` body (D68).
* **NEVER make a model whose footprint exceeds ~half of RAM the default chat model, and never leave the
  guard's reserve at 8 GiB on a desktop session.** Measured 2026-11-13 06:35 (user report: hard freeze
  and restart): `run_vulkan.sh` started the gateway, which started **bge-m3** and then the 104 GiB MoE
  (82 GiB declared, reserve 8, `MemFree` 115 GiB -> guard passed); during the 76 GiB upload the device
  was lost —
  ```
  amdgpu 0000:c4:00.0: [drm] *ERROR* amdgpu_vm_validate() failed.
  amdgpu 0000:c4:00.0: [drm] *ERROR* Not enough memory for command submission!
  llama-server [stderr]: vk::Queue::submit: ErrorDeviceLost
  ```
  and the machine froze. The lesson is *twofold*: (a) `MemFree` at spawn time is not enough when the
  loader itself streams the 103 GB file through the page cache while the desktop and the embeddings
  backend hold device memory; (b) a >½-RAM model costs the desktop its GPU. Fixed by: default chat
  model = the 18 GiB 27B (`qwen3.8-27b-thinking-ud-q4-k-xl-cq8`), guard reserve 8 -> **24 GiB**
  (desktop + bge-m3), `bge-m3` declares `memory-gib: 3`, and the footprints restated to include
  KV/compute/projector (Q4_K_XL 88, lowram 30, 27B 22). The 104 GiB slots are now *cold-box only by
  construction*: they refuse to spawn below 112 GiB free (verified: 503 at 58 GiB free).
  **Those numbers are history, not the current catalogue** (D57 lowered the reserve back to 8 and
  `run_rocm.sh` passes 6; D66/D67 re-derived every declaration as the `MemAvailable` a start
  *consumes*; the same slots now read `bge-m3` 5, lowram 34, 27B 30, the 104 GiB `mlock` 108 at ctx
  65536 / 111 at 262144). Read `staticmodelconfig/static_config_files/*.json` for what is shipped and
  `docs/PLAN.md` D66/D67 for why.
* **Decisions of 2026-11-16 (D70-D72, do not re-open without asking):** the SD borrow shipped as **B1**
  (the guard travelled into the response body); on 2026-11-18 §29e measured that a dropped SSE body
  leaves `sd-cli` rendering, so **D78 took the pre-written B3 escape hatch** (the guard now lives until
  the child exits, `SD_POOL_BORROW_TASK.md` §6b) — do not put the borrow back into the response body;
  `slots.count` stays **S=1** (`--parallel` is not a switch, S>1 is a feature with its own step
  sequence); a stream-key registry, if built, is keyed by **slot**, never by slot or
  `X-Conversation-Id`. Plus: the whole catalogue's page cache is dropped before a cold-box start
  (D69) and `gw-server/http` is unmaintained territory the slot may rewrite (Q2 answered).
* **Backend policy on this box: Vulkan for LLM serving; ROCm is not a candidate (D52, 2026-11-13).**
  Decode is the metric that matters at scale and Vulkan wins it consistently on every model measured
  (104 GiB MoE: 22.1 vs 16.9 t/s; and `MODE=gpu` on ROCm does not even complete the load — it spins in
  context init at any ctx, KB `LLAMA_STRIX_HALO_KB.md` §7.1). ROCm retains exactly one working fast
  path (`-lm none`, "pinned": 16.9 t/s but 111 GiB resident and the best prefill, 389 t/s); keep it in
  mind for prefill-heavy work, not for serving. `--rocm` stays in the binary (stable diffusion uses
  `sd-cli` too), but no slot config should assume it.
* **`mlock` is the default for GPU-offloaded slots — `mmap` is the fragile path on Vulkan.**
  Corrected 2026-11-13 after two freezes: `--load-mode mmap` places the weights in **`CPU_Mapped`**
  buffers, i.e. the model's *file pages registered with the GPU as userptr*; under desktop memory
  pressure the driver cannot keep those ranges validated (`amdgpu_vm_validate() failed`, `Not enough
  memory for command submission`) and the device is lost — the whole session went with it at 18:14.
  `--load-mode mlock` places the same weights in a **`Vulkan0` device buffer** (measured: 15718 MiB for
  the 27B) and is stable on the same box with the desktop running (0 such kernel lines, 16.64 t/s).
  Speed is identical (16.14 vs 16.05 t/s), so the only cost is pinned RAM. Rule:
  `mlock` for slots whose shard set fits pinned (≤ ~60 GiB) · `mmap` only above that (they cannot be
  pinned and are cold-box-only anyway) and for `cpu-moe` slots (the CPU must read the file pages).
  Beware the trap that caused this: **a split GGUF's shard 1 is ~10 MB** — size a model by its whole
  shard set, never by the file the config points at.
* **A per-slot file states only what differs.** The knobs that were constant across every shipped
  config are serde defaults in `RuntimeParams` (`jinja`=true, `flash-attn`=on, `n-gpu-layers`=99,
  `batch-size`=2048, `ubatch-size`=512, `cache-reuse`=256) — see P1.5 in `docs/PLAN.md`. Do not paste
  them back into files; a file that sets one explicitly still wins, which is how a genuine exception
  (e.g. a 512/128 prefill experiment, P3.2) stays visible instead of drowning in boilerplate.
* The ctx suffix in the alias **is** the transport for the context size (`…-max` = 262144),
  bounded by the slot's `ctx-size` (D19). Keep it.
* Sampling / `chat_template_kwargs` / `reasoning_effort` are per-request payload defaults, never
  process identity. `reasoning` / `reasoning_budget` stay process flags (llama.cpp has no other way).
* `LlamaCppConfigArgs::eq` **is** `group_key()` equality, and every input of `config_key_of` (model
  path, effective ctx, KV types, flash-attn) is also a group-key input. So a successful
  `wait_until_served` *proves* that the config key hashed before the wait is the served one — the
  deep review of 3.1 asked for it to be re-derived from the post-wait state and was **rejected**;
  do not "fix" it (`unreviewed-areas.md` §20e).
* A `start` request whose config differs **cancels the running process**
  (`managed-process`: "queues the new config and cancels the current process"). Two concurrent
  requests for different models therefore fight over the one slot, each wait loop re-issuing a
  start every 500 ms. Today that costs reloads; from 3.2 (save/restore in the same path) it is a
  correctness question — see § 5.
* Orphaned children re-parent to `systemd --user`, **not** pid 1; they are reaped at startup by
  binary + port, and a busy port is reported explicitly.
* The chat UI is llama.cpp's own bundle proxied under `/chat`, document-relative — a
  `/{slot}/chat/` prefix needs no UI change.
* A slot save is **not atomic upstream and writes its destination in place**: `llama_context::state_seq_save_file`
  opens the final `<slot-save-path>/<name>` with `"wb"` (truncate) and the server then appends two
  more passes (`save_slot_checkpoints`, `save_slot_draft`, both `ios::app`) — verified in
  `/data0/inference/llama.cpp` @ `149f5641b` (b12098, what production serves 2026-11-04). A failed
  save therefore destroys the previous blob; only the gateway's sidecar can be kept, which is why
  §8 deletes the sidecar *before* the save and writes it only after one succeeded. Conversely a bad
  blob is *caught*: a short read throws in `llama_file::read_raw`, `llama_state_seq_load_file`
  catches it and the task answers an HTTP error (`GGML_ASSERT` is **not** compiled out in Release —
  the old premise of D11/D26, corrected in unreviewed-areas §25c). The blob itself carries magic +
  version and nothing else (`state_write_data`'s own TODO), so the manifest is the only identity gate.
* **The slot cache belongs to the engine** (B1a/B1b/B1c, 2026-11-20): the store, the blob header,
  the `/slots` client and the whole save/restore protocol live in
  `inference-backends/src/llamacpp/slotcache/` (`store.rs`, `manifest.rs`, `client.rs`, `cache.rs`).
  `gw-server` reaches them only through **`SlotCacheOutPort`** (`capability`, `save(slot)`,
  `restore(slot)`, `usage`, `slot_state`): there is **no** `.slot` file name, no `manifest.json`
  and no `config_key_of` in the gateway, and no `KvSlotState.dirty` — the engine compares the token
  count on disk with the count in the slot. The controller adapter teaches the cache which
  configuration is running (`note_running`), because a cache describes a *process*. Do not
  reintroduce naming, headers or a cache key on the gateway side.
* The KV-cache directory is claimed with `flock(<dir>/.lock)` at startup and held for the life of the
  process. A second gateway that points at the same directory starts anyway and runs **without**
  persistence (D30) — that is what makes a probe instance safe; the hazard is only ever the backend
  *ports*. The default location is the user cache root's `llama-cpp` subdirectory (A3:
  `$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server`; `--kv-cache-root` / `MAI_KV_CACHE_ROOT`
  override), and the root is logged on **every** start. It used to be
  `<dir of the executable>/persisted_kv_caches` — that path is no longer read or swept.
* Flags are a hand-rolled `args.next()` loop in `gw-server/src/main.rs` (no clap). Defaults come
  from `Default::default()` impls that read env and log the fallback; CLI wins over env.
* Production runs from a **different checkout** (`/data0/dev/rust/mai-server`). Nothing here
  affects it until the operator restarts from the right tree. The operator starts/stops services.

## 4. Verification

**A quiet-box pass does not verify a servicing change.** The `mlock`→`mmap` migration measured
speed-identical on an idle machine and then froze the box twice on a live desktop (D55): `mmap` turns the
weights into userptr file pages, and the driver cannot keep those validated while VS Code, a browser and
a compositor also use the GPU. So: measure the flags on the machine *as it is used*, and check the buffer
line (`CPU_Mapped` = userptr/fragile, `Vulkan0` = device buffer/robust) rather than only the t/s.

No hand-over script and no session-end ceremony: verify in the session that made the change, with
plain cargo:

```bash
cargo check --workspace --lib --bins --tests -j 1     # 31 examples excluded (measured 2026-10-26)
cargo test --release --workspace -- --test-threads=1  # EVERY `test result:` line, measured 2026-11-20:
#   114 lib (gw-server) + 16 bin + 43 integration (chat_ui) + 83 lib (inference-backends, 1 ignored)
#   + 13 lib (staticmodelconfig) + 0 (managed_process) — five suites in four crates.
#   (B1 moved 49 tests from gw-server into inference-backends: 163+26 → 114+75, then +8 new.)
cargo test -q -p gw-server --lib                      # parallel is green too since 2026-11-13
```

**Two traps in that recipe.** (1) `--test-threads=1` used to be *required*: `kv_state_tests` failed 1-2
tests in ~3 parallel runs because `temp_model_file()` created a path every test shares with a
check-then-write, so siblings truncated it while another test's manifest check read len+mtime. That is
fixed (locked once-per-process creation, 0/10 red after), so run the parallel form as well — it is the
cheap way to catch the next one. (2) A workspace run stops at the first failing suite by default and the
suite order is not fixed: read **every** `test result:` line, not the first. A four-suite reading of a
six-suite workspace is how a deterministically failing `staticmodelconfig` test survived a whole session
(2026-11-13).

For a live check, spare ports only (§1 rule A): `--no-https --port 18443` with
`LLAMACPP_LLM_PORT=11450 LLAMACPP_EMBEDDINGS_PORT=11451`. Then `curl -s --compressed -o /dev/null -w
'%{http_code}' http://127.0.0.1:18443/chat/` → **200**; without `--compressed` the same URL answers
**415** (pre-existing header quirk, not a failure). A 503 there means no model is served and the
chat-UI ensure was skipped (`--no-chatui-model-ensure`).

**The launchers are `run.sh` (0.0.0.0, 8443, **HTTPS with the certs in `gw-server/letsencrypt/`**,
api key; `PLAIN=1` for HTTP behind a TLS-terminating proxy) and `run_local.sh` (127.0.0.1, 11434,
no TLS, no key) since 2026-11-20. The outside entry is `https://<domain>:8080`, which the router
forwards to 8443 here — so 8443 must speak TLS, and a `--no-https` default breaks every client.** `run_rocm.sh` / `run_vulkan.sh`
/ `run_local_*.sh` are **gone**: they named a backend choice that no longer exists — each profile names
its own `backend.config.executable` (A1/A2), and one launcher serves them all. If a doc or a shell
history still says `run_rocm.sh`, the replacement is `run.sh`. A completion goes to **`/api/v1/chat/completions`**
(the chat route) or `/{slot}/api/v1/…` — the root `/v1/chat/completions` is a deliberate `404`
(D46), and on the chat route a payload `model` is ignored (D44).

Commit only after those are green, and report what was verified. A step that needs a **second live
gateway** (the startup log, port behaviour, a real request) is fine whenever the ladder allows it:
spare backend ports (rule A of § 1), and `--no-default-embedding-startup` / `--no-chatui-model-ensure`
unless the step is about loading a model on purpose.

## 5. Current open decisions

* **P5 is COMPLETE and so is P3; the project's next phase is P5.4.** The 2026-11-14 session closed the
  serving/memory layer instead of a planned phase: **D56-D67** in `docs/PLAN.md` §2 — the memory guard
  (`MemAvailable` only; `memory-gib` is the MemAvailable a start *consumes*), the load-mode policy
  (`mlock` wherever it fits, `cpu-moe` for the 104 GiB 262144 window, `mmap`+GPU-experts refused),
  **ROCm as the desktop backend** (then `./run_rocm.sh`, now `./run.sh` — the profile names the
  binary, so a launcher no longer picks a backend; Vulkan keeps the full-GPU slot), lazy+evicted
  embeddings (D65), the page-cache preflight (D58), and a re-derivation of all 98 slot configs from their
  GGUF headers (D66: 96 `mlock`, 2 `cpu-moe`, no `mmap`+GPU-experts left). **The working guide for whoever
  continues is `agentic-state/HANDOFF-NEXT-SESSION.md`** — read it before this file's §5 history.
  **P5.4 landed 2026-11-14** (D50: bare `/model` answers locally with
  `chat model · serving · slot · kv` and loads nothing; a command-only `/model X` switches and then
  answers with the state instead of paying a generation for an empty prompt), after a review pass that
  re-verified D56-D67 and fixed five defects (`docs/unreviewed-areas.md` §32). **D68 landed too** (a
  refusal is attempted once and its reason reaches the client as a `503` body, §34), and so did
  **P6.1/P6.2** (the SD borrow: one route, one render at a time, save → stop both → render → lazy
  restore; measured live, `docs/unreviewed-areas.md` §35). The 2026-11-16 session then closed: **D68**
  (a refusal is attempted once and its reason reaches the client, §34), **D69** (the whole catalogue's
  page cache is dropped before a cold-box start, §36), **D73** (the catalogue folds 99 files to 51
  aliases, §38), **D74** (12 gemma slots lost a `model-draft` that aborted the backend) and **P5.5**
  (the admin API is deleted, §3.1), and it recorded the operator's decisions **D70-D72**: the borrow
  shipped as **B1** with the **B3 escape hatch** written down (`SD_POOL_BORROW_TASK.md` §6b),
  `slots.count` stays **S=1**, and a stream-key registry, if built, is keyed by **slot**.
  **D75 closed the alias-reload question** (aliases of one group share the process; the answer's `model`
  is rewritten for non-streaming bodies, §39). The 2026-11-17/18 session then closed **P5.6/D76** (the
  tracked chat model persists in `<cache root>/chat_model.json` — the gateway's own state dir,
  moved there by B1c), **P3.3's cold-box arm** (`ngram-simple`
  +62 % on structured text, shipped as **D77** on the mlock 104 GiB slot only), **R5** (the kolibri blob
  is the KV to the byte; checkpoints cost a fixed 80.17 MiB) and **§29e → D78 (B3)** — a dropped SD body
  used to leave `sd-cli` rendering while a chat load killed it; the borrow now lives until the child
  exits, verified live with zero overlap samples. **What is actually next:** the remaining §29e item (a
  *second* concurrent SD request on the same config), and measuring the catalogue's `memory-gib`
  declarations per profile instead of deriving them.
* **Node is 24.22.2 since 2026-11-09*** **Node is 24.22.2 since 2026-11-09**, so the context-mode hooks work again (`bash`, `ctx_execute`,
  large `read`): the `NODE_TOO_OLD` failure that *replaced tool output* with boilerplate is closed, and
  the AGENTS.md §4 gates are runnable normally. Checks U1-U9 for P5 were run after that and two of them
  changed the plan (`unreviewed-areas.md` §27c/§27d, `PLAN.md` D49).

* The persistence trigger is wired in the code (3.2a-d) and **verified live 2026-10-31**
  (3.2e closeout: the manual swift15 scenario ran on the spare backend ports — slot-only
  switch saved `p0__<key>.slot` with no restart, the switch back saved `p2__<key>.slot` and
  restored `p0__<key>.slot`, prompt-eval skipped the restored prefix; outcome in
  `unreviewed-areas.md` §19c). Phase 2
  built the plumbing (flags/env, directory + `flock` + filesystem report, the §12 sweep,
  `--slot-save-path` in the LLM spawn with reaping above the sweep (D33), the slot client on
  the verified wire (D35)) and **3.1 added the identity state**
  (`current_profile`, `last_known_cfg`, per-`(slot, config key)` dirty flags) — reviewed, no
  defect. 3.2a-d landed: the canonical model path (D41), the activation lock (D40),
  `save_kv`/`restore_kv` and the §9 case table wired into
  `ensure_requested_languagemodel_is_served` — a slot-only switch does a save + restore with
  **no restart**, a model switch saves the running configuration *before* the stop and
  restores after the wait. Phase 3 is closed (3.3 manifest protocol, 3.4 budget eviction
  live-verified, 3.5 the `/stop` pre-stop save + D42 pin, all 2026-11). **3.2 is deep-reviewed
  (2026-11-03): no defect** — the lock serializes the activation block, the 500 ms re-issue is
  idempotent, the D40 re-target exit is defensive only, and only a successful save + manifest
  write clears the dirty flag (unreviewed-areas §24c). **3.3 is deep-reviewed (2026-11-04): one
  defect** — the restore side is upheld (its reject reasons are exactly the sweep's rules 1/2/4, and
  it never deletes what it cannot match), but §8's step order (delete the sidecar *before* the save)
  was implemented after the save, and llama.cpp truncates the destination path, so an interrupted
  save leaves a partial blob under a valid-looking sidecar that no rule can see (F1/F2,
  unreviewed-areas §25a; it fails as a restore error, never as wrong tokens). **3.6 landed
  2026-11-04** (the §25a fix, operator decision: both closes plus the save-time check) — §8's
  order is restored (the sidecar goes *before* the save POST, a failed removal aborts the
  save), the manifest records the blob's length (`n_blob_bytes`, `Option<u64>` +
  `#[serde(default)]`, no format bump) checked in the sweep *and* the restore check, and the
  save verifies the length against a fresh stat before writing the manifest.
  **3.6 is deep-reviewed (2026-11-05): no defect** — the delete-failure abort, the `None`
  length semantics, the length reason in both gates and the durability note were all
  re-derived and upheld (unreviewed-areas §26a-26d). **4.1 landed
  2026-11-05** (the graceful-shutdown save hook: SIGTERM/SIGINT → the 3.5
  `save_current_before_stop()` → both backends stopped → the server drains in-flight
  requests; `kill -9` documented, not fixed). **Phase 4 is complete** (4.2, the
docs/README/unreviewed-areas final pass, 2026-11-05).
  Two decisions were taken inside phase 2 and are closed: a **defined but disabled slot is a 404
  at route time** (D28 — one gate for URL surface and persistence set), and an **unusable cache
  directory disables persistence for that run instead of stopping the gateway** (D30).
* Resumable-stream isolation is **open, not to be fixed casually**: there is no gateway-side stream
  registry; the identity is built client-side and lives in llama.cpp's `g_stream_sessions`; the UI's
  replay offset is per conversation id in `localStorage`. Evidence: `unreviewed-areas.md` §16b.
  Ask before touching it.
* **3.2's two pre-decisions are closed (2026-10-29):** D40 (one activation lock for the single
  LLM slot, **latest-wins**, `wait_until_served` cancels on client disconnect and on a re-target
  to a different running configuration — no deadline, D20) and D41 (the canonical model path is
  `fs::canonicalize` of the configured one, applied once per profile in `load_profiles`). 3.2 is split
  into five small commits (3.2a canonical path · 3.2b lock · 3.2c `save_kv`/`restore_kv` · 3.2d the
  §9 case table · 3.2e closeout) — the plan is in `agentic-state/PROGRESS.md`.
* **Toolchain pin — CLOSED 2026-11-16 (operator decision, the P2 review's F1):** `rust-toolchain.toml`
  pins `channel = "1.98.0"` with `rustfmt`+`clippy`, and the repo-wide `cargo fmt --all` pass happened
  in the same commit (14 files, 39 hunks, tests green afterwards). `cargo fmt --all --check` is a gate
  from now on. Bumping the pin means changing that file deliberately (§2).
