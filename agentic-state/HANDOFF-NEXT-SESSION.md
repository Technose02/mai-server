# HANDOVER — read this before touching `mai-server`

Rewritten **2026-11-16** at the end of the session that closed the serving/memory layer's review, folded
the catalogue and removed three long-standing traps. Everything here is measured on this box unless it
says "estimated". **The working tree is `/data0/dev/rust/mai-server-vibe`** (it was moved out of
`/data0/dev/qwen38_flash_next_examination/` — see §7.1).

| | |
|---|---|
| branch / tip | **`chat-model-tracking`** — the session's commits are `761d29c` … `e6ffa6f` (+ the close-out commits). `branch-for-research-only` was fast-forwarded into it on 2026-11-14 |
| gates | `cargo test --release --workspace -- --test-threads=1` → **161 + 13 + 43 + 24 (+1 ignored) + 13**; `cargo fmt --all --check` **empty** (pinned toolchain, §9) |
| catalogue | **49 profiles = 49 process groups**, **106 model ids** (49 profile names + 57 aliases), **589 `/v1/models` entries**; 47 `mlock`, 2 `cpu-moe`, zero `mmap`+GPU-experts. Each file's JSON key is `profile` (renamed 2026-11-19) |
| vocabulary | **profile** = how one model is served (catalogue entry) · **model id** = a client-facing name (profile name + aliases) · **slot** = KV identity `p0…p9` · **engine/kind** + **executable** = how the process is produced (2026-11-19, B) |
| binary | `target/release/gw-server` — **rebuild after any move of the checkout** (§7.1) |
| box | nothing of the session's left running; two *foreign* gateways were live during it (see §7.9) |
| tools | `/data0/dev/qwen38_flash_next_examination/`: `audit_agent_configs.py`, `apply_agent_configs.py`, **`fold_alias_configs.py`** (all three read the checkout by path, `MAI_VIBE_CFG` overrides) |

Read in this order: §1 (what this session changed) → §2 (the rules as implemented) → §3 (catalogue) →
§4 (traps) → §5 (open work) → §6 (verify in two minutes) → §7 (facts that cost sessions) → §8 (evidence).
The authoritative committed docs are `AGENTS.md` §1-§5, `docs/PLAN.md` §2 (D1-D75) and
`docs/unreviewed-areas.md` §31-§39.

---

## 1. What the 2026-11-16 session changed (one row per decision)

| id | change | why (measured) |
|---|---|---|
| **D68** | a backend **refusal is not a crash**: `ProcessProtocol::ProcessRefused { reason, retryable }`, the waiter bails on the first *structural* refusal, retries a *transient* one (`MemAvailable` short) inside the 4-attempt budget, and the client gets `503` + `{"error":{"code":"model_refused","message":…}}` | the guard's refusal used to arrive as a death: 4 attempts, 4 page-cache drops, a body-less `503`; the reason existed only in the log. Corrected the same day: refusing *everything* broke a normal model switch (the just-killed backend's ~29 GiB are still returning to `MemAvailable` 83 ms later), and a *remembered* refusal failed the request even after the retry began loading |
| **D69** | a cold-box start drops the **whole catalogue's** page cache (48 paths → 57 shard files), never a file that some process has **mapped** (`/proc/*/maps`) | D58 dropped only the target's files while the biggest consumer was the *previous* model's cache (78-80 GiB after a `cpu-moe` run). Live: `MemFree 46.0 → 107.7 GiB`, then a 63 GiB agent loaded in 36 s |
| **D70** | the SD borrow stays **B1**, with the **B3 escape hatch** written into `SD_POOL_BORROW_TASK.md` §6b (three triggers, three-step change, acceptance tests first) | operator decision; B1 cannot see a client that drops its SSE body (§35.1) |
| **D71** | `slots.count` stays **S=1**; S>1 is a feature with its own step sequence | measured price: 22.0 → 17.84 t/s per stream at N=2, per-slot ctx halves |
| **D72** | a stream-key registry, if ever built, is keyed by **profile** | the profiles are the KV identity already; nothing is built |
| **D73** | the catalogue **folds to aliases: 99 → 51 files** (48 files became alias entries of 26 agents) | D66's proposal, executed with two oracles (§3) |
| **D74** | the 12 gemma agents **lose `model-draft`** (MTP draft) | with it llama.cpp b12315 aborts at the first decode: `GGML_ASSERT(ubatch->embd_state …)`, `src/llama-graph.cpp:232`; without it: one load, 7.37 t/s, real answers |
| **D75** | **aliases of one group share the process** (identity = `group_key`, not the whole config) and the answer's `model` is rewritten to the requested alias (non-streaming only) | three names of one group used to produce three spawns and two kills; now `qwen3.8-27b-thinking-ud-q4-k-xl` + `-low-thinking` = **1 spawn, 0 kills** |
| **P5.5** | the **admin API is deleted** (`modelmanagerrouter.rs`, its mount, its example; `gw-server/http/curl.sh` rewritten) | D47; live: all four admin routes answer `404` with the ordinary `unmatched … -> 404` line |
| **toolchain** | `rust-toolchain.toml` pins `1.98.0` (+`rustfmt`, `clippy`); repo-wide `cargo fmt --all` done once; `cargo fmt --all --check` is a gate | there was no pin, so `rustup update` silently changed rustfmt's opinion |
| **aliases/profile** | `Profile::is_routable` → **`has_url_segment`** (the old name read as "this routes now"); every `run_*.sh` passes **`--kv-cache-profiles 4`** so `/slot-3/…` routes | the operator's pi agent got a 404 on `/slot-3/…`: the flag counts *table entries* and entry 0 is the chat profile (D43), so the default of 3 routes only `slot-1`/`slot-2`. Verified live: `profiles=4 … routed: slot-1, slot-2, slot-3`, all three `200` |
| **P3.4 review** | deep-reviewed; one defect: 24 gemma configs carried `cache-ram: -1` (no byte limit, only the token limit `n_ctx` remains — up to one context of KV in host RAM outside the guard) → now `4096` | P3.4 was the last step of the KV plan without a review |

Also closed: the review of D56-D67 (five defects: refusals ran *after* the page-cache drop; `…-cq8`
declared 113 instead of a measured 108; the tooling's `MEASURED` table would have undone D67; a
case-mismatched gemma key inflated 12 configs by ~44 GiB; both catalogue scripts pointed at a checkout
that no longer exists) — `docs/unreviewed-areas.md` §32; and **P5.4** (`/model` readout + local replies,
§33).

## 2. The rules as implemented

### 2.1 Memory guard (`inference-backends/src/llamacpp/mod.rs::run_backend_process`)

Order is load-bearing (§2.1 of the old handover, unchanged): **port bind check → D64 (ROCm hang shape) →
D60 (`mmap`+GPU-experts above 60 GiB needs `ALLOW_LARGE_MMAP=1`) → D62 (a fully resident agent must
declare at least its GGUF shard set) → D58/D69 page-cache sweep → `MemAvailable` gate**. Every refusal
sends `ProcessRefused`, never `ProcessFinished`.

* `memory-gib` = **the `MemAvailable` a start consumes** (D67), not the footprint it holds. Anchors: the
  104 GiB MoE at 262144 = 111 (holds 115.9); at 65536 = 108 (measured 121.2 → 13.5); 27B = 30;
  `cpu-moe` 16 GiB cache = 34.
* `run_rocm.sh` passes `--memfree-reserve-gib 6` (default 8) so the 104 GiB agent fits.
* The sweep drops every catalogue GGUF (48 paths) **except files a process maps** — a second gateway can
  be serving one, and in `cpu-moe`/`mmap` those pages *are* the weights.

### 2.2 Load modes — which shape is allowed where

| mode | weights live in | safe on a live desktop? | use for |
|---|---|---|---|
| `mlock` | anonymous memory / `Vulkan0` device buffer | **yes** | anything that fits pinned (≤ ~114 GiB) |
| `cpu-moe` (+`mmap`) | experts read by the CPU from the page cache | **yes** | MoE too big to pin; the 262144 window |
| `mmap` (GPU experts) | `CPU_Mapped` userptr pages | **no** — device loss (Vulkan) / hang (ROCm) | nothing; refused by default |
| `mmap+mlock` | mmap + pin | **is not** a middle ground (`VmLck` 0.6 GiB: the pin never took) | nothing |
| `dio` | direct I/O | yes, but the lazy table goes resident (+33 GiB) | not shipped |

**ROCm is the desktop backend** (`./run_rocm.sh`), Vulkan the full-GPU profile (`./run_vulkan.sh`) and
the only backend a cold-box `mmap` agent could run on.

### 2.3 Aliases, refusals, `/model`, admin API

* **Aliases** (D75): two names of one `group_key` share one process; switching is a no-op. Only
  payload-only defaults may differ (`temperature`, `reasoning-effort`, …) — `reasoning`/`reasoning_budget`
  are process flags and therefore separate processes. The answer's `model` is the requested alias
  **except in streamed responses** (SSE is proxied byte for byte).
* **Refusals** (D68): one attempt for structural refusals, retried for transient ones, reason in the body.
* **`/model`** (P5.4): bare = `chat model · serving · profile · kv` readout, loads nothing; command-only
  `/model X` switches and answers with the state; `/model X <prompt>` forwards the rest.
* **The API routes are `/{slot}/api/v1/…`, and the slot table is fixed at ten** (2026-11-19): `slot-1` …
  `slot-9` all route, entry 0 is the chat slot and has no URL (D43). The `--kv-cache-profiles` flag is
  **gone** — there is no count to configure, so no launcher passes one. Vocabulary since the same day: a
  **profile** is a catalogue entry (how one model is served), a **slot** is a KV identity (`p0…p9`).
  Routing is `has_url_segment` (`Slot::has_url_segment`, renamed from `is_routable` on 2026-11-16), which
  only says a slot *has* a segment. All nine are the same one KV identity on the single live slot
  (S=1, D71), not nine live contexts.
* **Admin API**: gone (P5.5/D47). Read side `/model`, write side `/model <alias>`, list `GET /v1/models`.

### 2.4 Embeddings, SD, slots

* **Embeddings are lazy and evicted** (D65): no backend at boot, lazy load on the first
  `/api/v1/embeddings`, and every LLM activation stops them before the guard runs.
* **SD borrows the pool** (P6.1, D51; **B3 since D78, 2026-11-18**): one route `POST /api/sd/{config}`
  (root only), one render at a time; save → stop both backends → render → *lazy* restore by the next chat.
  The `PoolBorrow` (an `OwnedMutexGuard`) is held by a task that awaits the **child's exit**
  (`await_job_idle`), *not* by the response body — a client that drops its SSE body must not free the
  pool while `sd-cli` is still rendering (measured: it does not die, and a chat load next to it killed
  the render, §35.1). Do not move the borrow back into the body.
* **`slots.count` is 1** (D71, `--parallel 1`). The ten table entries are ten *persisted identities* for
  that one live slot, not ten live contexts — `slot-1`…`slot-9` are the API routes onto it.

## 3. The catalogue (49 files, 106 names, 589 ids)

* **Renamed 2026-11-17** (operator): the `thinking-`/`no-thinking-` prefixes are gone (the reasoning
  stance is the `low`/`medium` alias with its `reasoning-effort` default, not the agent name), the
  flash-next ctx suffix moved to the front of the quant (`…-262k-cq8`, `…-65k-cq8`), the three
  `qwen3.8-27b-edge-4/6/8` agents are retired, and low/medium aliases were added to most families —
  51 → 49 files, still 106 names, 591 → 589 `/v1/models` entries.

* **Folded** (D73): each file is one process group; the other names of that group are `aliases` entries
  carrying only `request-defaults`. `fold_alias_configs.py` proves the fold with two oracles: the
  `name → (process key, effective defaults)` map (identical before/after, including an in-memory
  simulation) and the 591-entry `/v1/models` payload. Re-running it on a folded catalogue is a no-op.
* **`apply_agent_configs.py`** rewrites only `runtime` (load mode, `memory-gib`, ctx, KV types, cpu-moe).
  Its `MEASURED` table protects hand-measured agents; `--dry-run` must report **0 changes**.
* **`audit_agent_configs.py`** computes footprints from GGUF headers (KV from tensor shapes, not
  `block_count`); gemma is measured, not computed.
* The 104 GiB class: `qwen3.8-flash-next-ud-q4-k-xl-262k-cq8` (mlock, 262144, 111 GiB consumed,
  ~18 t/s), `…-65k-cq8` (mlock, 65536, 108), `…-cpu-moe-262k-cq8` (cpu-moe 16 GiB cache, 34,
  ~14.7 t/s), `…-lowram-cq8` (cpu-moe 8 GiB, 25, ~9 t/s).
  `cpu-moe`'s "34 GiB" is *unreclaimable*; the expert bytes sit in the page cache (~82 GiB) and are
  mapped, so `ps` shows ~115 GB used. That is the design, not a leak.

## 4. Open work, in priority order

**The active work is the backend abstraction — read `agentic-state/BACKEND_ABSTRACTION_DESIGN.md`
first.** Its §0 is the vocabulary (profile / model id / slot / engine / executable), §7 the config
shape, §9 the steps with their files/tests/acceptance, §9b the decisions (all answered; one open:
whether a bad `executable` path skips the profile (current choice) or fails the load).

Done on 2026-11-19: **vocabulary B** (`4f12fce` agent→profile, `18924b7` Profile→Slot) and **A0**
(`09948e5`: ten slots, fixed and all routable, `--kv-cache-profiles` deleted, launchers + docs
followed). **Next commit is A5** (SD takes `SD_CLI_EXECUTABLE`), then **A1** (required `backend`
block in all 49 files, stamped by `apply_profile_configs.py --executable`), **A2** (run carries its
own executable; `group_key` + per-executable build identity + reaper set), **A3** (`cache_root` under
`$HOME`, always logged), **B1–B3**, **C**.


1. **§29e's last item** — a *second* concurrent SD request against the same `sd_config` (serialization
   is verified for two HTTP requests, not for one that retries while the first still streams).
2. **DONE 2026-11-17/18:** P5.6/D76 (persisted chat model), P3.3's cold-box arm (+62 % structured on the
   104 GiB agent, shipped as D77 on the mlock agent only — cpu-moe measured *worse*), R5 (the blob is the
   KV; checkpoints a fixed 80.17 MiB), §29e → **D78/B3** (verified live, 0 overlap samples).
3. **Not-work, but worth a session**: the catalogue-wide `memory-gib` declarations are still *derived*
   (validated to ~6 %), not measured per agent — only the anchors are measured. (The 2026-11-17
   re-validation after the rename found exactly one real fix — `qwen3.8-27b-ud-q4-k-xl` 30→38 — and
   the audit/applier now share the measured tables, so a re-run reports 0 changes.)
4. **A small real defect found on the way**: `StableDiffusionPromptDto`'s `steps`/`cfg_scale`/`guidance`
   are accepted and ignored by `process_prompt` (`docs/unreviewed-areas.md` §35.3b).

## 5. Verify in two minutes

```bash
cd /data0/dev/rust/mai-server-vibe
cargo test --release --workspace -- --test-threads=1   # 162+13+43+24(+1)+13, every line green
cargo fmt --all --check                                # empty
./run_rocm.sh &                                        # ROCm, reserve 6, lazy embeddings
curl -s --compressed -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8443/chat/   # 200
journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate                          # 0
pgrep -a llama-server | grep -- --alias                # one line, always true
```

For a probe **never** use 8443/11440/11441: spare ports are `--no-https --port 18443` +
`--llamacpp-llm-port 11999 --llamacpp-embeddings-port 11998`, with `--no-chatui-model-ensure`
(and `--kv-cache-persistence-location none` if you do not want the store touched). A **weights-loading**
probe also needs the operator's serving stopped (2026-11-18: done inside one sanctioned window, jobs in
`tools/probes/p33-coldbox.py`, `tools/probes/r5-kolibri.py`, `tools/probes/p63-clean.py`). A `/model` request is
the cheapest way to see the guard line and the refusal path:

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"/model"}],"stream":false}' \
  http://127.0.0.1:18443/api/v1/chat/completions     # the state readout, loads nothing
```

## 6. Traps that cost sessions (do not re-learn)

0. **The cold-box measurements of 2026-11-18 (P3.3's arm, R5, §29e) were run with the operator's own
   serving stopped** and every job bounded: detached `setsid nohup timeout …`, a captured production
   argv, `kill` by the PID the job spawned, `CLEAN` + a post-run sweep. Two traps bit inside them:
   `pgrep -n -x gw-server` returned the *operator's* gateway when the probe had already exited (kill by
   the PID you spawned, never by lookup); and an SD render at 2048² fails at the end even with nothing
   else running (`exited with status -1`) — 1024² is the size that completes (96 s), use it as the
   control.
1. **A moved checkout needs a rebuild, and `cargo build` will not notice.** `env!("CARGO_MANIFEST_DIR")`
   is baked into the binary: the old `target/release/gw-server` panicked at startup with a bare
   `IoError(NotFound)` (`main.rs:770`, the catalogue load). `touch gw-server/src/main.rs && cargo build
   --release -p gw-server`.
2. **`mmap` + GPU experts is a fault, not a preference** — three desktop sign-outs (Vulkan device loss,
   ROCm hang). `mlock` and `cpu-moe` are the only desktop-safe modes.
3. **`MemFree`, `MemAvailable`, `Cached` and `RSS` are four different numbers.** Gate on `MemAvailable`,
   price with measurements, never quote "RAM used" without saying which number.
4. **A warning is not a gate.** The worst regression came from replacing a hard stop with a `WARN`.
5. **KV is not `block_count` × heads** — only layers that own `blk.N.attn_k/v` have a cache.
6. **`mlock` failures are silent**: `mmap+mlock` reported `VmLck` 0.6 GiB. Check `VmLck`/`Unevictable`.
7. **The guard must run after the stop and before the spawn** — and a refusal must not drop the page
   cache (D68/F1).
8. **Shells here are `dash`**: `source .env` fails silently. Use `bash -c 'set -a; . ./.env; set +a; …'`.
9. **Two sessions can commit into this checkout.** During 2026-11-16 a second session landed `e880706`
   (P6.1) between this one's commits and split D51's table row in `docs/PLAN.md`; check `git log` before
   and after a long edit, and never `git add -A`.
10. **`pgrep -f <pattern>` matches your own command line.** `pgrep -f 'gw-server --no-https'` returns the
    shell running it. Kill by PID, and use ports to verify.
11. **`agentic-state/` is gitignored** — `git add -f` for anything there that must travel (the handoff is
    tracked; the rest is working state).
12. **A `/model` name ending in `-<digits>`/`-small`/`-min`/`-max` is parsed as a ctx suffix** — name test
    agents without a numeric tail or they resolve to a different agent.
13. **A `#` comment inside a `\`-continued command line ends the command.** Adding a comment between
    `--log-request-info \` and the next flag made the launcher run `--rocm …` as a *second* command, so
    the gateway would have started without its backend flag, its reserve and its profile count. Put
    explanations above the command; verify with `bash -n` **and** by looking at the actual argv
    (`grep -o 'profiles=[0-9]* table entries, routed: .*' logs/gateway-*.log`).
14. **`/slot-3/…` is `404` unless the process was started with `--kv-cache-profiles 4`** — the flag counts
    table entries, not URL segments (D43). Check the startup line
    `profiles=N table entries, routed: …` before debugging anything else; a 404 for a *disabled* profile
    logs `profile segment 'slot-3' does not route`, which is a different 404 class from `unmatched …`.

## 7. Where the evidence is

| what | where |
|---|---|
| every measured configuration | `/data0/dev/qwen38_flash_next_examination/LLAMA_STRIX_HALO_KB.md` §12.2 (decode law §3, incident log §20) |
| the review of D56-D67, D68, D69, D73/D74, D75 | `docs/unreviewed-areas.md` §32-§39 |
| the SD borrow, P6.1 as measured | `docs/unreviewed-areas.md` §35 + `agentic-state/SD_POOL_BORROW_TASK.md` |
| P3.4 (cache-ram) measurements | `agentic-state/P3.4-CACHE-RAM-FINDINGS.md` + `archive/evidence/p34.csv` |
| the catalogue tooling | `audit_agent_configs.py`, `apply_agent_configs.py`, `fold_alias_configs.py` |
| step history | `agentic-state/SESSION-LOG.md` (2026-11-14 →) + `archive/SESSION-LOG-*.md` |