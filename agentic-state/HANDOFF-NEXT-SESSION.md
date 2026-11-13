# HANDOFF — state at the end of the 2026-11-13 session

Read this first, then the knowledge document (`LLAMA_STRIX_HALO_KB.md`, in the parent directory) — this
file is *state*, that one is *knowledge*. Nothing here supersedes the KB; where they disagree, the KB's
measurements win and this file should be corrected.

## 0. What this session did (all committed)

**mai-server / gateway**

| area | state |
|---|---|
| `tensor-overrides` | **wired** → `--override-tensor` (was parsed and ignored). Part of the process identity. Measured: byte-identical placement for `qwen4exp` under `mmap`, i.e. explicitness, not a fix |
| `cpu-moe`, `moe-cache-mib`, `moe-cache-cpu-share` | **added** (schema + argv + identity + tests). The low-RAM profile is expressible: 8.25 t/s in ~28 GB |
| **P5.2a/P5.2b** | **done** — `KvSlotState.chat_model_alias`, three port methods, `ChatRoute::{Chat, Api(profile)}`; the chat route owns the model (`/model` → tracked → default, payload `model` ignored and rewritten), API routes keep payload authority, `/stop` is chat-only, `get_running_languagemodel_alias()` is off the request path. 4 service + 6 integration tests |
| **P5.3** | **done** — `AgentAlias` = name *or* name+`request-defaults`; resolved to the agent's configuration (same process, same KV identity), listed in `/v1/models`, merged field by field. **Configs went 102 → 97 files with all 102 names and 571 ids preserved** |
| **P1.5** | **done** — the six constant knobs (`jinja`, `flash-attn`, `n-gpu-layers`, `batch/ubatch`, `cache-reuse`) are serde defaults; removed from 90 files. Verified through to the spawned argv |
| **P1.3b** | **done as mechanism** — `staticmodelconfig/agents/` loaded beside the catalogue (`MAISERVER_AGENTS_DIR`), collisions refused, 4 tests; shipped empty on purpose (an alias covers "another name", a separate agent is only for a different *runtime*) |
| **P3.1** | **done, negative result** — 15 853-token prefill at **296.9 t/s**; `GGML_VK_PERF_LOGGER` attributes only 9 % of the wall time and logs no matmul op, so it cannot answer "where does prefill time go" |
| **P3.2** | **done** — 2048/512 stays (prefill 309.2 / 246.7 / 181.3 t/s for 2048-512 / 1024-256 / 512-128; decode unchanged) |
| **P3.3** | **done** — `ngram-simple` vs `draft-mtp`: complementary, prompt decides (3.3× on structured text, nothing on prose; ngram needs **no** draft model). Details: `agentic-state/P3.3-NGRAM-FINDINGS.md` |
| memory guard | **done** — `runtime.memory-gib` + `--memfree-reserve-gib`, **two-tier**: `MemAvailable` up to ⅓ of RAM, `MemFree` above; reserve 24 GiB (desktop + embeddings). Refuses with 503 + a precise line |
| **D52→D55** (backend + load mode) | Vulkan only; **`mlock` for every agent that fits pinned (88 configs)**, `mmap` only >60 GiB (cold-box-only) and `cpu-moe` agents |
| default chat model | `qwen3.8-27b-thinking-ud-q4-k-xl-cq8` (mlock, 262144 ctx, MTP n=2) in `.env` **and** the code fallback. Verified serving on a live desktop at 16.64 t/s |
| docs | AGENTS.md (§3 facts, §4 verification), PLAN.md (D52, D53, D54, D54a, D55 + P1.5/P1.3b/P3.1/P3.2/P3.3), `agentic-state/SLOTS_VS_PROFILES.md`, `agentic-state/P3.3-NGRAM-FINDINGS.md`, `staticmodelconfig/agents/README.md` |

**Box state right now**: nothing running (no `gw-server`, no `llama-server`); `MemFree` ~45 GiB;
`/` has ~43 GB free **pending one command that needs the operator's password**:
`sudo truncate -s 0 /var/log/syslog` (that file is 386 GB, filled by an orphaned VS Code zygote after the
18:14 session loss — the zygote is killed, growth is stopped).

## 1. What is open, in order

1. **P3.4 — `--cache-ram` A/B** (8192 / 4096 / 2048, `--no-cache-idle-slots`), plus the `mmproj`-vs-
   `cache-reuse` point empirically. Needs a loaded model; the 27B (`mlock`) is safe on a live desktop.
2. **P3.3's deferred arm** — `ngram-simple` on the **104 GiB Q4_K_XL** agent. Needs a cold box
   (≥ 112 GiB `MemFree`) because that model is `mmap`-only. Prediction from the MoE proxy: prose ~21 t/s
   unchanged, structured 45–60 t/s. This is the single biggest remaining decode lever.
3. **P3.5 — recommend retiring** (not running): the backend matrix is decided (Vulkan only), and ROCm
   cannot complete `MODE=gpu` at all. Keep `allow-cross-backend: false` and record why.
4. **`kv_state_tests` flake** (pre-existing): 1–2 failures in ~3 *parallel* runs, 4/4 green with
   `--test-threads=1`. Isolate those stub-server tests.
5. Two unrelated **OPEN** lines in PLAN.md: group-key canonicity for `cache_ram`/`fit`
   (`apply()` uses `unwrap_or(4096)`), and the stream-key isolation registry.
6. **P6.1** (SD pool borrow) — parked by the operator; it fixes a live data-loss bug and waits on one
   D40 decision.
7. **`slots.count` / S>1** — parked. Analysis + prerequisites: `agentic-state/SLOTS_VS_PROFILES.md`
   (`--kv-cache-profiles` counts table entries, entry 0 is not routable; S>1 is a different, unimplemented
   feature needing 5 things).
8. Operator-only leftovers: three uncommitted edits were reverted by an over-broad `git checkout` during
   cleanup (`docs/kv-persistence-and-agents.md`, `docs/preview-v2/agents/{coder,research}.json`) and still
   need re-applying.

## 2. Traps that cost hours today (do not re-learn)

* **`--load-mode mmap` is a correctness hazard on Vulkan**, not a preference: the weights become
  `CPU_Mapped` **userptr** file pages and the driver cannot keep them validated under desktop memory
  pressure → `amdgpu_vm_validate() failed` / `vk::Queue::submit: ErrorDeviceLost` → **freeze, session
  lost** (twice). `mlock` puts them in a `Vulkan0` **device** buffer: same speed, stable. Diagnostic:
  `grep 'model buffer size' <log>` — `CPU_Mapped` = userptr, `Vulkan0`/`ROCm0` = safe.
* **Size a model by its whole shard set.** Shard 1 of a split GGUF is ~10 MB; sizing by it would pin a
  104 GiB model.
* **The memory guard needs a tier**: `MemFree` alone refuses everything on a healthy box (`MemFree` ≈ 1 GiB
  behind the page cache); `MemAvailable` alone lets a self-competing upload through. ⅓ of RAM is the line,
  24 GiB is the reserve.
* **Never default to a >½-RAM model**: the gateway loads its default when a chat page opens.
* **`agentic-state/` is gitignored by design** — `git add -f` for anything there that must be versioned.
* **The operator's editor has these files open**; a write can be lost to its next save. Assert your anchor,
  then grep your change back (and note that a *missed anchor* looks exactly like a lost write).
* **A lost session leaves orphans**: one wrote 386 GB into `/var/log/syslog` in an hour.

## 3. How to verify the current state in two minutes

```bash
cd <mai-server checkout>
cargo test --release --workspace -- --test-threads=1     # 139 + 13 + 37 + 13 green
./run_vulkan.sh &                                        # or --no-https on a spare port
curl -s --compressed -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8443/chat/   # 200
journalctl -b 0 --since -5min | grep -c amdgpu_vm_validate                          # must be 0
grep 'model buffer size' logs/<newest llama log>          # expect Vulkan0 ..., not CPU_Mapped
```