# Unreviewed areas and open risks

Companion to `docs/PLAN.md`. Purpose: list the parts of the codebase that were **not** examined
in depth during the llama.cpp rework, say why each one might conflict with the new concepts, and
name the concrete thing to check.

Method: code that was read closely — `staticmodelconfig` (config loader, GGUF reader, alias
codec, model list), `inference-backends/llamacpp`, `managed-process` (state machine),
`gw-server` routers, `ModelsServiceInPort`, the payload normalisation and the process-lifecycle
paths. Everything below was read only structurally (signatures, call sites, greps).

---

## 1. `infrastructure::adapter::localllamacppclient` (650 lines) — highest priority

Forwards requests to `llama-server`, relays SSE, emits keepalives, and implements resumable
streams keyed by `X-Conversation-Id`. It was **not** reviewed.

Why it matters now: the UI's "never stops processing" symptom after a 503 points here, not at
model loading. Observed in the same session:

```
POST /chat/v1/streams/lookup            -> 503 in 7.7 s
POST /chat/v1/chat/completions          -> 503 in 180.4 s   (the old load timeout)
GET  /chat/v1/stream/m/conv_id=…        -> 404               (UI's resume probe)
```

The gateway now waits instead of failing, so the trigger is gone. The *handling* is still
unverified: what happens to a registered stream when the upstream answers 5xx **before** headers,
whether a stream is unregistered on every failure path, and whether the 3 s
`pool_idle_timeout` can hand a stale connection to a long generation. Also 20 `unwrap()` and
6 `expect()` in this file.

Check: stream registration/unregistration on error paths; keepalive frames vs. SSE framing;
whether `X-Conversation-Id` survives a model switch (it should not be resumed against a new
process).

## 1b. **Known issue: `mmap` stalls on the ROCm path for very large models**

Measured twice, reproducible:

| load mode | backend | flash-next 93.7 GB, ctx 262144 |
| --- | --- | --- |
| `mmap` | Vulkan | ~66 s, works |
| `mmap` | ROCm | **hangs in `load_tensors`**: >120 s, no output after `loading model`, RSS plateau, 56 GB still free — not an OOM |
| `mlock` | ROCm | **73 s**, works |
| `mlock` | Vulkan | 74 s, works |

The load mode is therefore **not** a per-model property that can be chosen once: it is
backend-dependent for big models. Defaults are back to `mlock`; `mmap` stays available per agent
and should be treated as experimental until this is understood upstream. Decode speed is the same
in all four combinations (measured), so nothing is lost.

## 1c. Orphaned backends (partially fixed)

A gateway terminated by `SIGTERM`/`SIGKILL` leaves its `llama-server` children alive: they keep
the ports, the GTT allocations and their memory. The next start then fails with "exit status 1"
and no output, or the machine thrashes because an old 94 GB model still holds RAM. This actually
happened during the audit (an orphaned embedding backend blocked port 11441 and killed the
embeddings at every start).

Now mitigated, not solved: `reap_orphaned_backends()` kills processes whose `argv[0]` is our
backend command **and** whose command line serves one of our ports; a port preflight refuses to
spawn with a clear message. Note that orphans are re-parented to `systemd --user`, *not* to
PID 1 — a `ppid == 1` check finds nothing on this machine.

Solved in **4.1 (2026-11-05)**: the gateway installs a SIGTERM/SIGINT handler on the tokio
runtime that saves the current context (`save_current_before_stop()`, the 3.5 method) and
stops **both** backends before the server drains — no `PR_SET_PDEATHSIG` needed (the footgun
above no longer matters, and none was added). Only `kill -9` still leaves children behind:
documented, not fixed (design §14).

## 1d. Decode speed varies with sampling, not with the flags

`--spec-draft-sampling greedy` (default) means the draft is greedy while the target samples; the
acceptance rate — and therefore throughput — depends on temperature: 22.2 t/s at `temp 0.0` vs
18.7 t/s at `1.0` for `swift15`, with draft acceptance 0.60 vs 0.44. A "slow" report is
meaningless without the sampling parameters and the machine state.

## 2. Process-lifecycle panics

`inference-backends/src/llamacpp/mod.rs` uses `cmd.spawn().unwrap()`,
`proc_handle.kill().await.unwrap()` and `notifier.send(...).await.unwrap()`; the state manager
has 11 `unwrap()`s, and `BackendController::start/stop/read_state` unwrap their channel sends.

Why it matters: a panic in the supervisor task closes the controller channel, after which every
`start`/`read_state` panics too — one failed spawn wedges the gateway instead of answering 503.
Not observed, but it is the failure mode that matters most for a long-running single-user
service.

Check: replace the spawn/kill sends with logged errors; decide whether a dead controller should
be fatal (process exit) or recoverable.

## 3. The admin surface bypasses the agent policy

`PUT /admin/llamacpp/{llm,embedding}` accepts a full `LlamaCppRunConfigDto` — including `env`
and the sampling arguments. Two consequences under the new model:

* sampling pushed there no longer triggers a restart (it is not part of `group_key`), so it
  silently has no effect on an already-running process;
* `env` *is* part of `LlamaCppRunConfig`'s equality but not of `group_key`, so an env-only change
  restarts, while a sampling-only change does not.

Check: decide whether this endpoint stays as a debug tool, is restricted to agent names, or is
removed.

## 4. `ensure_any_languagemodel_is_served` semantics changed

It now accepts `Starting` and `Stopping` as "something is being served". That is what stopped the
restart storm (36 spawns in 9 s), but it means: opening the chat UI while a *different* model is
loading will not switch to the configured default. Intended — but the UI may display a model chip
that does not match what is actually running.

Check: whether the UI should learn the running model from `/props` instead of from its own state.

## 5. There is no timeout at all now

The wait loop ends only on success, an unresolvable name, or 4 consecutive deaths. A *hang* (wedged
GPU, mmap thrash that never finishes, driver stall) waits forever. That is the requested behaviour,
but it has no escape hatch.

Suggestion (not implemented): `LLAMACPP_MODEL_LOAD_TIMEOUT_SECS`, default `0` = disabled, only
consulted when set.

## 6. `AgentConfiguration.aliases` is unused

The field exists ("additional names for this agent") but nothing reads it. Either implement
alias→agent resolution (which would also solve old names after a rename) or delete it before it
becomes a trap.

## 7. Schema fields that are accepted but not wired

| field | state |
| --- | --- |
| `runtime.slots` | parsed, unused — belongs to the KV-slot work (P2) |
| `runtime.tensor-overrides` | **wired** (2026-11-13): emitted as `--override-tensor`, part of the process identity |
| `runtime.prio` | wired |
| `aliases` | unused (see above) |

`tensor-overrides` was the interesting one and is now closed: on Vulkan the `qwen4exp` per-layer
embedding table already stays host-side by default (measured byte-identical buffer sizes with and
without the override — `CPU_Mapped 27465.95 MiB` + `Vulkan0 78056.39 MiB`), so `-ot
'per_layer_token_embd=CPU'` makes an existing placement explicit rather than changing it.
`cpu-moe`, `moe-cache-mib` and `moe-cache-cpu-share` were added at the same time: they are what makes
the low-RAM profile expressible (8.25 t/s in ~28 GB versus 21.15 t/s in ~82 GiB).

## 8. Overrides kept only for payload stability

`capabilities` and `vocab-type` are stored because they cannot be derived (`vocab_type` is
llama.cpp's own enum) and because removing them would change `/v1/models`. Note that 8 embedding
configs still advertise `["completion"]` — pre-existing wrongness, preserved deliberately. If the
UI ever stops reading those fields, drop them.

## 9. `ContextSize::from(u64)` does not know 262144

`From<u64>` maps 8192…131072 but falls through to `Custom` for 262144, and `alias()` renders a
custom value as `-262144` rather than `-max`. Harmless today (the advertised list uses the
explicit `T262144` variant, and both spellings resolve to the same process), but any new code
that derives an alias from a number will produce the ugly form.

## 10. The configuration directory is a compile-time constant

`gw-server/src/main.rs` resolves `CARGO_MANIFEST_DIR/../staticmodelconfig/static_config_files`.
Two checkouts exist (`mai-server` and `mai-server-vibe`), so a binary always reads the configs of
the tree it was built in. Deploy = binary **and** configs from one tree; a stale binary keeps
reading an old directory.

Check: is that acceptable, or should the path be a runtime argument with the compile-time value
as fallback?

## 11. Startup cost of metadata derivation

95 agent files → 27 unique GGUF files → header parse, including a walk of the tokenizer array (for
`n_vocab`) and the tensor-info table (for `n_params`). Not measured precisely. If startup becomes
noticeable, cache the derived metadata next to the model, keyed by file size + mtime.

## 12. `physical_core_count()` reads sysfs

`/sys/devices/system/cpu/*/topology/thread_siblings_list`, capped by
`available_parallelism()`. Under a cpuset/container restriction this may over-report. A wrong value
here only costs throughput, not correctness — but it silently changes the spawned command line.

## 13. Stable-diffusion paths are unreviewed

`defaultstablediffusionservice`, `stablediffusionjobresolver`, the ComfyUI backend and the whole
`stablediffusioncpp` config surface were not reviewed. One surprising coupling *is* visible from
the chat path: `openairouter` calls `stable_diffusion_service.abort_all()` on **every** chat
completion request.

Check: whether aborting image jobs on every chat message is intended.

## 14. Test coverage gaps

The integration tests use mock services. Nothing spawns a real `llama-server`, so the following
are only verified by hand:

* alias context suffix → `--ctx-size` on the real command line (verified with `bge-m3`, 1.2 GB:
  `-small` → `--ctx-size 8192`, bare name → same process, no second spawn);
* crash-loop guard;
* the readiness comparison across two names in one group.

A cheap automated test could reuse the `bge-m3` trick — it loads in ~2 s.

## 15. UI-side behaviour (outside this repo)

* `GET /chat/tools` answers `403` (seen in devtools) — the UI probes it; unclear whether expected.
* After a 503 the UI shows "Server Error" but keeps its stream state until the resume probe
  finishes, which is why it looks like "still processing".
* The model list contains 529 entries (95 agents × context hints). If that is too much for the
  model picker, the fix is UI-side filtering, not removing the mechanism.

## 16. Findings from the per-profile routes (P1.4 step 1.4)

These came up while wiring `/{profile}/chat/…` and `/{profile}/api/v1/…`; none of them breaks a
request today, all of them matter once KV persistence is switched on.

**a. `/{profile}/chat/sw.js` is forwarded, not neutralised.** The stateless `/chat/sw.js` is answered
by the gateway's inert kill-switch worker (see `chat_ui_service_worker` in `openairouter`), so a
rebuilt llama.cpp UI cannot keep running a precached bundle. The upstream worker filename is
`service-worker.js` in current bundles — that url is neutralised under `/chat` as well since
2026-11-30 (see §44, which was the “loading model” loop). Under a profile prefix the request
lands in the transparent forward of `/{profile}/chat/{*path}` and reaches the *real* upstream
worker, which precaches the document at `/{profile}/chat/`. Risk: stale UI after a backend rebuild
on the profile surface only. Fix (one route + one call, when it is wanted):
`.route("/{profile}/chat/sw.js", get(profile_chat_service_worker))` — and the same for
`/{profile}/chat/service-worker.js`.

**b. Resumable streams are keyed by conversation id only — and there is no gateway-side
registry.** The design (`docs/kv-cache-slots.md` §4) assumed a gateway stream registry whose key
becomes `(profile, conversation_id)`. That registry does not exist: the profile routes forward the
identity untouched and the key space belongs to llama.cpp's replay buffer
(`tools/server/server-stream.cpp`, `g_stream_sessions.get(conv_id)`). Verified against the build we
run (llama.cpp `184f65360`):

| shape | where the identity travels | who builds it |
| --- | --- | --- |
| `POST /v1/chat/completions` | header `X-Conversation-Id: <id>::<model>` | ui, `stream-identity.ts` |
| `GET /v1/stream?conv_id=<id>::<model>&from=N` (reattach) | query, `encodeURIComponent` | ui, `buildStreamUrl` |
| `DELETE /v1/stream?conv_id=…` (user Stop) | query | ui |
| `POST /v1/streams/lookup` | JSON body `{"conversation_ids":[…]}` | ui, `lookupStreamSessions` |

(The `POST /v1/chat/completions/control` request carries the *completion* id plus the model, not the
conversation id, so it is not a fourth identity shape.)

Consequence today: two tabs of the *same* conversation id on two profile prefixes hit the same
server session. Isolating profiles would mean the gateway rewriting an identity it does not own in
all three shapes — including the JSON body of `streams/lookup` — which contradicts the adapter's
"do not interpret upstream content" rule and touches the byte-exact resume path. Half of it (header
only) is actively worse than nothing: the reattach would look up an un-namespaced id and find
nothing.

And it would not even fix the visible symptom: the ui stores its replay offset per conversation id
(`localStorage['<app>.streamResume.<conversationId>'] = {bytesReceived, model}`,
`chat.service.ts`), which is origin-scoped and therefore shared by `/{default}/chat/` and
`/{slot-1}/chat/`. Switching profiles mid-stream would resume at the *other* profile's byte offset
regardless of how the server key is namespaced.

Verdict: **not implemented, deliberately** — an open decision (`docs/PLAN.md` status block,
OPEN line "stream-key isolation"). A clean
fix needs a per-profile storage key in the ui *and* gateway-side namespacing of all three shapes;
neither is possible without a ui change — which the profile design
explicitly avoided. Phase 4 arrived (2026-11-05) and did not touch this: the shutdown-save
hook landed (4.1), the stream-key item stayed open on purpose — ask before fixing
(`AGENTS.md` §5).

**c. Routing accepted every defined profile, not the enabled subset — resolved in P2.1.** It used to be
that `Profile::from_url_segment` matched the whole table (`default`, `slot-1`, `slot-2`, `slot-3`), so
`/{slot-3}/…` routed while `--kv-cache-profiles` did not exist. Now the four profile handlers resolve
through `Profile::from_url_segment_enabled(segment, config.kv_cache_profile_count())`, i.e. the first
N entries with exactly the clamping of `Profile::enabled`, and a defined-but-disabled profile is a
`404` (decision **D28**: one gate for the url surface and the persistence set, so a profile can never
route while persistence ignores it). Consequence for the operator: at the default of 3, `slot-3`
changed from 200 to 404; `--kv-cache-profiles 4` (or `KV_CACHE_PROFILES=4`) turns it on, and the file
stem `p3` is only ever derived from an enabled profile. Unit-tested for every count (`profile.rs`),
integration-tested for the default count (`a_defined_but_disabled_profile_is_a_404`).
Still open at P2.1: the *running-process* surface — the policy line as the gateway prints it, env →
CLI precedence observed from a real argv, and the `404` served by a live router instead of a mock —
was covered by unit tests plus the parse order in `main.rs`, not by a second gateway. **Measured at
P2.2** (three instances on ports 11993-11997 with spare backend ports 11999/11998 and
`--no-default-embedding-startup --no-chatui-model-ensure`, so nothing loaded a model): live router
answers `default`/`slot-1`/`slot-2` → 200, `slot-3` → 404, `nope` → 404, `/api/v1/models` → 200;
`--kv-cache-profiles 4` turns `slot-3` into 200; `KV_CACHE_PROFILES=2` + `--kv-cache-profiles 4` →
4 enabled (CLI wins, as the parse order in `main.rs` claims); `KV_CACHE_PROFILES=2` alone →
`slot-2` 404. Production on 11434 was untouched throughout (200 before and after, both its
`llama-server`s still resident). The startup lines themselves are in `docs/kv-cache-slots.md` §11.

**d. Only `chat/completions` carries the profile into the pipeline.** `/api/v1/models`,
`embeddings` and the `{*path}` fallback are profile-agnostic by design (stateless endpoints,
separate process). Not verified: whether any of them should ever record a `last_used_at` for the
profile.

---

## 17. Findings from the KV-cache store (P2 step 2.2)

The directory + `flock` + filesystem report (`infrastructure::kv_cache_store`). What is reasoned
rather than measured, and what was assumed and then checked.

**a. `statfs(2)`, not the `statvfs(2)` the design names.** glibc's `struct statvfs` has no `f_type`,
and the mount type *is* the check, so the report reads `f_type`, `f_blocks`, `f_bavail` and
`f_frsize` from `statfs(2)` — the same size numbers, plus the type. Deviation recorded in
`docs/kv-cache-slots.md` §11.

**b. The filesystem-type table is only as good as the header it was copied from.** The magics are
the `*_SUPER_MAGIC` values of the *installed* `/usr/include/linux/magic.h` (verified against every
kernel header tree on this box — 6.14, 6.18, 7.0 — and against upstream `master`). Two consequences:
my recollection of an overlay magic of `0x0000ac71` is **wrong** — the installed headers and upstream
say `0x794c7630` — and `stat -f`/`findmnt` on this machine call ext4 `ext2/ext3`/`ext4` while this
code says `ext2/3/4` (the magic `0xEF53` is shared by all three, so no better name exists). An
unknown magic prints as `unknown(0x…)` and is **not** treated as ephemeral: a network or FUSE mount
that this table does not know gets no warning, which is the cheaper error. Only tmpfs, ramfs and
overlayfs warn (ramfs is the design's tmpfs case with a different magic); that set is asserted per
constant, so a future edit cannot silently drop one.

**c. A zero-byte `.lock` stays on disk after the owner dies.** `flock` is tied to the open file
description, so killing the gateway releases it immediately (measured: the next start took the lock
without removing anything), but the *file* remains, as does the directory. Two things follow, both
dealt with rather than noticed: the 2.3 sweep walks `*.slot`, and there is a test asserting the lock
file is not `.slot`-shaped; and an operator who deletes `.lock` by hand does **not** free the lock —
deleting it only means the next two instances create and lock a new inode while a third still holds
the old one, i.e. the exclusion silently stops working. Nothing detects that before phase 3, which
is the honest state.

**d. `used_percent` counts root's reserved blocks as used.** It is computed from `f_bavail` (free
*for an unprivileged writer*), which is the number a save actually competes with — so a freshly
formatted ext4 with 5 % reserved reads as 5 % used here. Documented on the field; not a bug, but it
will look like one next to `df`.

**e. A budget of 0 GiB is reported and then ignored.** On a filesystem with less than the reserve
free (10 GiB or 2 %), `effective_budget_gib` returns 0 — printed as `budget=64 GiB / effective 0 GiB
(…)`, unit-tested, and acted upon by nothing until the 3.4 eviction and the 3.x pre-save headroom
check. 2.2 changes no request path; a "budget 0" line today is information only.

**f. The directory is now created by *every* start, including a test instance.** The default location
is `<dir of the executable>/persisted_kv_caches`, which for `cargo run` is `target/debug/` or
`target/release/`. Measured: a start with no location flag created
`target/debug/persisted_kv_caches/` (with its `.lock`) on a tree where that directory did not exist,
and the same report showed the 2 % branch of the reserve (`1106.2 GiB total, 580.9 GiB available,
22.1 GiB reserve`); it was deleted again after the measurement. So `cargo clean` deletes the caches,
and a probe instance that uses the *same* absolute path as production gets the lock-contention warning
and no persistence (measured with two instances on one directory). That is the design's intent, but it
makes the §10 advice — set an explicit absolute `KV_CACHE_PERSISTENCE_LOCATION` in `run_*.sh` — worth
acting on before phase 3 writes a single blob. The `run_*.sh` scripts in this tree were deliberately
**not** changed in 2.2: they are the operator's, production runs from another checkout, and 2.2 was
to be inert for every request path.

---

## 18. Findings from the startup sweep (P2 step 2.3)

The §12 sweep (`KvCacheStore::sweep`), the manifest type / config key / naming
(`domain::model::kvcache`), and the build identity (`main::llama_build_identity`).

**a. A llama.cpp checkout can hold three disagreeing build identities — only the binary answers
the question.** Measured in `/data0/inference/llama.cpp/build/`: git HEAD `184f65360`, generated
`common/build-info.cpp` stamped `11783/339f3242c`, and the `llama-server` binary there reporting
`build 10087, commit 1f66c3ce1` via `--version`. The production `build-rocm/` binary reports
`11829/184f65360`, matching the audit. So the sweep's current build comes from executing the
configured binary with `--version` (D32), exactly like the spawn resolves it
(`command` relative to `execdir`); the tree and the CMake stamp are never consulted.

**b. `--version` writes to stderr and exits before anything heavy exists.** In `common/arg.cpp`
the handler calls `llama_print_build_info()` (default stream `stderr`) and `exit(0)` during
argument parsing — no model, no socket, no GPU init. Measured cost inside the startup sequence:
44 ms from the store line to the build line. `parse_build_identity` accepts stdout or stderr.

**c. An unreadable build skips exactly one rule (fail-open on deletion).** If the binary cannot be
executed or its output is unparseable, rules 1/3/4/5/6 still run and rule 2 stands down with a
`warn` and a note in the summary (measured with `--llamacpp-execdir /nonexistent`: foreign-build
blob kept, summary says `llama_build rule skipped`). Deleting every blob because the comparison is
impossible would be the worse failure. The flip side is recorded here on purpose: **for the
duration of a run whose binary is unreadable, a stale blob for the real build can survive one
restart cycle.**

**d. Two sweep behaviours go slightly beyond the §12 letter, deliberately.** (1) A blob whose file
name is not `<stem>__<16 lowercase hex>.slot`, or whose key disagrees with its manifest's
`config_key`, is deleted as corrupt — the table only names "config_key not consistent with the
manifest's own fields", but such a blob is unreachable by the (profile, key) lookup and would age
out silently otherwise. (2) A non-UTF-8 file name ending in `.slot` is a blob whose manifest name
cannot be read, so it goes via rule 1. Both are unit-tested; the design §12 status block carries
the same list.

**e. `X.manifest.json.tmp` is not swept.** The §8 write protocol leaves one behind if the process
dies between its write and the rename. It matches neither `*.slot` nor `*.manifest.json` (suffix is
`.tmp`), so the sweep ignores it, and nothing in 2.3 deletes beyond the table. It is a few hundred
bytes; if 3.3's writer leaves corpses in practice the fix belongs there (write-and-rename is
already crash-safe for the *real* manifest — the leftover costs nothing but a directory entry).

**f. Sweep failure is not fatal and not retried until the next start.** An I/O error that is not
"file gone" (unremovable file, unreadable directory) aborts the sweep with a `warn`; the store
stays claimed and persistence stays on. Rationale: deletions are idempotent and every surviving
stale blob is only ever *unusable*, never unsafe — restoring is phase 3's job and re-applies the
same manifest rules there. Not exercised by a live process (hard to plant an unlinkable file in a
plain directory); the error propagation is code-path-reviewed only.

**g. Age is `max(blob mtime, last_used_at)` — a fresh mtime shields an old manifest.** Rewriting
(or `touch`-ing) a blob makes it young again regardless of what its `last_used_at` claims; that is
the design's own formula (§12), and the test suite pins it (`the_age_rule_measures_the_time_since_
last_use_not_since_creation` covers both shield directions). `last_used_at` only starts meaning
something when 3.3/3.4 write and refresh it; until then the blob mtime is the whole age signal.

**h. The build identity describes one execdir only (review F3).** `llama_build_identity` asks
`llm_execdir` only. The env vars `LLAMACPP_EXECDIR_LLM` / `LLAMACPP_EXECDIR_EMBEDDINGS` allow the
LLM and the embeddings backend to point at **different directories**, and therefore at different
builds of the binary; one `llama_build` string cannot describe both, and the sweep's rule 2 is
then only correct for the LLM side. The `--llamacpp-execdir` flag (and the defaults) keep them
identical, so this is a footnote — recorded here because from 2.4 the identity is load-bearing for
what the LLM backend is allowed to *write*, not only for what the sweep deletes. The embeddings
backend gets no `--slot-save-path` and therefore never writes blobs, so a divergent embeddings
build can only cost a stale-entries rule, never a corrupt write.

---

## 19. Findings from the spawn flag and the slot client (P2 steps 2.4-2.5)

**a. The `--slot-save-path` spawn line was not measured from a live process.** At
implementation time the headroom was 18 GiB — below the 40 GiB band of AGENTS.md §1 that allows a
second gateway to load a language model — so the documented fallback was taken: the argument
construction is unit-tested in `inference-backends` (`slot_save_path_args`), and the live evidence
(`spawning llama-server with command: … --slot-save-path …`) is deferred to the operator. It will
appear in the log of the next real LLM start of a gateway built from this tree.

**b. The design's slot-endpoint shorthand is not the wire (D35).** `docs/kv-cache-slots.md`
§16 wrote `POST /slots?id_slot=0&action=save|restore` and §9 wrote that `GET /slots` "returns
`n_past` per slot". Verified against the installed source (`/data0/inference/llama.cpp` @
`184f65360`, `tools/server/server-context.cpp`): the route is `POST /slots/:id_slot` — `id_slot`
is a **path** parameter, `action` a query parameter — and the body must carry `filename`
(checked by `fs_validate_filename`: no path separators, ≤ 255 chars, no control characters — the
`<stem>__<key>.slot` names from `slot_file_name` pass). The slot JSON carries `n_prompt_tokens`,
`n_prompt_tokens_processed` and `n_prompt_tokens_cache`; there is no `n_past` field. The client
is written to the verified wire, and the design's status blocks now say so.

**c. The slot client is wired and verified live (as of the 3.2e closeout, 2026-10-31).**
`kvslotclient` is built, unit-tested (against a local stub server speaking the verified shapes)
and exported; the first callers landed in P3 3.2c (`save_kv`/`restore_kv`) and 3.2d (the §9 case
table in `ensure_requested_languagemodel_is_served`). It has **no wall-clock timeouts** (D20):
a 16 GiB save can take minutes, and a client-side deadline would kill exactly the writes the
manifest-first protocol is built to make crash-safe. **Verified live 2026-10-31** by the manual
swift15 scenario (design §17; probe gateway on the spare backend ports 11999/11998, build
`b12020-0ec4027a2`): 14 turns in `default` past the 2048-token gate (slot at 2146 tokens), a
profile-only switch to `slot-2` saved `p0__3816561f1e1f706b.slot` (2146 tokens / 5 104 238 400
bytes) and proceeded with an empty slot (no blob for a first-use profile), 13 turns in `slot-2`
(2110 tokens), the switch back saved `p2__3816561f1e1f706b.slot` (2110 tokens) **and restored**
`p0__3816561f1e1f706b.slot` (2146 tokens) — **one** `spawning backend` in the whole run, i.e. no
restart on either switch. The post-restore turn re-prefilled **135 tokens** of a 2312-token prompt
(the restored prefix was skipped; the following turn 139 of 2482), and the C1b observation WARNed
the expected `2146 -> 224` shrink when `slot-2`'s first request diverged. Both blobs (4.8 GB
each) sat on disk in `target/debug/persisted_kv_caches`; the log names the right file on every
save/restore. Capture: `logs/kvprobe-32e.jsonl` + `logs/gateway-32e-20261031T221104Z.log`.
What the scenario did **not** exercise: a *model* switch (save-before-stop + restore-after-wait),
the failed-save/failed-restore branches, and the manifest write protocol (3.3) — the blobs
above are manifest-less and will be swept as foreign at the next startup of a *different* build.
(The startup line that used to say "save/restore is not implemented yet (phase 3)" was stale the
moment 3.2d landed and now reads "KV-cache save/restore is live (P3.2)" — fixed in the same
commit as this closeout.)

**d. Save/restore responses are field-pair collapsed in the client.** Upstream answers save with
`n_saved`/`n_written` and restore with `n_restored`/`n_read`; `SlotActionResult` maps both pairs
onto `n_tokens`/`n_bytes` so phase 3 has one shape. A 2xx answer that does not parse is a
`BadResponse` error, a non-2xx (501 "no `--slot-save-path`", 400 bad filename/restore failure,
500) is `Http { status, body }`, a dead backend is `Transport` — all logged at `warn` by the
client.

---

## 20. Findings from the KV slot state (P3 step 3.1)

`DefaultModelsService` now records `current_profile`, `last_known_cfg` and the per-
`(profile, config key)` dirty flags (design §9, §13). What is reasoned rather than measured:

**a. What `ensure_any` records depends on the process state — and one half of it is guarded by
nothing.** Every chat completion (legacy `/api/v1/…`, profile routes, `/model`
commands embedded in the prompt) goes through `ensure_requested…`, so "a chat request is
forwarded to the slot" (§13) is exactly that path. `ensure_any` (the chat-UI *document* load)
forwards no chat request and records nothing **while something is already
`Running`/`Starting`/`Stopping`** — but with the backend `Stopped` it delegates to
`ensure_requested…`, which records `current_profile` *and* marks `(profile, key)` dirty. Both
halves are pinned by tests (`ensure_any_on_a_running_backend_records_nothing`,
`ensure_any_on_a_stopped_backend_records_the_profile_and_marks_it_dirty`). The dirty half is
harmless: the slot is empty by construction at that moment and §15's `n_prompt_tokens` ≥
`--kv-cache-min-tokens` guard skips the save. The `current_profile` half is **not** covered by
any guard — a page load claims the empty slot for its profile. Benign while nothing saves
(3.1); 3.2 has to reason about it explicitly, because its pre-stop `save_kv` keys off
`current_profile`.

**b. A failed switch keeps `last_known_cfg`.** When the backend dies 4 times for the new target
(D20: no wall-clock timeout, the deaths end the wait), the state keeps the configuration of the
dead backend and `current_profile` is unchanged. In 3.2 the pre-stop `save_kv` against it is a
best-effort `Transport` failure — the correct outcome for an empty slot; the flag and the
remembered config simply age out on the next successful serve.

**c. `current_profile` is *requester* bookkeeping until 3.2.** It records the last profile that
had a request *served*, not the profile a blob was *restored into* (restores start in 3.2). A
process that has served requests therefore shows `current_profile = Some(<last requester>)`
while the slot holds nothing of its context (a restart, or a stop, empties the slot without
touching this state) — 3.2's `save_kv` guards on the dirty flag **and** `n_prompt_tokens` from
`GET /slots`, so no phantom save of an empty slot can result (§15: `GET /slots` unavailable →
skip the save). A *fresh* process shows `None` until its first served request.

**d. The config key of a running configuration is derived, not stored.** `config_key_of` hashes
the resolved `LlamaCppConfigArgs` (model path, effective ctx, KV types, flash-attn — §6);
`ensure_requested…` computes it per request from the loader's answer. Two aliases of the same
model+ctx produce the same key (sampling/template fields are not in it), so a `/model` switch
between thinking variants of one process touches one dirty entry, not two.

**e. The dirty key is hashed *before* `wait_until_served` and that is provably the served key —
do not "fix" it.** The deep review of 3.1 (F1) called this a latent inconsistency and asked for
the key to be re-derived from the configuration the wait settled on. Rejected: `wait_until_served`
returns `Ok` only when `*running_config == wanted`, and `LlamaCppConfigArgs`'s `PartialEq` **is**
`group_key()` equality (`inference-backends/src/llamacpp/llamacppconfig.rs`); every input of
`config_key_of` — `model_path`, `ctx_size`, `cache_type_k`, `cache_type_v`, `flash_attn` — is also
an input of `group_key`, so equal group keys imply an equal config key. Divergence is unreachable,
with the *static* loader and without it. And the suggested remedy is the worse direction: the
state after the wait may describe a process another (concurrent) request re-targeted, while
`wanted_cfg` is exactly the context this request wrote into.

**f. `config_key_of` hashes the configured model path; §6/§8 say the canonical one.**
Nothing in the load path canonicalizes: `load_agents` only `is_file()`-checks and
`StaticModelLoader` copies `configuration.model.model_path` verbatim. Today the two are the same
string (measured: every agent JSON carries an absolute `/model_data/...` path and `/model_data`
is a real directory, not a symlink), so the difference is invisible. What must not happen is a
*split*: the key in the blob's file name (3.2: `slot_file_name(profile, config_key_of(cfg))`)
and the `config_key` in its manifest (3.3, hashed from the manifest's `model_path`) have to
come from the same string, because sweep rule 4 deletes a blob whose file-name key disagrees with
its manifest (`kv_cache_store.rs::evaluate_blob`, rule 4) — a split would silently destroy every
blob written, at the first restart after 3.3. **Decided 2026-10-29 (D41):** canonicalize once
per agent at load time (`load_agents`, after the existing `is_file()` check); the config key,
the blob file name and the manifest all inherit the canonical string. Landed in P3 step 3.2a.

**g. Nothing serializes the activation path — the §9 hole 3.2 must decide.** `ensure_requested…`
is called per request and carries no cross-request lock, and a start request whose config differs
*cancels the running process* (`managed-process/src/statemanager.rs`: "a start request that
differs while running queues the new config and cancels the current process"). So two concurrent
requests wanting different models already fight today: each `wait_until_served` re-issues its own
start every 500 ms. For 3.1 (state only) the worst case is a `current_profile` naming the loser
of that fight. For 3.2 the same interleaving lands inside a `save → stop → start → restore`
sequence that takes minutes for a 90 GB model: whose context the restore wrote, and which profile
`current_profile` ends up naming, is not defined. **Decided 2026-10-29 (D40):** one activation
lock for the single LLM slot, **latest-wins** (a later differing start acquires the lock and
cancels the in-flight activation — the loop already re-issues `start` every 500 ms and a
differing queued config cancels the running process), with two new exits in
`wait_until_served`: the state is `Running` a *different* configuration, or the client's HTTP
request is cancelled (axum `cx.is_cancelled()`). No deadline (D20). Landed in P3 step 3.2b —
with one correction, recorded as §20h below.

**h. axum 0.8.x has no observable client cancellation — the D40 disconnect exit is wired at
the port level, not the HTTP layer.** D40's wording assumes a `cx.is_cancelled()`-style check
in the handler. Verified against the vendored source (axum 0.8.8/0.8.9 + axum-core 0.5.6):
`axum_core::body::Body` has no `is_canceled`, no clone, and no cancel API anywhere in the
crate; the request's body stream is fully consumed by `read_request_head_and_body` *before*
the activation wait, and a drained stream returns `None` (not an error) when the connection
is later dropped — a post-body-read disconnect is not observable from the handler. So the
`RequestCancel` parameter (the D40 "CancellationToken-style" seam) is threaded from the
axum handlers with the never-firing `NeverCancelled`, and the disconnect exit is exercised
by the service's unit tests (`a_cancelled_request_aborts_the_wait` with a flip-able
`AtomicCancel`). Consequence is bounded: a vanished client's load runs to completion and the
lock is released (same cost as pre-D40); the re-target exit still lets the next request take
the slot without a fight. A future axum version (or a raw-connection hook) can supply the
real signal by changing only `openairouter.rs::request_cancel()` — the domain is ready.

*(Not a finding, recorded so it stays consistent with the rest of the tree: `kv_state.lock()
.unwrap()` follows the house style — 17 plain lock-unwraps, zero `PoisonError` handling
repo-wide — and its critical sections are panic-free synchronous blocks.)*

---

## 21. Findings from the E3 live A/B/A probe (2026-10-29)

The approved live probe ran against `swift15` on spare ports (11435/11999), 25 turns
(20×A, 3×B, 2×A-back), capture in `logs/kvprobe-e3-20261029.jsonl` + the run's `logs/gateway-e3-*.log`.
Backend build **11946/11976 (tree `2e0d86beb`)** — the `11829` in the docs is stale a fourth
round (the R2 rule: record the build per run). Two things the read-only rounds could not show
are now measured:

**a. C1 (one slot serves every conversation) is the live loss mechanism.** While one
conversation owns the slot, each turn re-prefills **only the new user message** (39–40 tokens —
prefix matching is perfect). The first turn of an *unrelated* conversation B diverges at its
first token and discards A's whole prefix (`seq_rm`); when A returns, its **entire 20-turn
history is re-prefilled** (743 tokens / 5.4 s). No restart, no model switch — exactly the
reported symptom. This is the design gap 3.2's save→restore closes; until then two
conversations on the one slot eat each other (accepted by the operator, now also *measured*,
and made visible by the D39 observation).

**b. The forced `--cache-ram 4096` churns the RAM prompt cache every turn (C7, live).** The
run's log shows `making room for prompt cache entry, removing oldest entry` WARNs on nearly
every turn (server-task.cpp `server_prompt_cache::alloc`, the `bad_alloc` ratchet that
permanently shrinks the limit to 40 % sits in the same function — verified present in 11946).
Signature: **`n_prompt_tokens` fails to grow monotonically** (e.g. 607 → 522 → 448 → 633 over
consecutive turns of one conversation) even though only ~40 tokens re-prefill — `get_slot`
saves the slot to the RAM `prompt_cache` and loads a matching (shorter) entry back over the
live KV (server-context.cpp `get_available_slot` → `prompt_save`/`prompt_load`), so the slot's
token count drops between turns while the next prefix match still hits. The D39 shrink WARN
fired on almost every turn and names it. On this unified-pool box (a 90 GB model resident)
the per-turn clone+memcpy of the slot state is the cost to watch; no decision taken.

**c. A client that drops the reasoning block re-loses the prefix (C2, client-side).** This is a
thinking model: the reply carries the reasoning in `reasoning_content`, and the chat template
renders it back into every assistant turn. A history that omits it re-renders shorter ⇒
divergence at the first assistant message **every turn** (the probe's first run showed exactly
this: `n_prompt_tokens` 183 → 600 → 170 → 2628 → 254). Verified in isolation: echoing
`reasoning_content` reuses the prefix (prompt 63 → 136 tokens); dropping it diverges (110
rendered vs 113 held). The D37 per-key merge fixes the *agent's* kwargs, but a **client** must
still echo `reasoning_content` (or send `reasoning_effort: "none"` consistently) to keep its
own prefix — the gateway cannot recover a history the client did not send. `kvprobe.sh` (repo
root) is the reusable capture: per-turn `re_prefilled` vs `slot_n_tokens` turns a loss report
into one plot.

---

## 22. Vulkan device-loss crash + the shared-GTT question (2026-11-01)

**What happened.** 2026-11-01 05:00 UTC the **production** `llama-server` (the `build-vulkan`
build, port 11440, swift15 `…-cq8-max`, ctx 262144, q8_0 K+V, MTP draft, `mlock`) died mid-
prompt of a ~92 k-token re-prefill (`n_tokens = 90515, progress = 0.99` at t = 595 s,
~150 tok/s): `radv/amdgpu: Not enough memory for command submission` → `ggml_vulkan: device
lost on Vulkan0` → `vk::DeviceLostError` thrown in `common_prompt_checkpoint::update_tgt` →
`llama_context::state_seq_get_data` (SIGABRT, core dumped). The gateway respawned it 8 s
later (by design, D20) and it served again in ~4 s; the 92 k prompt was lost with the process
and re-prefilled from zero. Evidence: the operator's extract in this tree's `tmp/log-extract.txt`
(production logs live in the other checkout, `/data0/dev/rust/mai-server/logs/`).

**The mechanism, and what is and is not established.**

* The failure is **GPU-side (GTT) memory exhaustion in the radv driver**, not a system-RAM
  OOM: "Not enough memory for *command submission*" is radv failing to allocate driver/
  command-pool memory out of the ~115 GiB GTT pool, and the exception is a *consequence*
  of the device loss (the checkpoint code was reading slot state when the device died).
* The production spawn env carried **`RADV_PERFTEST=nogttspill`** (set by the launchers): GTT
  pressure becomes a **hard failure** instead of a spill to system RAM. That is what turns "the
  pool is full" into "the device is lost". **Confirmed 2026-12-22** on build `d0a75b311e`:
  `amdgpu_cs_parser_bos()` returns `-ENOMEM` on a VRAM-only BO validation (no
  `amdgpu_vm_validate() failed` in the kernel log) once the 512 MiB VRAM carveout is full; Mesa
  RADV's `radv_queue_submit()` converts the failed submit to `VK_ERROR_DEVICE_LOST`, and commit
  `37ef73b56` makes llama.cpp fail the graph and keep serving on a dead `VkDevice` (so every
  later request returns `Compute error` until restart). With `nogttspill` removed, Mesa's default
  `gtt_spill` gives VRAM-domain allocations GTT as a fallback (including the discardable
  GE-rings BO, `radv_amdgpu_bo.c:618-638`, `radv_queue.c:991-995`). The launchers now set only
  `GGML_VK_VISIBLE_DEVICES=0`.
* **Not established:** that any specific process caused the 05:00 exhaustion. The 92 k-token
  job's own GTT footprint (KV ~6.4 GB + batch-2048 activations + MTP draft context + radv
  command pools) is a plausible sole cause; what pushed the pool over the top is not
  measurable after the fact. The operator's fix — switching production from `build-vulkan`
  to `build-rocm` — is an empirical test, not a diagnosis; stability after the switch is
  the open observation.

**The correlation with the 3.2e probe (2026-10-31 22:11-22:20 UTC) — recorded honestly.** The
probe was fully torn down ~7 h before the crash (ports 11435/11998/11999 verified free,
84 GiB available, no processes left), so **it did not cause this crash**. But while it ran,
the machine carried **two different GPU stacks at once**: production on `build-vulkan` (radv)
and the probe on `build-rocm` (amdgpu), each with a full copy of swift15's GPU-side
footprint (12 GB weights, ~6.4 GB 262144-ctx q8_0 KV, MTP draft context; the probe added
`--cache-ram 4096` and 2 × 4.8 GB blob writes). Two driver stacks claiming the same GTT
pool is exactly the kind of pressure that primes a command-submission failure on *either*
stack — and `free -g` (the AGENTS.md §1 ladder) never sees it, because on this
unified-memory machine the binding resource for a second backend is the **GTT pool, not
system RAM**.

**Rules recorded (AGENTS.md §1 carries the operative version):**

1. **A probe must use the same llama.cpp build as the production backend currently
   serving** — never run a second, *different* GPU stack on this machine while production
   is live. (The 3.2e probe violated this: it ran `build-rocm` while production ran
   `build-vulkan`.)
2. **Prefer running any weights-loading probe with the production backend stopped**
   (the operator stops/starts services). If it must run alongside, keep the probe's
   GPU-side footprint minimal: a smaller-ctx alias of the same model (KV allocation
   scales with ctx — an 8 k alias cuts ~6 GB of the 262144-ctx allocation) and no
   `--cache-ram`.
3. **`free -g` is necessary, not sufficient** for the "start something that loads
   weights" rung: it measures system RAM, and the resident backend's weights/KV/activations
   draw from the GTT pool that `free` cannot see. The active production build (`build-vulkan`
   vs `build-rocm`) is standing state in `agentic-state/PROGRESS.md` — check it before
   planning any probe.

---

## 23. Findings from the manifest protocol (P3 steps 3.3a-3.3b, 2026-11-01)

### 23a. The unknown-build case is fail-closed in both directions

> **Corrected by §25a (the P3.3 deep review, 2026-11-04), closed by step 3.6 (2026-11-04).** The
> *restore* half of this argument
> holds. The *save* half — "skips the manifest write → a manifest-less blob → sweep rule 1" — is
> true only for a **fresh** entry: the build-identity check precedes the sidecar removal
> (`defaultmodelsservice.rs:448` before `:455`), so a re-save over an existing entry under an
> unknown build leaves the **previous** sidecar standing next to a blob this run's binary wrote.
> The pair is *not* manifest-less (so rule 1 never fires) and no rule can see the mismatch; worse,
> the manifest goes on asserting a `llama_build` this run never observed. See §25a; **fixed by
> step 3.6** (the sidecar now goes before the save, unknown build or not).

`llama_build_identity` is `None` only when the binary did not answer `--version` (pathological —
that binary is what spawns the backend). The code still has to decide, and it decides
fail-closed in **both** directions: **3.3a skips the manifest write** (a manifest-less blob
is sweep rule 1, and the dirty flag stays set so a later save can replace it) and **3.3b
skips the restore *without deleting*** (mirroring the sweep's rule 2 skip — keeping beats
deleting what cannot be matched). Note the deliberate asymmetry: a manifest-less *blob* is
deleted by the sweep, while an *unverifiable* entry is kept. That is rule 2's own
distinction — "we cannot match it" (keep) vs "we can match it and it disagrees" (delete).

### 23b. The 3.2e blobs on disk are manifest-less

The 3.2e live run (2026-10-31) wrote two 4.8 GB blobs into
`target/debug/persisted_kv_caches` **before** 3.3a existed — no sidecars. From 3.3b on,
`restore_kv` rejects a manifest-less blob (deleting it), and the sweep already deleted one
at startup (rule 1). They will be swept at the next gateway start from this tree —
expected and safe (they are restorable only by the build that wrote them,
`b12020-0ec4027a2`).

### 23c. `last_used_at` is refreshed only by a *successful* restore

Design §13 says "last save **or restore**". A failed `POST …?action=restore` is not a use:
the sidecar keeps its old `last_used_at` and the blob's age stays honest. (Refreshing on
*attempt* would let a repeatedly failing restore shield the blob from the age sweep.)

## 24. Findings from the budget policy (P3 step 3.4, 2026-11-02) and the P3.2 review (2026-11-03)

### 24a. The live eviction ran; the two other branches were not exercised live

The 3.4 closeout probe (2026-11-02, spare ports 11435/11999/11998, build-rocm
`b12033-785322d17` — the same binary production serves, `--kv-cache-min-tokens 512
--kv-cache-max-gb 1`, swift15 `-min` alias, 84 → 66 GiB available over the run, production
backends 11440/11441 untouched): the startup sweep deleted the two manifest-less 3.2e blobs
(9.5 GiB, rule 1) live; a profile switch saved `p0__10ff08f9e59802b4.slot` (758 tokens /
776.3 MiB + manifest) — within budget, **no** eviction; the switch back saved
`p2__10ff08f9e59802b4.slot` (1013 tokens / 935.4 MiB + manifest) and the budget pass evicted
`p0` (oldest `last_used_at`, 136 s old) with the log line
`kv-budget: evicted 'p0__…' (profile default, 758 tokens, last used 136 seconds ago, 776.3 MiB)`
and summary `total 1.7 GiB -> 935.4 MiB against the 1 GiB budget`; only `p2` + its sidecar
remained on disk. Capture: `logs/gateway-34c-20261102T051715Z.log`. Not exercised live:
the pre-save 1 GiB free-space skip and the delete-race re-scan (unit-tested only — the
store tests cover both, the skip with a fabricated `FsReport`, the race with a
pre-deleted entry).

### 24b. Pre-existing flake: the stub slot server can miss an early POST

While verifying 3.4 the full `--lib` suite failed intermittently (one test per run,
different tests — `a_present_blob_is_restored`, `a_restored_blob_gets_its_last_used_at_
refreshed`, …) with "the restore/save was not attempted": the POST to the in-test stub
arrives before the `tokio::spawn`ed axum server starts accepting, so it is refused. Verified
pre-existing on the pristine tree (the same failure on `c5f5f37` before any 3.4 change);
3.4's two extra concurrent stubs raise the per-run odds slightly. Not fixed (not asked for);
the gate is run until green, as before.

**Measured again 2026-11-03** (the P3.2 review's gates), and it is worse than "run until
green" implies: 8 consecutive full `--lib` runs, **4 red** (1, 3, 4 and 1 failures) — a ~50 %
rate, and earlier in the same session a run needed a 4th attempt. The failures move between
the tests that POST to a stub (`a_present_blob_is_restored`,
`a_matching_config_on_another_profile_saves_then_restores`,
`a_matching_config_with_no_current_profile_restores_only`,
`a_switch_skips_the_pre_stop_save_below_min_tokens`,
`a_failed_pre_stop_save_keeps_the_flag_and_the_switch_completes`, …) with the same signature
("the restore/save was not attempted"), so same cause: the POST is issued before the
`tokio::spawn`ed axum server accepts.

Still not a correctness problem and still unfixed (not asked for) — but at a coin-flip rate
the gate stops being a signal, so the small local fix is recorded here for whoever asks: bind
the listener before the spawn (`spawn_stub_slots_server` already does exactly that and does
not flake) and hand out the port only once it accepts, or retry only the first connection.

**Measured a third time 2026-11-04** (the P3.3 review's gates): 8 full `--lib` runs, **4 red**
(3, 1, 2 and 1 failures) — same ~50 %, same signature. Still unfixed.

**Measured a fourth time 2026-11-05** (the step 4.1 gates): ~5 full `--lib` runs, **2 red** —
same ~50 %, same signature. Still unfixed.

### 24c. The C1b observation runs outside the activation lock — `last_n_prompt_tokens` can be one observation stale (P3.2 deep review, 2026-11-03: noted, **no action**)

`observe_slot` and its `GET /slots` read happen **after** the activation lock is released
(`ensure_requested_languagemodel_is_served`, the C1b block). Two concurrent requests for the
same `(profile, config key)` therefore interleave freely:

```
A reads /slots → 5000            B reads /slots → 4000 (a real shrink)
B writes last = 4000, WARNs       A writes last = 5000        ← stale, and it wins
```

The stored value ends up higher than the slot's actual prefix, so the *next* observation can
WARN on a decrease that happened between A and B rather than between B and the next request —
i.e. the WARN is real but its arithmetic is one observation off. Nothing is gated on this
value: `last_n_prompt_tokens` feeds no save/restore/skip decision, and `dirty` is written
only inside the lock (mark_dirty / the successful-save clear), so the persistence semantics
are unaffected. Self-correcting on the next request.

Left as-is deliberately. Moving the observation inside the lock would serialize a `GET
/slots` round-trip behind model loads for a diagnostic, which is the wrong trade; making the
write conditional (`store only if > last`) would hide real shrinks. If C1b is ever promoted
from a WARN to a decision input, re-derive this first.

---

## 25. Findings from the P3.3 deep review (the manifest protocol, 2026-11-04)

Report: `agentic-state/archive/DEEP-REVIEW-P3-3.3.md` (tip `1e1b5a8`; no code changed by the
review). Upstream evidence throughout: `/data0/inference/llama.cpp` @ `149f5641b` = **b12098**,
which is what production serves on both `build-vulkan` and `build-rocm` (checked 2026-11-04).

### 25a. CLOSED by step 3.6 (2026-11-04) — an interrupted save leaves a blob its sidecar misdescribes, and neither the sweep nor the restore can see it

> **Closed by step 3.6 (2026-11-04):** §8's step order is restored — `save_kv` removes the
> previous sidecar **before** the save `POST` (a failed removal aborts the save) — and the
> manifest records the blob's length (`n_blob_bytes`, `Option<u64>` + `#[serde(default)]`, no
> format bump) checked in both `evaluate_blob` and `check_manifest_for_restore`, verified
> against a fresh stat **before** the manifest is written. An interrupted save now leaves
> either a manifest-less blob (rule 1) or a blob its sidecar misdescribes (rejected by both
> gates). The two factual corrections to this note's own analysis are marked inline.

§8's protocol is numbered **delete the sidecar → save → write the sidecar**, and the step-1
parenthetical says why: *"so a half-written blob has no manifest"*. The code runs **save → delete
→ write** (`save_kv` posts at `defaultmodelsservice.rs:340`; `write_save_manifest` deletes at
`:455`). The delete was moved so a *failed* save cannot destroy a valid pair
(`a_failed_save_keeps_the_previous_manifest`) — a trade that buys almost nothing, because
llama.cpp writes the blob **into its final path**:

* `handle_slots_save` → `SERVER_TASK_TYPE_SLOT_SAVE` → `llama_state_seq_save_file`
  (`tools/server/server-context.cpp:3214-3268`), and `llama_context::state_seq_save_file`
  (`src/llama-context.cpp:3827`) opens `llama_file file(filepath, **"wb"**)` — truncate the
  destination, stream the state in. No temp name, no rename, nothing atomic.
* The server then makes **two more passes over the same path**, `save_slot_checkpoints` and
  `save_slot_draft`, both `std::ios::app` (`server-context.cpp:2826`, `:2925`). Each pass that
  fails answers the task with an error (`server-context.cpp:3247-3261`) — the earlier draft of
  this note said "only the last pass's failure is reported to the gateway", which is **wrong**
  and immaterial: every failure arm leaves the file truncated or partially written.

So the previous blob is destroyed the moment the save task starts writing, and with the delete
placed after the save, an interrupted save (crash, kill, ENOSPC midway, power loss) leaves a
**partial blob + the previous sidecar**. That pair is undetectable by both gates: `evaluate_blob`
never reads the blob (it stats it for `len()`/`mtime` only — its own tests plant `b"blob"`-sized
dummies and keep them), `check_manifest_for_restore` is the same manifest-vs-manifest/
manifest-vs-model comparisons, and `KvCacheManifest` carries **nothing about the blob** (no length,
no digest) — while every field that could differ is exactly a field that cannot (same run, same
build, same weights, same key). §8's claim *"a crash must never leave a restorable-looking file"*
is therefore **not** satisfied by the implemented order. *(Corrected 2026-11-04 in step 3.6: a
truncated **appendix** is not part of this zombie class — `load_slot_checkpoints` returns 0 with
a WARN, `server-context.cpp:2889-2891`, and the main state restores; the zombie is specifically
**main-payload** truncation.)*

Severity is bounded by upstream, and that is the only reason this is not corruption:
`llama_file::read_raw` **throws** `"unexpectedly reached end of file"` on a short read
(`src/llama-mmap.cpp:265-280`), `llama_state_seq_load_file` catches it and returns 0
(`src/llama-context.cpp:4835`), the task answers `ERROR_TYPE_INVALID_REQUEST`
(`server-context.cpp:3320`), and `restore_kv` logs and proceeds empty. A full-length but zero-filled
blob (ext4 `data=writeback` after power loss) fails the magic check on the same path. What is left
is a **zombie entry**: gigabytes that never restore, that no sweep rule will delete until the age
limit expires, and that two pieces of documentation describe backwards — §15's "save fails → keep
the old file state" and `save_kv`'s own log (`:398`) "the previous blob state is kept" (only the
*sidecar* is).

Both closes **landed in step 3.6** (2026-11-04, operator's call), plus the save-time check:

* **A — follow §8's numbering**: `remove_manifest_if_present` now runs just before `client.save`.
  Every interrupted save leaves a manifest-less blob, which is rule 1, which deletes it. Cost as
  assessed: a save that fails *before opening the file* (invalid slot id, `tokens.serialize()`
  throwing `ERROR_TYPE_NOT_SUPPORTED`) now loses a pair that was still good — the only case where
  the old order was better, and not the crash-shaped failure §8 was written for.
* **B — let the manifest describe the blob**: `KvCacheManifest.n_blob_bytes` (`Option<u64>`,
  `#[serde(default)]` = "written before the check existed", check skipped) stores the blob's
  byte length and is compared against `metadata(blob).len()` in *both* `evaluate_blob` and
  `check_manifest_for_restore`. No new plumbing: the exact number is the save response's
  `SlotActionResult.n_bytes` (`kvslotclient.rs:140`, parsed from the D35 wire, already logged by
  `save_kv`) = `file.tell()` + the two appendix writes. Keeping it `Option<u64>` avoids a
  `format` bump and keeps the "every field is required" fail-closed rule (with the one documented
  exception). A save that returned success but whose blob is not that length now skips the
  manifest (the sidecar is already gone) — the state is caught in the very save that creates it,
  not only at the next sweep/restore.

### 25b. The reason sets **do** agree — with one conditional, one exemption, and two accepted asymmetries

Every `ManifestCheck::Rejected` reason of `check_manifest_for_restore` maps to the sweep rule that
deletes the same pair (rules per §12): no manifest / unreadable / unparseable / unknown `format` →
rule 1 (same arms, same wording); `llama_build` ≠ current → rule 2; model gone / size / mtime /
mtime-unreadable → rule 3 (identical code); `config_key` ≠ hash of its own fields → rule 4 first
half (identical code); `config_key` ≠ the configuration being restored → **rule 4 second half**,
because `restore_kv` names the blob with the wanted key, so "manifest key ≠ wanted key" ⟺ "file-name
key ≠ manifest config_key". The sets agree; nothing the restore deletes would survive the next
sweep.

**3.6 adds one row, and it agrees too** (P3.6 deep review, 2026-11-05): `n_blob_bytes` is
`Some` and the blob's length differs → the sweep deletes the pair and the restore answers
`Rejected` (same wording in both), placed *before* the build-unknown branch in **both** gates —
a length mismatch is a byte-level fact about the pair, build-independent, so neither gate waits
on build knowledge to act (the same safe-direction asymmetry already recorded for rules 1/3/4/5
under an unknown build). The restore side's stat-failure arm (`Rejected`, pair deleted) has no
sweep counterpart — the sweep aborts on the same I/O error (`run_kv_cache_sweep`: warn, next
start sweeps again); both directions are fail-closed, and the state is reachable only in a
TOCTOU / hard-I/O shape (§26c).

* **Conditional (D32's fail-open):** a sweep that cannot determine the build skips rule 2, so a
  foreign-build blob rejected at restore time can survive *that* sweep. It can never also be
  restored (that run's restore answers `UnverifiableBuild`), so the two paths cannot be both
  permissive. Documented, accepted.
* **Deliberate exemption:** the restore implements no age check (rule 5), because §12 runs the
  sweep *before the first spawn* and never deletes while a backend runs. Consequence, now stated:
  a gateway whose **uptime exceeds `--kv-cache-max-age-days`** still restores — and refreshes
  `last_used_at` for another full period — a blob that a restart would have deleted. The age limit
  is startup hygiene, not validity, and it is soft for long-lived processes.
* **Asymmetry in the safe direction:** under an unknown build the restore bails out of the whole
  check and deletes nothing, while the same run's sweep still deletes on rules 1/3/4/5 (none of
  which needs the build). Restore is the more conservative of the two; such a run accumulates blobs
  it cannot use. Accepted (§23a's asymmetry argument is correct *for the sweep* — only its save-side
  application was wrong, §25a).
* Two notes from the same comparison: both paths stat **`manifest.model_path`** and tie it to the
  request only through `config_key_of` (FNV-1a/64 — fine against accidents, not against an adversary
  that can name files; identical in both paths, so no asymmetry); and an orphan *sidecar* (blob
  already gone) is not cleaned up by `restore_kv` — its `is_file()` check returns first — but by
  rule 6 at the next start, matching §15's "no blob → nothing to restore".

### 25c. `GGML_ASSERT` is **not** compiled out in Release — but the manifest is still the only identity gate

The sentence "upstream validates only magic+version and `GGML_ASSERT` is compiled out in Release"
(§8, D11, D26, and the module docs) is half wrong on b12098: `GGML_ASSERT(x)` is
`if (!(x)) GGML_ABORT(…)` **unconditionally** (`ggml/include/ggml.h:287-288`); `NDEBUG` guards only
`GGML_UNREACHABLE`. And the dominant outcome for a *complete but wrong* blob is neither corruption
nor an abort: the kv-cache restore throws catchable `std::runtime_error`s (`"n_stream mismatch"`,
*"mirrored cache holds cells this one does not"*, *"failed to restore kv cache"*,
`src/llama-kv-cache.cpp:2287-2350`) which the same wrapper turns into an HTTP error → empty slot.
What **is** true, and is the whole reason the manifest exists: the blob carries **no identity** —
`state_write_data` still carries the comment `// TODO: add more model-specific info which should
prevent loading the session file if not identical`. Model file, ctx size, KV types, flash-attn and
build are not in the blob, so only the gateway can refuse to hand it over. D11/D26 unchanged;
their rationale column and risk R1 now say "identity is not in the blob; what upstream does check
fails loudly (error, or an assert → `SIGABRT` of the serving backend) — the manifest is the only
gate on identity, and its job is to not make the request at all".

### 25d. The §13 budget pass runs *before* the activation's restore — it can evict the blob about to be restored (**P3.4's** item)

`enforce_budget` is called at the end of `save_kv`, i.e. before the `restore_kv` of the same
activation, and §13 protects only "the file just written". With a budget that fits ~2 blobs the
pass following `save(A)` deletes `B`, and `restore_kv(B)` then finds no blob and proceeds empty — at
the 3.4c probe's `--kv-cache-max-gb 1` that is the normal outcome of a second switch; under the
default 64 GiB it needs ~13 entries of the 5 GiB class. Not a defect against §13 as written. If the
ping-pong is unwanted: exclude, or move the pass after, the entry the activation is about to
restore. To be settled with the P3.4 review (which is not queued).

For the record on §23c, which the review **upheld**: the refresh happens only after a successful
restore, rewrites the *checked* manifest (so `saved_at`, `llama_build`, the model facts and every §6
field survive), and `scan_budget_entries` falls back to the blob mtime with `Option` ordering
putting a missing time first — so manifest-less blobs are evicted before dated ones and the restore
refresh is load-bearing for the LRU.

### 25e. `slot_file_name` does not validate its stem against `parse_slot_file_name` — noted, **no action**

`parse_slot_file_name` rejects a stem containing `__` (it splits once and requires the key to be
exactly 16 hex), so a hypothetical stem like `p0__x` would write blobs the next sweep deletes as
corrupt. Unreachable with the closed table (`p0`-`p3`, `domain/profile.rs:47-51`); one
`debug_assert`/test in `slot_file_name` would close it if a profile is ever added.

### 25f. `llama_build` identifies a *commit*, not a *backend* — a Vulkan blob restores on ROCm (noted, **no action**, unverified either way)

Related to §18h but a different axis: the identity is `b<build>-<commit>`, and measured 2026-11-04,
`build-vulkan/bin/llama-server --version` and `build-rocm/bin/llama-server --version` both report
`build 12098, commit 149f5641b`. Two backends of one commit are therefore **indistinguishable to
rule 2 and to the manifest**, and the operator does switch between them (rocm → vulkan 2026-11-04,
and the §22 switch the other way). Whether the slot state file is backend-independent was **not**
established here — llama.cpp's seq-state format looks device-agnostic (raw KV bytes + sinfo), but
that is a reading of the writer, not a measurement. If a cross-backend restore is ever suspected,
this is the assumption to test; D16 covers the *commit drift* half, this note is the *backend*
half.

---

## 26. Findings from the P3.6 deep review (the §25a fix, 2026-11-05)

Report: `agentic-state/archive/DEEP-REVIEW-P3-3.6.md` (tip `6168018`, target `97dc977`; no code
changed by the review). **Verdict: no defect** — the four planned focus areas (the
delete-failure abort, the `None` length semantics, the §25b reason-set agreement, the
durability note) were re-derived against the code and the installed llama.cpp @ `149f5641b`
and upheld. Four notes:

### 26a. The delete-failure abort is correct and placed after every skip gate — its arm is untested

`save_kv` runs the gates in this order: dirty → `GET /slots` + `min_tokens` → pre-save space
(fresh `statfs`) → **`remove_manifest_if_present`** → `client.save`. A save skipped for
min-tokens, free-space, or an unavailable slot table therefore never removes the sidecar;
only a save about to `POST` does. A failed removal warns and returns **before** the `POST` —
the previous pair stays untouched and the dirty flag stays set (the log line and the doc
comment say exactly this). The accepted cost of close-A (P3.3 review) is unchanged: a crash
between the unlink and the `POST` leaves the old *blob* manifest-less (rule 1) — a still-valid
pair lost in a fraction-of-a-save window, rebuilt by the flag's retry. The abort arm itself is
untested: making `remove_file_if_present` fail needs an I/O error on the sidecar (EACCES/EIO
class), which a root test user cannot produce with permission bits, and the arm is four
lines. Noted, **no action**.

### 26b. `None` length semantics: a pre-3.6 zombie pair is cleaned only by rule 5 (age) — none known on disk

`n_blob_bytes` is `Option<u64>` + `#[serde(default)]`; `for_save` always writes `Some`, so
`None` arises only by parsing a pre-3.6 sidecar, and both gates skip the check for it
(`if let Some`). `KV_CACHE_MANIFEST_FORMAT` stays `1`, and the struct has no
`deny_unknown_fields`, so a newer sidecar also parses under an older gateway (field ignored)
— cross-version readability in both directions without a format bump. The one blind spot,
stated: a `None`-length sidecar next to a **short** blob (the §25a zombie shape, creatable
only between 3.3a's order and 3.6) is not detectable by the new check, and a failed restore
*attempt* does not delete the pair (§15: "restore fails → log, proceed empty") — so such a
pair is cleaned **only by sweep rule 5**, ≤ `--kv-cache-max-age-days` plus one start. It can
never be *restored*: any main-payload truncation throws upstream (`llama_file::read_raw`'s
short read, or a content check), `llama_state_seq_load_file` catches it
(`src/llama-context.cpp:4835-4844`) and returns 0, and the task answers an HTTP error →
empty slot. Bounded, self-cleaning. No such pair is known on disk: the 3.2e manifest-less
blobs were swept in the 3.4c probe, the 3.4c live saves completed cleanly (§24a), and no
crash interleaving has ever been exercised. Noted, **no action**.

### 26c. Stat-failure asymmetry: the restore check `Rejected`s (pair deleted) where the sweep aborts

In `check_manifest_for_restore`, a blob that cannot be stat'd (with `n_blob_bytes: Some`)
is `Rejected` → `restore_kv` deletes blob + sidecar. The sweep's counterpart of the same
state is `fs::metadata(&blob)?` in the sweep loop, which **aborts the whole sweep** with an
I/O error (`run_kv_cache_sweep`: warn, "the sweep stops here for this run … the next start
sweeps again"). Restore deletes, sweep defers. Reachable only in a TOCTOU (the blob vanishes
between `restore_kv`'s `is_file()` and the check's `metadata` — then only the orphan
*sidecar* is deleted, which is exactly sweep rule 6 at the next start) or a hard I/O error on
the blob while the sidecar is still readable. Both directions are fail-closed, and the delete
matches §15's "manifest mismatch → log, delete blob+manifest, proceed empty" and the
sweep's own rule-1 stance on unreadable manifests. Noted, **no action**.

### 26d. The durability note holds — the residual is caught at load time, not by B

Verified in code: `remove_file_if_present` is a bare `fs::remove_file` and
`write_manifest_atomic` is `fs::write(<sidecar>.tmp)` + `fs::rename` — neither fsyncs the
directory (nor the tmp file), so after a **power loss** both the pre-save unlink and the
final rename can be unjournaled, and data blocks can lag the journaled `i_size` (the save-time
stat reads `i_size`, which the page cache updates at write time, not writeback time). After
a power loss, a surviving *old* sidecar sits next to one of: (1) the intact **old** blob —
an honest pair, restorable, not a defect; (2) a **partial new blob** — shorter than the old
claim whenever the new full length equals the old claim (the common re-save case), detected
by B; at other lengths a partial write of exactly the old length passes B but is a truncated
*new* main payload, caught at load time; (3) a **full-length zero-filled** new blob
(`i_size` journaled, data not written back) — passes B, caught at load time: the magic check
if the zero region covers the first 8 bytes (`state_seq_load_file` returns 0 on a bad
magic/version, `src/llama-context.cpp:3773-3784`), the content checks if it is mid-file (the
arch string is the first field of the state payload — `state_read_data` throws "wrong model
arch" on a zero/empty read, then the kv-cache structural checks); (4) the **new** sidecar
next to a partial/zero new blob — case 3 applies unchanged. "Never wrong KV" in full: a blob
at `<stem>__<key>.slot` was written by a save of the slot running **exactly** the
configuration whose key is in the file name (the §9 table saves only the running
configuration, and the `POST` names the file by it) — a byte-corrupted variant of *that*
save fails the load-time checks, and a blob of *another* configuration cannot sit at that
path. One sharpening of the PROGRESS note: the catch for the residual is **at load time**
(magic/content), not by B — B closes the *length* class, upstream's checks close the
*content* class; and there is **one power-loss interleaving that restores successfully** — a
truncation landing exactly at the main-payload boundary (main payload complete, the
auxiliary appendices missing), where `load_slot_checkpoints` / `load_slot_draft` return 0
with a WARN (the §25a severity correction) and the restore completes with the full main
state: the appendices are auxiliary (sinfo checkpoints, MTP draft), their absence is
upstream's own tolerated state, and no manifest field short of a digest could catch it —
which is deliberately not added (§8 keeps the length as the cheap 99 % of the check).

---

## 27. The request-path model resolution and the route surface (2026-11-09)

**Method caveat, and it applies to all of §27:** these were read off the source in small chunks, not
run. In that session the context-mode hooks failed `NODE_TOO_OLD` (Node 22.23.2 vs the ≥ 24.15.0 they
need), which replaced `bash`, `ctx_execute` and large `read` results with boilerplate — so there are
no greps behind the "only caller" style claims and nothing here was compiled. Each item named what to
check; the checklist was U1-U9 in the P5 plan (now closed, `agentic-state/archive/P5-CHAT-MODEL-ROUTE-CONTRACT.md`).

**Closed later the same day**, with Node 24.22.2: U1-U9 ran (answers in §5 of the task file), the gate
set ran green, and one item here was itself corrected — the redirect is `308` (axum's
`Redirect::permanent`), not `301`, and it **landed** as `307`. **Decided as part of P5**
(`docs/kv-cache-slots.md` §21, `docs/PLAN.md` D43-D50); apart from that redirect, **no code
changed yet**. Verified since: `get_running_languagemodel_alias` really does have exactly one
request-path caller (`openairouter.rs:514`).

### 27a. Model resolution reads the process, not the conversation — and three things hinge on it

`openairouter.rs::post_chat_completions_impl` builds
`default_model_alias = get_running_languagemodel_alias().await.unwrap_or(default)`, uses it to
normalize the payload, and falls back to it when the request names no model. `get_running_
languagemodel_alias()` returns the alias of the **running** `LlamaCppConfigArgs` — the alias that
first started that process. So a model-less request runs on whatever last loaded a model, which is
what the operator hit: a browser chat (bare route) interleaved with an MCP tool's own completion on
`/slot-1/api/v1/…` naming another model keeps talking to the tool's model afterwards.

The one resolved string drives three things, which is why the blast radius is bigger than "wrong
name":

1. **the process** — `ensure_requested_languagemodel_is_served(profile, requested_model)`;
2. **the request defaults** — `get_request_defaults(&requested_model)` → `apply_request_defaults`
   (sampling, `chat_template_kwargs`, `reasoning_effort`). Two aliases can share one `group_key()`
   while belonging to **different agent files**, so the fallback can select another agent's chat
   template for a conversation the user never pointed at it;
3. **the KV attribution** — `mark_dirty(profile, &config_key)` for the resolved configuration, so a
   mis-resolved turn marks `p0__<other key>` dirty and the conversation's real `p0__<key>` ages out.

Check: U1 (is `post_chat_completions_impl` really the only request-path caller of
`get_running_languagemodel_alias`?), U8 (does llama.cpp reject a `model` name it does not serve, i.e.
does the planned forced rewrite of `payload["model"]` change any backend behaviour?).

### 27b. The `/model` prefix is scanned on every route and mutates the request body

`extract_model_override_from_last_user_text_in_chat_completions_request` runs in the shared
completion path, so a **tool or API payload** whose last user text starts with `/model ` re-targets
the one process *and* has its message content rewritten (`process_last_user_prompt_in_completions`
writes the stripped text back). In agentic traffic this is reachable by accident — a document about
this gateway, a prompt quoting `/model`, a replayed history. Also noted: the helper only reads
**string** content, so `/model` inside a multimodal content array is silently *not* a command.
Fixed by D44/D45 (chat route only). Check: none needed beyond the tests in P5.2.

### 27c. The route surface has three kinds of 404 and two of them are silent; `api/v1` beyond
`chat/completions` and `embeddings` resolves no model at all

* `.route("/api/v2/{*path}", any(|| … NOT_FOUND))` is an **explicit** 404 for a version that nothing
  claims — the root `.fallback(unmatched_route)` would answer the same `404` *and log it*. The
  explicit route therefore hides the mistyped-version case, which is the one worth seeing.
* `profile_api_dispatch` answers `404` for a non-routable first segment (unknown name, disabled
  profile per D28, and — from P5 — `default`) **without any log line**: the wildcard route claimed
  the path, so `unmatched_route` never runs. After P5.1 the `/default/…` typo becomes exactly this
  silent case.
* `api_fallback_impl`'s `warn!("unexpected {method}-request to {api_path}")` **loses the profile**,
  because the profile dispatcher passes only the tail.
* `/api/v1/{*path}` (e.g. `/api/v1/completions`) forwards without touching model resolution: no
  `/model`, no `ensure_*`, no `apply_request_defaults`. Whatever is loaded answers. That is the
  deliberate transparent pass-through (`/props`, `/tools`, `/cors-proxy` depend on it) — but it means
  a tool using a non-`chat/completions` endpoint is outside every rule in this file.

Settled by D46 (the gate is the **version segment**, not the suffix; `404` never `403`; all three
classes log distinctly; the fallback line names the profile).
**U7 answered, and U7 undercounted (corrected 2026-11-12, P5.1b):** the claim was *two* tests assert
`/default/api/v1/models` → `200` — `profile_api_models_are_open_and_answered_by_the_gateway`
(`chat_ui_integration.rs:787`) and `stateless_routes_are_unaffected_and_the_removed_agent_surface_stays_gone`
(`:997`). There were **three**: `a_defined_but_disabled_profile_is_a_404` looped
`["default", "slot-1", "slot-2"]` against `/{segment}/api/v1/models` expecting `200`, so it pinned the
same thing without naming `/default/…` in the grep U7 ran (the segment is interpolated, which is exactly
why a literal-string grep under-reads this file). All three moved to the `404` side in P5.1b —
`default` now joins the rejected-segment lists, and `/api/v2/models` plus `/slot-1/api/v2/models` joined
the 404 + logged cases of `unmatched_paths_answer_404_and_are_logged`, which also pins the class-2 line
(`profile segment 'default' does not route`) and the profile-named class-3 forward.
Two tests were deleted with their routes (`profile_chat_document_and_ui_calls_carry_the_profile`,
`profile_chat_redirects_to_the_trailing_slash`) and replaced by one that pins the removed shapes as 404:
the integration count is **31**, not 32.

### 27d. `/stop` does not stop stable diffusion, and the KV identity state survives the stop

Reading the `/stop` branch: `save_current_before_stop()` (3.5) → stop the LLM manager → stop the
embeddings manager (D42) → the synthetic SSE reply. `stable_diffusion_service().abort_all()` is
further down the **normal completion path**, not in the `/stop` branch — so `/stop` leaves an
`sd-cli` job running. The operator's intent (recorded as D48) is "make the server idle": every
`llama-server` **and** the SD work, with everything coming back lazily from ordinary requests.
Separately: after a stop, `KvSlotState.current_profile` still names a profile whose slot no longer
exists, and `last_known_cfg` is untouched — the state asserts a live context that is gone. Behaviour
is not obviously wrong (the next request takes the `Stopped` branch and re-activates), but the
state is dishonest, and honesty is what the 3.1 state is for.
**U4 answered:** `abort_all()` → `DefaultStableDiffusionService::abort_all` → the adapter's
`config.stop()` → `StableDiffusionCppConfig::stop` (`inference-backends/src/stablediffusioncpp/
stablediffusionconfig.rs:580`) takes the kill sender, sends, and **awaits** `killed_receiver` — it
kills the child and waits for it, it does not merely cancel. So D48's SD half is **one awaited call**
in the `/stop` branch, no extra machinery.

### 27e. A model-switch save/restore **across a restart** has never been exercised live

**CLOSED 2026-11-11 by step P5.0 — measured PASS**, see §28: the blob written before the stop was restored after a reload of the same configuration and the next prompt re-prefilled **24 of 710** tokens. What follows is the question as it stood before the run.

3.2e's live run (2026-10-31) was a **profile-only** switch on one model: `save p0` → `restore p0`, no
restart (`docs/unreviewed-areas.md` §19c). The path P5 leans on is different: `save p0 (config A)` →
**stop A** → start B → … → **stop A again** → restore `p0__<keyA>` into a freshly loaded process. The
manifest allows it (same build, same config key, same model file) and the §9 case table implements
it, but no run has ever shown that the restored context is *usable* after the reload. This is the
precondition for the whole "pay a switch instead of losing a prefix" argument (135 of 2312 tokens
re-prefilled, §19c) — step **P5.0** runs it on two small models, spare ports 11999/11998, same build
as production, and records the outcome here. Related: alternating two very large models is the worst
case for the unified pool (§22).

### 27f. The admin API is the one way to make the KV state lie

`PUT /admin/llamacpp/llm` takes a full `LlamaCppRunConfigDto` and calls
`languagemodelmanager_service().start_llamacpp_process(..)` directly — no agent policy, no
`activation_lock` (D40), no §9 case table, no save of the outgoing profile, and (from P5) no respect
for the tracked chat model. README already lists it as a known gap; P5 **withdraws** it (D47) instead
of hardening it, because the operator's actual levers are the harness settings (agentic) and `/model`
(chat), and its read side is replaced by `/model` with no argument (D50).
**U3 answered:** four sites — the router (`application/modelmanagerrouter.rs:34,40`), its mount
(`main.rs:830` via `application/mod.rs:19`), an example that exercises it
(`gw-server/examples/start_model_via_admin_api.rs`, deleted together with the router), and the
operator's own `gw-server/http/curl.sh:7` (`ENDPOINT_URL=…/admin/llamacpp`) — ask before editing an
operator script; leaving it pointing at a removed route is a 404 in a file only they run.

---

## 28. P5.0: a model-switch save/restore **across a restart** — measured PASS (2026-11-11)

**Method.** Probe gateway from this tree (`target/debug/gw-server`, tip `81fc38e`), HTTP
`127.0.0.1:11543`, backend ports **11999/11998** (spare — rule A of `AGENTS.md` §1: a second instance
reaps a live backend by binary + port), `--rocm` = `/data0/inference/llama.cpp/build-rocm/bin/llama-server`,
which is the **same build the box is serving with** (`b12242-3b4d6ab3f`, the identity the sweep itself
reads from the binary), a private store `target/debug/kvprobe-p5-00b`, `--kv-cache-min-tokens 512`,
`--no-default-embedding-startup`, `--no-chatui-model-ensure`, `LLAMA_SERVER_SLOTS_DEBUG=1`. Two small
models on **one profile** (`default`, the bare `/api/v1/chat/completions`), both at `-small` ctx
(32768): A = `qwen3.8-27b-thinking-swift15-gsq-rco-iq3-small` (12.1 GB) and B =
`qwen3.8-27b-byteshaped-small` (13.1 GB) — different model files, therefore different `group_key` and
config key. Live histories (each turn's real reply appended, the §4 method of E3/3.2e); driver
`tools/probes/kvprobe-p5-0.py`, bounded harness `tools/probes/p5-0-job.sh`, capture
`logs/kvprobe-p5-00b-20261111T065557Z.jsonl` + `logs/gateway-p5-00b-20261111T065557Z.log`. 97 GiB
available before the run; the operator's own `llama-server` (port 11442) stayed up and untouched.

| step | prompt tokens | tokens actually evaluated | the slot after |
| --- | --- | --- | --- |
| A1 t1 (cold A) | 350 | **350** (2800 ms) | 528 |
| A1 t2 | 547 | 19 | 581 |
| A1 t3 | 603 | 22 | **686** |
| switch A → B | — | `kv-save: wrote 686 tokens (1616952616 bytes) to 'p0__c723d40bc0711ba2.slot' (+ manifest) … the dirty flag is cleared` (06:57:02, **before** the stop) | A stopped |
| B t1 (cold B) | 67 | **67** (752 ms) | 179 |
| B t2 | 204 | 25 | 351 |
| switch B → A | — | A reloads: `slot load_slot_ch: restored 9 context checkpoint(s) from '…/p0__c723d40bc0711ba2.slot'`, `load_slot_dr: restored the draft state`, `kv-restore: restored 686 tokens (1616952616 bytes) from 'p0__c723d40bc0711ba2.slot' for ('default', c723d40bc0711ba2)` (06:57:39) | 686 back in the slot |
| **A2 t1** | **710** | **24** (1582 ms) | 758 |
| A2 t2 | 789 | 31 | 839 |

**Pass criteria met.** The log names the restore of `p0__<keyA>.slot` after A reloads, and the next
prompt re-prefilled 24 of 710 tokens — **96.6 % of the restored prefix skipped**, better than 3.2e's
135 of 2312 (§19c) and the same shape: the 24 are the new user turn plus what the template adds around
it. The pair survived the detour intact — the manifest's `n_blob_bytes` (1 616 952 616) equals what the
save wrote and what the restore read, `n_tokens` 686, `llama_build` `b12242-3b4d6ab3f`, `ctx_size`
32768, and `last_used_at` was refreshed by the restore (`06:57:39`): §23c, now on the restart path. One
`spawning backend` per model, no death, no `503`, no assert in this run; driver 108 s, whole job 133 s
including teardown, both loads from page cache. **A first run the same morning (03:28) reached the same
restore with the same shape — 24 of 774 tokens — even though its detour model never served a turn**
(28c), which is a second data point for "the blob does not care what the slot did in between".

The store ended with **one** blob: B's 351-token context was never saved, because `min_tokens = 512`
gates the save (§10) — correct behaviour, and worth stating plainly, because a *short* detour loses the
detourer's context by design. At the shipped default (`min_tokens = 2048`) this entire run would have
saved nothing; that is why the probe used `512` and a private store.

**P5's premise is verified**: paying a model switch to keep a prefix is the right trade
(`docs/kv-cache-slots.md` §21.5), so P5.2's tracked-chat-model fallback does not silently cost a full
re-prefill per tool turn. Risk R7 of the task file is closed.

### 28a. The C1b "prefix shrank" WARN fires on every restore-across-a-restart, and it is a false alarm

Both runs logged, immediately after a **successful** restore:
`KV prefix for ('default', config key c723d40bc0711ba2) shrank 581 -> 0 tokens - a divergence (or
eviction) discarded the cache since the last request` (first run: `684 -> 0`). Two things compose: the
freshly loaded process reports `n_prompt_tokens_processed = 0` right after a restore (`/slots` showed
`slot_processed: 0` while `n_tokens` was already back at 758), and `last_n_prompt_tokens` is itself one
turn stale, because the C1b observation runs outside the activation lock — **§24c**, whose "can be one
observation stale" is now seen live, visible as `581` where the last request had 686. No action taken
(not asked for). What a reader of a log needs: **a `… -> 0` shrink WARN right after a `kv-restore` line
is the restart, not a lost cache** — and the wording says the opposite, so this entry is the
counterweight until someone rewords it.

### 28b. The 4.1 shutdown save does **not** run when the signal reaches the whole process group

The job's teardown sends `SIGTERM` to the gateway's **process group** (the probe starts it with
`setsid`; `systemd` does the same by default, `KillMode=control-group`). The log:
`06:57:45.337 SIGTERM received - saving the current profile and stopping the backends` →
`06:58:07.444 WARN kv-save: GET /slots unavailable (kvslotclient transport failure: client error
(SendRequest)) - skipping the save for ('default', c723d40bc0711ba2)` → `server shutdown`. The backend
was SIGTERMed at the same instant, so `save_current_before_stop()` (4.1 → 3.5) found a dying slot,
blocked ~22 s on it (llama.cpp's own shutdown grace), then took its documented skip path — dirty flag
kept, previous blob untouched and still valid. Measured consequence: the last two turns (839 tokens)
were **not** saved.

This is a **scope statement about 4.1, not a defect claim about it**: `save_current_before_stop` is
unit-tested (3.5), and 4.1's live check ran a *model-less* gateway — so "a signal to the gateway alone
writes the blob in time" has still never been observed either way; only this failure mode has. If the
shutdown save matters operationally, the two open questions are whether the operator stops the service
with a group kill, and whether the save should skip fast instead of waiting 22 s on a slot that is going
away. Neither is decided here.

### 28c. `load_agents`' "usable" does not mean "starts", and one unstartable config costs ~2 minutes

The first run's detour model, `gemma-4-12b-it-ud-q8-k-xl-small`, aborted every time:
`/data0/inference/llama.cpp/src/llama-graph.cpp:232: GGML_ASSERT(ubatch->embd_state && "this graph
requires a state embedding, see llama_batch_ext_set_embd_state()")` → SIGABRT, at build
`b12242-3b4d6ab3f`. That configuration is one of the **"loaded 99 usable agent configuration(s)"** the
loader reports: "usable" means the GGUF header parsed, not that a process can run, and the loader does
not try. Under D20's no-deadline policy one request against such a model costs 4 spawn/abort cycles and
`died 4 times in a row - giving up` — measured 81.6 s and 69.2 s of wall clock for the two requests,
each ending `503`. Not a gateway bug (llama.cpp aborts), but it is the shape of the worst case a client
can pay for, and it says something about the surface: any of the 99 aliases may be in that class, and
nothing distinguishes them until someone pays ~90 s to find out. Recorded, **no action** (not asked
for); an alias the operator cares about can be checked with one request on a spare port.

### 28d. Through the gateway, `usage.timings` is gone — so `kvprobe.sh`'s `re_prefilled` reads `null`

Every turn of both runs recorded `re_prefilled: null` while the same completions printed
`slot print_timing: … prompt eval time = 1581.79 ms / 24 tokens` on the backend's stderr. 3.2e's capture
(`logs/kvprobe-32e.jsonl`, build `b12020-0ec4027a2`) read that number from `usage.timings.prompt_n`, so
between that build and `b12242-3b4d6ab3f` the field stopped arriving through the gateway — **which side
is responsible is not established** (llama.cpp no longer sending it in a non-streaming OpenAI response,
or the gateway not forwarding it), and it was not worth a third GPU run to find out. Consequence for
whoever probes next: take the measurement from the gateway log's `prompt eval time` lines (what §28's
table uses), not the response body — and treat any client-side "how much did I re-prefill"
instrumentation on this build as blind.

### 28e. Probe-methodology notes, so the next one is cheaper

* **A probe is a bounded dispatched job** (`AGENTS.md` §1 D): one tool call starts it, the job's own
  `trap` kills the gateway's process group plus any backend on the probe ports, and the call returns
  only after a `CLEAN` line. This run: `timeout … 300 bash tools/probes/p5-0-job.sh` → driver 108 s, job 133 s,
  `TEARDOWN … gateway procs [none] backend procs [none]` / `CLEAN`, `timeout` never fired. A fire drill
  of exactly that teardown (gateway up, no request sent, group-killed) ran *first*, before any weights
  moved.
* A **fresh store directory per run** — otherwise a previous run's blob is a second, invisible
  explanation for "the restore succeeded". The config key is stable across runs (both of these wrote
  `c723d40bc0711ba2`), so reuse leaves no trace in the log.
* The `-small` ctx suffix is what keeps a probe cheap: a 1.6 GB blob instead of the ~4.8 GB §19c saw at
  `-max`, and an 8× smaller KV pool under the §1 C GTT clause.
* `-cq8`-style tails are **agent names, not ctx suffixes**. The suffixes are
  `min/tiny/small/moderate/large/max` or a bare number
  (`staticmodelconfig/src/model/contextsizeawarealias.rs`) — and a name ending in a number parses as a
  *custom* ctx, so an alias like `…-32768` silently becomes a lookup of a different (missing) agent.

## 29. The stable-diffusion route: it stops the LLM, saves nothing, and cannot restore where the code sits (2026-11-11)

**Method: read from source, not run** (`application/stablediffusionrouter.rs`, 95 lines, and
`domain/service/defaultstablediffusionservice.rs`, 305 lines, end to end). Decided as **D51** with step
**P6**; the plan is `agentic-state/SD_POOL_BORROW_TASK.md`.

**29a. An SD request throws away the chat's KV with nothing written.** `post_stablediffusion_request`
calls `stop_llamacpp_process()` on `Running`, `Starting` *and* `Stopping`, keeps the old config in
`_previously_running_model` — an underscore binding that is then dropped — and there is no `save_kv`, no
manifest, no log of what was lost. The dirty flag for `(p0, key)` stays set, but there is no blob, so the
next chat turn pays the reload **and** has nothing to restore. This is KV-LOSS-FINDINGS **C3** (2026-10-29,
disposition "keep it … KV saving on that stop path is a 3.2ff concern, knowingly deferred") — it was never
picked up, and it appears in none of §16-§28. The embeddings backend is not stopped either, so "SD gets all
resources" is only two thirds true.

**29b. The commented-out restore could not have worked where it sits.** `process_prompt(...)` does not run
the job: it decodes the DTO, calls `stable_diffusion_config_runner.run_job(job)`, gets an **event
receiver**, and returns `Sse::new(stream).into_response()`. The `sd-cli` child is driven by the response
*body*, which axum polls after the handler returned — the events are `GenerationStarted` / `Progress` /
`GenerationFinished` / `Error` / `Killed`. So `ensure_requested_languagemodel_is_served(...)` placed after
the `await` (the block marked "WRONG: STABLE DIFFUSION PROCESSES ASYNC, YOU MAY NO RELEAD OLD MODEL HERE,
YET") would reload the LLM **while the diffusion model is still resident** — the §22 pressure class. The
note is a correct diagnosis of the *placement*; it is not an argument against restoring. Do not delete the
block as dead code — P6 replaces it with the real hook.

**29c. Where a restore hook can and cannot live.** The only place that sees the job end is inside that
stream (its `break` arms) or in the adapter that waits on the child. Consequences: an **eager** restore
would not fire at all if the client drops the SSE connection mid-job (the stream future is dropped; the
child is owned by the runner, not by the stream — so the render continues and nothing restores), and it
would have to wait for the child to *exit*, not for `GenerationFinished` to be emitted, or it reloads into
memory that is not free yet. The **lazy** variant D51 chose has neither failure mode: the state says
"nothing is served", and the next chat request reloads and restores — the shape P5.0 measured (§28).

**29d. The borrow also bypasses the D40 lock**, which is the same objection that withdrew the admin API
(§27f): it stops the process behind the lock's back, so `current_profile` and `last_known_cfg` claim a slot
that no longer exists, and — worse — a chat request that arrives mid-render calls `ensure_*` and starts
loading a 90 GB model **next to** a running `sd-cli`. Measured on this box: `sd-cli` + krea-2 is already
fatal at 17 GiB available (`AGENTS.md` §1) with no LLM resident. Holding the lock for the borrow is what
turns that into "the chat request waits".

**29e. MEASURED 2026-11-18 (§35.1 carries the numbers).** A dropped SSE body does **not** kill the
`sd-cli` child: it kept rendering (185 s observed, flat 7.7 GiB RSS) with `kill_on_drop: false` and a log
full of `error sending StableDiffusionEvent::…: channel closed`. The borrow is therefore released at the
drop, and a chat request arriving then is *served* (`200`, 17.9 s) with the guard reading
`MemAvailable 99.7 GiB - ok` next to the live render — which then **dies ~13 s into the model load and
produces no output** (`amdgpu … VM memory stats for proc sd-cli(…): is non-zero when fini`; no OOM, no
`amdgpu_vm_validate`). Clean control at the same size: 96 s and a complete render. Pool recovery after an
`sd-cli` exit is immediate (0 s). This is B3 trigger 1 and 3 (`SD_POOL_BORROW_TASK.md` §6b). Still open:
a *second* concurrent SD request against the same `sd_config` (the runner keys by it) — untested.

## Deliberately not changed (so nobody "fixes" them by accident)

* The context suffix is the transport for context size; a suffix may ask for **less** than the
  configured maximum, never more.
* Sampling, `chat_template_kwargs` and `reasoning_effort` stay out of the process identity.
* `reasoning` and `reasoning_budget` stay **in** it — llama.cpp only accepts them as process
  flags.
* The frozen chat-UI surface: routes, alias names, `/v1/models` payload. *(Amended by D43: the
  surface is what the operator chose, not what an OpenAI client expects — `/default/…` and
  `/{profile}/chat…` go away and the bare host ignores the payload's `model`. The freeze now means
  "the UI keeps working and alias names keep resolving", not "every route behaves as an OpenAI
  server would" — see `docs/PLAN.md` §3.1 and `docs/kv-cache-slots.md` §21.)*
* `ensure_any` not overriding a starting backend.
* No wall-clock timeout on model loading.

---

## 31. What the 2026-11-14 serving pass did **not** verify (read before trusting a number)

Everything here is a known gap, not a suspicion. The measured side is in `../LLAMA_STRIX_HALO_KB.md`
§12.2 and `docs/PLAN.md` D56–D67.

1. **Only four agents were exercised on ROCm after the backend switch** (27B, swift15, kolibri,
   `cpu-moe-262k`). The other ~85 `mlock` agents use the same code path and the same device-buffer
   mechanism, but they were not loaded. Verify the ones in daily use before assuming.
2. **The catalogue's footprints are *derived*, not measured, for everything except four anchors**
   (104 GiB MoE, 27B, and three gemma models). The derivation is validated to ~6 % against llama.cpp's
   own `KV self size` lines, and D62's floor check catches an *under*-declaration for fully resident
   agents — but an over-declaration only shows up as an unnecessary refusal.
3. **gemma4 footprints come from three loads** (12b 17.0 GiB, 26b-A4B 25.9, 31b 55.7 at ctx 262144/q8_0).
   Its GGUF header is unreadable for some quants (`gguf-py` returns 0 tensors) and its hybrid attention
   makes the shape-based KV over-count ~4×. Other gemma variants are scaled from those anchors, not
   measured individually.
4. **The 104 GiB agent at ctx 262144 has two speed numbers**: 16.06 t/s (one arm) and 18.12 t/s (the
   verified one). Same config; the difference is box state. Treat ±1.5 t/s as the noise floor for
   `cpu-moe`/`mlock` on a live desktop.
5. **`--memfree-reserve-gib 6` was chosen to make one agent fit**; it lowers the guard's desktop headroom
   for *every* agent in that process. Nobody has measured what a 6 GiB reserve does to a heavy desktop
   (browser + IDE + a 116 GiB model) over hours — only that a single request run is stable.
6. **The embeddings eviction (D65) is verified for one warm path** (one embeddings request, then one chat
   request). A RAG loop that interleaves them pays a ~0.5 s reload per turn; that cost is estimated, not
   measured under load.
7. **`mmap+mlock` is not a working middle ground on this build** (`VmLck` 0.6 GiB: the pin never takes),
   and `dio` cannot keep the lazy table lazy (119 GiB). Both are documented as dead ends, not tested
   further.
8. **Nothing here was validated by an external reviewer.** The session's own numbers are the evidence;
   the review protocol the project normally uses (a deep review per phase) did not run for D56–D67.

## 32. The review of the 2026-11-14 serving pass (2026-11-14, second session)

§31 said the pass was unreviewed. This is that review: the §8 recipe was re-run, the guard was read
line by line against §2.1 of the handover, the catalogue was audited file by file, and every
behaviour claim below was reproduced live on the spare ports. Five defects, all fixed; the rest of
D56-D67 held up.

**Verified, not taken on trust** (all on this box, `--no-https --port 18443`, backend ports
11999/11998, nothing bound to 8443/11440/11441): `cargo test --release --workspace --
--test-threads=1` → 141 + 13 + 37 + 22 (+1 ignored) + 13 at the time (the current numbers are in
§40), every line green; `/chat/` **200**; a real
completion through the chat route (`qwen3.8-27b-thinking-ud-q4-k-xl-cq8`, model tracked, 000 device
errors); embeddings **lazy** (port closed at boot → `200` on `/api/v1/embeddings` → `bge-m3` spawned);
the flagship `…-ud-q4-k-xl-cq8` (ctx 65536) loaded and answered — guard `113 + 6 ≤ MemAvailable 121.2 -
ok`, 0 `amdgpu_vm_validate` lines, `--load-mode mlock --ctx-size 65536` in `pgrep -a llama-server`;
and both new refusals fire live (D64 `mmap`+GPU-experts on ROCm, D62 declaration below the weights)
with **zero** `llama-server` processes spawned, each answering `503`.

**F1 (guard, fixed) — the page-cache drop ran before the refusals, and four times per request.**
`run_backend_process` dropped the target model's page cache (D58) *before* the D64/D60/D62 checks, so
every refused start evicted the whole shard set and then refused — measured in the log as
`dropped the page cache of 4 model file(s) … for 'probemmap'` immediately followed by
`refusing to start 'probemmap'`, and repeated on each of the retry loop's 4 attempts. On the box state
D58 exists for (80 GiB of GGUF cache) a typo in an agent name or a reserve that is 1 GiB short costs
the next legitimate start a full 104 GiB re-read from disk. The drop now sits after the D62 check and
immediately before the `MemAvailable` gate, which is the order §2.1 always described.

**F2 (catalogue, fixed) — the flagship's ctx-65536 agent was declared as a footprint, not a
consumption.** `…ud-q4-k-xl-cq8` declared **113** GiB (103 weights + 3.2 KV + 7 compute) although the
start consumes **107.7** (measured `MemAvailable` 121.2 → 13.5 with it serving, 110 GiB held). At 113
it needs 119 GiB with `run_rocm.sh`'s reserve 6 and 121 with the default 8 — i.e. a bare box only,
which is the defect D67 fixed for its sibling. Declared **108**; `docs/PLAN.md` D67 carries the
measurement. Its sibling (`…-cq8-262k`, 111) was not re-measured and is unchanged.

**F3 (tooling, fixed) — a re-run of `apply_agent_configs.py` would have undone D67.** The `MEASURED`
table still had `mem=116` for `…-cq8-262k`, so the documented "re-run it after any model file is
added" would have written 116 back (116 + 8 = 124 GiB: unstartable, refused at 118.6). Corrected to
111; `--dry-run` now reports **0 changes** over 99 configs, so tool and catalogue agree.

**F4 (tooling + catalogue, fixed) — the gemma-12b measured-KV override never matched.** Its keys are
`gemma-4-12B`/`-26B`/`-31B` but the directories are lowercase (`gemma-4-12b-it-GGUF`), and the match
was `k in mp`, so the 12b family fell back to the shape-based KV that D66 documents as ~4× too large
for this hybrid attention: 12 files declared 60/69 GiB for a model measured at 17.0 GiB. Made the
match case-insensitive; those 12 files are now 26 (BF16, 22 GiB of weights) and 16 (q8, 12 GiB). The
`…-26B`/`…-31B` directories already contained the uppercase key, which is why only the 12b was wrong.

**F5 (tooling, fixed) — both scripts pointed at a checkout that no longer exists**
(`/data0/dev/qwen38_flash_next_examination/mai-server-vibe`), and reported `configs 0 changed 0` as
if that were a result. The tree is at `/data0/dev/rust/mai-server-vibe` now; the path is resolved
(`MAI_VIBE_CFG` → the old location → the new one) and an empty catalogue is a hard error.

**A trap the review found the hard way (recorded in the handover §7):** the tree was moved after the
last release build, and `env!("CARGO_MANIFEST_DIR")` is baked into the binary, so the shipped
`target/release/gw-server` panicked at startup with a bare `IoError(NotFound)` (`main.rs:770`, the
agent-catalogue load) instead of finding its configs. A moved checkout must be rebuilt — `cargo build`
alone will *not* notice, because the fingerprints are unchanged (`touch gw-server/src/main.rs` first).

**Not verified, still open:** the D61 number for this agent (21.87 t/s) was measured standalone;
through the gateway on ROCm it now measured **15.5-15.7 t/s** (two runs, 74-73 token samples, prefill
55 on a ~15-token prompt) against 18.12 for the 262144 sibling. Short samples and a different backend
than D61's arm, so this is a flag, not a defect: before trusting 21.8 t/s for the ctx-65536
configuration, measure it the way §12.2 does (a long generation, same box state). The catalogue-wide
declarations are still *derived* (F2/F3 fixed the two agents where it decided whether they start).

## 33. P5.4 — `/model` is a command, not a prompt (landed 2026-11-14)

D50's two halves are live. Verified live on the spare ports with the rebuilt binary:

* **bare `/model`** (the read handle D47 left behind) answers `chat model: <tracked> · serving:
  <loaded alias or "nothing"> · profile: default · kv: <on|off>` **without loading anything** — the
  process count does not move, and the SSE shape (the chat UI always streams) carries the same text.
* **`/model <alias>` as the whole message** switches and then answers with the new state; `usage` is
  all zeros, so no generation was paid for an empty prompt (the defect this step exists for — the
  review session reproduced it live on 2026-11-14: the model received a blank prompt and answered
  "The prompt shows only a blank?").
* `/model <alias> <question>` still forwards `<question>`; `/models are listed where?` is still an
  ordinary prompt (the command is the **first word** only).

Tests: 5 unit (`model_command_tests`) + 3 integration (`chat_ui_integration.rs`) — the workspace
run at the time was 146 lib / 40 integration (current numbers: §40).

**Known limitations, documented rather than fixed.** (a) `/model` inside a **multimodal** content
array is not detected (`process_last_user_prompt_in_chat_completions` reads string content only) —
a multimodal chat that sends `/model X` will forward it as text. (b) The readout's `kv:` field is the
process-wide "persistence is live" flag (D30), not "this conversation's blob exists"; a healthy store
with no blob for the current model still reports `on`. (c) The API-route fallback now warns when the
inherited chat model changes the served backend — that warning is what the log shows *after* the
five-minute load, not a way to avoid it.

## 34. D68 — refusals are reported once, with their reason (landed 2026-11-14)

What changed: `ProcessProtocol::ProcessRefused(String)` (`managed-process`), the state manager's
`on_process_refused`/`on_read_refusal`, `LlamaCppControllerOutPort::read_refusal`, the waiter's
first-refusal exit, and `ActivationError::{Refused,Failed}` through the five `ensure_*` methods to the
router (`503` + `{"error":{"code":"model_refused","message":…}}`).

Verified live on the spare ports with two refusing agents (`/tmp/agents`, operator overlay):

```
refusing to start 'probemlock': it declares 82 GiB but its weights alone are 103 GiB, …
languagemodel backend for 'probemlock' refused to start - not retrying: …
HTTP 503  {"error":{"code":"model_refused","message":"it declares 82 GiB …"}}
```

**one** refusal line per request (2 for 2 requests) instead of 4, **zero** `died, restarting` lines,
**zero** page-cache drops before a refusal, 0 `amdgpu_vm_validate` lines, clean teardown. Tests: 1
service test (`a_refusal_stops_the_wait_after_one_attempt_and_carries_its_reason` — asserts
`starts == 1`) + 1 integration test (the 503 body, and that an unresolvable name still echoes nothing).

**(a) Fixed the same day — a refusal is now *taken* by the reader and split into `retryable` classes.**
The first version refused everything permanently and *remembered* the refusal, and both halves were wrong,
found by running the flagship agent: (i) asking for `…-cq8-262k` while the 27B was being killed gave
`MemAvailable 92.8` 83 ms after the kill — the 27B's ~29 GiB were still being returned to the kernel — so
a perfectly servable request failed; (ii) after the retry had re-issued the start and the load was under
way, the *remembered* refusal was read again and failed the request anyway (the log shows the 262k load
cancelled and the next request falling back to the 27B). Now: structural refusals (port taken, D60, D64,
D62) stop the waiter at once; transient ones (`MemAvailable` short) are retried inside the 4-attempt
budget and reported if they persist; `on_read_refusal` uses `take()`. Three tests pin it (one attempt for
structural, retry-then-serve for transient, 4 attempts + reason for a transient that never resolves), and
the live re-run of `…-cq8-262k` succeeded through a transient refusal.

**Still worth knowing.** (b) The reasons are the guard's
sentences and contain GiB numbers and agent names — no paths, no keys — but they are shown to any client
holding the API key; treat them as operator-facing text, not as a security boundary. (c) Only the
language-model and embeddings `ensure_*` paths were exercised; the SD borrow (P6.1) does not exist yet.

## 35. P6.1/P6.2 — the SD borrow, as measured (2026-11-14)

D51 is code + live-proven (PLAN §2 carries the numbers). Two renders, one conversation, no device
errors. What is still **not** verified, and what a next session should not assume:

1. **A dropped SSE body — MEASURED 2026-11-18, and the answer is the bad one.** The `PoolBorrow` is
   released when the response body ends *or is dropped*, while `sd-cli` keeps running:
   * **The child is not killed by the drop.** After the client socket closed 5 s into a render,
     `sd-cli` kept sampling with a flat 7.7 GiB RSS for as long as it was watched (185 s in one run,
     and in a second run until something else stopped it). The gateway's own `Command` carries
     `kill_on_drop: false`, and its log fills with `error sending StableDiffusionEvent::StdOutLine:
     channel closed` — the receiver is gone, the renderer is not.
   * **So the borrow is released at the drop** and the guard admits a competing load: a chat request
     arriving then was **served** (`200` in 17.9 s, 21.0 s in a second run) *next to* the live render
     — `memory guard: … MemAvailable 99.7 GiB - ok`.
   * **The render is the casualty, silently.** Clean causality at 1024² (zimageturbo): control render
     alone = **96 s, success**; same render with the body dropped at 0 s and one chat at +35 s →
     `sd-cli` gone ~13 s into the model load, **no output produced**. Kernel at that moment:
     `amdgpu 0000:c4:00.0: VM memory stats for proc sd-cli(…): is non-zero when fini` (no
     `amdgpu_vm_validate` error, no OOM kill). The client that dropped its body sees nothing, and the
     gateway cannot report why the render died either — its stderr channel was closed with the body.
   * Pool recovery after the child exits is **immediate** (0 s: 96 → 121 GiB available).
   * This fires **B3 triggers 1 and 3** (`agentic-state/SD_POOL_BORROW_TASK.md` §6b): a dropped body
     leaves an orphan render that a chat load then kills, and §35.1's open question is answered
     "a dropped body does not kill the child". **Fixed the same day: D78 took B3** — the `PoolBorrow`
     now lives in a task that awaits the child (via `await_job_idle`), not in the response body.
     Re-measured: 97 one-second samples, **0** with `sd-cli` and `llama-server` alive together; the chat
     that used to be served in 17.9 s now **waits 87.9 s** (the render's remaining 82.4 s) and then
     answers `200`, and the render **completes**. The hazard is therefore closed, the *silence* is not:
     a client that drops its body still gets no report of a failed render, because its channel is gone.
2. **The `min_tokens` gate is the reason nothing was lost in the test**: the probe needed a ≥2048-token
   context to make the save happen. A short conversation (under the gate) is *not* saved and dies with the
   stop — that is the operator's decision (D51 item 7), not a defect, but it is the first thing an operator
   notices ("my short context vanished").
3. **Only `zimageturbo` was exercised** (12 GiB + 7.5 GiB text encoder + VAE, text encoder on CPU, 512×512,
   8 steps). `krea2turbo` is the one measured fatal at 17 GiB available (AGENTS §1: never probe it on a
   busy box); the other configs were not run after the borrow landed. Measured 2026-11-18 at 1024²: a
   complete render takes **96 s**; at 2048² the same job reached step 8/8 and then failed with
   `stable-diffusion.cpp exited with status -1` — so 1024² is the size to use for render probes, and
   2048² is a *known-failing* arm, not a control.
3b. **The DTO's `steps`, `cfg_scale` and `guidance` are accepted and then ignored.**
   `DefaultStableDiffusionService::process_prompt` applies only `width`, `height`, `prompt`,
   `init_png` and `ref_png_*`; the job keeps its template's `steps: 8`. The fields are public API on
   `StableDiffusionPromptDto`, so a client asking for 40 steps silently gets 8 (found 2026-11-18 while
   trying to lengthen a render — it is why resolution, not `steps`, is the lever in these probes).
4. **Serialization is verified for two concurrent HTTP requests on one gateway**, not for two gateways
   sharing ports (that is the AGENTS §1 rule-A hazard, unchanged) and not for a client that retries while
   its first render is still streaming.
5. **`abort_all()` in `/stop` is ordered but not exercised mid-render** — it is the right order (abort,
   then save, then stop) by construction, and `abort_all` was verified to kill and await a child in U4/§27d,
   but no test drives `/stop` while a render streams.
6. The SD route is mounted in the integration harness now (`chat_ui_integration` merges the real SD router),
   so the *plumbing* is covered by tests; the render itself is a real `sd-cli` and therefore only in these
   probes.

## 36. D69 — the catalogue-wide page-cache sweep (landed 2026-11-16)

D58 dropped only the target's files; the operator's §6.3 asked for the catalogue. Now every cold-box
start drops the target **plus every GGUF the catalogue names** (48 paths → 57 shard files), with one
new guard D58 did not need.

**Verified live** (spare ports 18443/11999/11998, rebuilt binary, ROCm): after a real 27B turn,
`/model gemma-4-31b-it-mtp-non-thinking` logged
`dropped the page cache of 57 model file(s) (0 skipped, 0 kept because a process maps them) …
MemFree 46.0 -> 107.7 GiB`, the agent loaded in **36 s** and answered, 0 `amdgpu_vm_validate` /
`ErrorDeviceLost` lines, clean teardown. The sweep costs ~40 ms of `fadvise` calls.

**Not verified / to keep in mind.**

1. **The `kept` counter has never been non-zero in a live run.** Nothing maps a GGUF while one
   backend is running through the gateway (one slot), so the guard is exercised only by its unit test
   (`mmap`s a temp `.gguf`, asserts `mapped_model_files()` sees it and `drop_page_cache` keeps it).
   The case it protects — a *second* gateway serving a `cpu-moe`/`mmap` model — needs two live
   instances; the one observed while landing this was `bge-m3` under `mlock`.
2. **`mlock` weights are invisible to that check.** They live in a device buffer, not in `/proc/…/maps`,
   so another instance's `mlock` backend loses its file pages: a re-read, not a fault (bge-m3 kept
   serving during the measured sweep). If that ever matters, the check would have to read the
   instance's `--load-mode`, which is not knowable from `/proc`.
3. **`/proc/<pid>/maps` is read per sweep** (~350 processes, a few ms). A process we cannot read
   (another user, or one that exits mid-scan) is skipped, and its mapping would then be dropped — the
   same exposure as item 2.
4. **What the sweep does not do:** it does not drop the *embeddings* model's pages when the LLM start
   is not a cold-box start (the 27B default is 30 GiB < ⅓ of RAM), and it does not touch non-GGUF
   files (the `sd-cli` weights, the KV store's own blobs).
5. **Measured numbers above are from a box with a foreign `run_local_vulkan.sh` instance up** (cwd
   `/data0/dev/rust/mai-server`, `bge-m3` on 11441, ~1.2 GiB). The `MemFree` delta is therefore
   against a slightly occupied box, not an empty one.

**Correction, same session:** earlier notes here (and the commit messages of `5.4`-`5.4c`) quoted
146/147/149 lib and 40/41 integration for the workspace run; those were measured before P6.1's tests
landed in the same checkout (a second session committed `e880706` while this one worked — the two
touched disjoint hunks). The tree's counts, re-measured after `touch` + `--list`, are **152 lib
(gw-server) + 13 bin + 43 integration + 24 lib (inference-backends, 1 ignored) + 13
(staticmodelconfig)**. `AGENTS.md` §4 and the handover's test row carry the corrected numbers.

## 37. Deep review of P3.4 (`--cache-ram`, 2026-11-16) — one defect, in the catalogue

P3.4 was the last step of the KV-cache plan without a deep review (PLAN's OPEN line). This is it: the
findings file (`agentic-state/P3.4-CACHE-RAM-FINDINGS.md`), the code that emits the flags, and the
upstream implementation were re-derived against each other. **The measurements hold; the catalogue
does not.** Verdicts first, then the defect.

**Re-derived and upheld.**

1. **The flag plumbing is right.** `DEFAULT_CACHE_RAM_MIB = 4096` (`llamacppconfig.rs`), `argv_args`
   emits `--cache-ram <n>` always, `cache_ram` enters the group key in canonical form (so `null` and
   `4096` are one process, D56 — `equivalent_spawns_are_one_group` pins it), and `0` disables while
   `-1` means no *byte* limit (verified in the installed tree: `common/arg.cpp` help text, and
   `tools/server/server-context.cpp:1597-1605` where a negative value skips the MiB limit).
2. **"Binary, not graded" is the right reading of the table.** With `--cache-ram 0` the backend
   constructs no `server_prompt_cache` at all (`server-context.cpp:1605-1607`), so the arm's 100 %
   re-prefill follows by construction, not by noise; any positive value keeps states that the next
   prompt restores wholesale.
3. **`--no-cache-idle-slots` is an S>1 lever and the gateway never emits it** (`grep` over the tree:
   no occurrence) — and upstream disables it with a warning when `--cache-ram 0`
   (`server-context.cpp:1666-1668`). With `--parallel 1` there is no idle slot. Confirmed, no action.
4. **`--cache-reuse 256` is emitted and always disabled** — the gateway passes it (P1.5 default) and
   the backend answers `cache_reuse is not supported by …` for both reasons the findings name. It is
   harmless explicitness; the finding's correction (not silent, and not only mmproj) stands.
5. **The prompt cache dies with the process.** It lives inside `llama-server`, so a stop loses it —
   which is exactly why P5's blob persistence exists and why the findings say prefix saving must not
   rely on chunk shifting.

**Defect (catalogue, not code): 24 gemma configs set `cache-ram: -1`, bypassing P3.4's own decision.**
P3.4 decided "keep 4096 as the machine default" and the four largest flash-next configs correctly use
`2048`. But 24 `gemma-4-*` files (ctx 262144, `q8_0` KV, declarations 16-52 GiB) carry `-1`, which
upstream reads as *no byte limit*. The bound that remains is the **token** limit: the cache is
constructed as `server_prompt_cache(limit_size_mib, n_ctx)`, and `update()` evicts while
`n_tokens() > limit_tokens` (summed over all cached states) — with `limit_size = 0` the eviction rule
degenerates to "n_ctx tokens of prompt state in total". So `-1` is not unbounded in bytes, but it does
allow **one full context's worth of KV state in host RAM on top of the resident model**, plus each
prompt's checkpoints, and the memory guard never sees it: `runtime.memory-gib` is the `MemAvailable` a
start *consumes* (D67), while this grows later, during use. A gemma-31b that declares 37 GiB can
therefore hold 37 + (its KV at 262144, the anchor D66 measured at 26.0 GiB) + checkpoints. That is the
same class of defect D67 fixed on the start side, one direction along: the declaration describes the
start, and the prompt cache is a growth the guard cannot promise away.

**Fix applied 2026-11-16 (operator: "yes, continue").** All 24 files are now `cache-ram: 4096` — the
decided machine default, applied literally: these are 12b-31b models at ctx 262144, not the 104 GiB
class that P3.4 keeps at 2048 (the four `qwen3.8-flash-next-*` configs stay there). The byte ceiling is
now 4 GiB instead of "up to one context", and the P3.4 table's binary behaviour above 2048 means a
single conversation loses nothing. Verified: only that one key changed in each of the 24 files
(`git diff` = 24 × `-1` → `4096`), `apply_agent_configs.py --dry-run` still reports **0 changes** over
99 configs (it never writes `cache-ram`), `staticmodelconfig` 13/13 green.

**Not verified here.** (a) No gemma run was made for this review — the byte estimate above is derived
from the D66 KV anchors, and P3.4's own caveat (absolute `MemFree` is meaningless across arms) applies.
(b) The R5 / SWA-checkpoint question (blob growth) is untouched: P3.4's subject has no SWA, so the
recipe in `P3.4-CACHE-RAM-FINDINGS.md` §"Still open" is still the way to answer it. (c) S>1 remains
parked (D71).

## 38. D73 — the alias fold, and what it does not prove (2026-11-16)

99 catalogue files became 51 (48 folded into aliases of 26 agents). The rule and the numbers are in
PLAN D73; this is what a later session should not assume.

1. **Aliases are not files any more.** `git log -- staticmodelconfig/static_config_files/<file>.json`
   only shows the keeper's history now; a variant name lives inside the keeper's `aliases` array. Any
   ownership/notification rule keyed on files points at the keeper, by design (that is why D66 deferred
   the fold to its own pass).
2. **The fold proves equivalence of the *configuration*, not of the *routes*.** The two oracles are
   `name → (process key, effective request-defaults)` (before/after, including an in-memory simulation)
   and the 591-entry `/v1/models` payload (ids, `meta`, capabilities). They do **not** cover two paths:
   * `/{profile}/api/v1/…` and `/slot-n/…` resolve through the same loader, so they are covered by the
     same map — but no request was actually sent for a *folded* name on an API route;
   * anything keyed on the **file name** rather than the agent name (a script that reads
     `static_config_files/<agent>.json` directly) is now wrong for 48 names. `audit_agent_configs.py`
     and `apply_agent_configs.py` read every `*.json` and were re-run after the fold: the applier's
     `--dry-run` reports `configs 51 changed 0`.
3. **`fold_alias_configs.py` refuses what it cannot prove** rather than guessing: a group folds only if
   one of its file agents sets a subset of the keys every other name in the group sets (the merge is
   asymmetric). A future catalogue that adds a `reasoning-effort` to a keeper will simply fold less —
   the script prints the refused groups and leaves them alone. It was written for this pass, not as a
   general normaliser: it does not rename, reorder or de-duplicate anything else.
4. **Re-verified live after the fold** (2026-11-16, spare ports): `gemma-4-12b-it` (the keeper),
   `gemma-4-12b-it-thinking` (folded alias, `reasoning: "on"`) and `gemma-4-12b-it-non-thinking`
   (folded alias, `reasoning: "off"`) each answered (`reasoning_content` present/present/**absent**,
   `content` `Four` vs `4`). **Correction, same day:** that difference is not the *payload* default —
   `reasoning` is one of the two fields llama.cpp only accepts as a **process flag** (`--reasoning on`
   appears in the spawn line and in `group_key`), so those two names are two processes *by design*, and
   the reload between them is correct. The payload-defaults path is covered by the per-request injection
   tests and by the D75 probe below (`reasoning-effort`, which never reaches the argv).
5. **Found by that run and fixed the same day (D75): an alias switch reloaded the model.** Three names
   produced three `spawning llama-server` + two kills, because `wait_until_served` and the §9 case table
   compared the **whole** run config (which contains `--alias`) although `group_key()` excludes it (D56).
   Now they compare group keys: `qwen3.8-27b-thinking-ud-q4-k-xl` and its `-low-thinking` alias (differing
   only in `reasoning-effort`, payload-only) answer from **one spawn, zero kills**, and each answer names
   the model that was asked for. The gemma `-thinking`/`-non-thinking` pair still reloads, correctly:
   `reasoning` is a process flag and therefore in both argv and group key.
6. **Also found: 12 gemma agents could not start at all** — `model-draft` (an MTP draft GGUF) makes
   llama.cpp b12315 abort at the first decode with
   `GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding")`
   (`src/llama-graph.cpp:232`, reached through `llama_batch_ext_select_n_embd_state` returning
   `n_embd_out()` for a `LLAMA_CONTEXT_TYPE_MTP` context). Verified by measurement, not by reading: the
   same agent **without** `model-draft` loads and decodes at 7.37 t/s, 0 asserts. Fixed in the
   catalogue by removing the field from those 12 files (D74), which re-enables them without MTP
   speculation — re-add it when the backend supports MTP drafts again.
5. **The `created` field of `/v1/models` differs between dumps** (a timestamp). Any future comparison
   must exclude it, which is why it is named here.

## 39. D75 — what the alias-share-a-process change does **not** cover (2026-11-16)

1. **Streamed answers still carry the process's own alias.** llama.cpp sets the chat response's `model`
   from `meta->model_name` (the `--alias` it was started with), and the gateway rewrites that field only
   for **non-streaming** bodies. An SSE body is proxied byte for byte on purpose (resumable streams,
   D42/P4, pinned by `resumable_streams_are_not_byte_perturbed`), so a streamed answer to
   `/model <alias B>` still says `model: <alias A>` in its chunks. Cosmetic, but do not "fix" it without
   deciding what happens to that invariant.
2. **Process-level differences still reload, and must.** `reasoning`, `reasoning_budget`, ctx size, KV
   types, load mode, `cpu-moe`, tensor overrides, draft/mmproj, `cache-ram`, spec flags — all in
   `group_key()`, all in the argv. Two names that differ in any of them are two processes (measured:
   `--reasoning on` in the spawn line of the `-thinking` name).
3. **The KV identity is unchanged** and deliberately alias-free (`config_key_of` = model path + ctx +
   cache types + flash-attn), so an alias switch touches neither the blob nor the dirty flag. Verified
   by `an_alias_only_switch_restarts_nothing_and_tracks_the_new_name` (asserts `starts == 0` and that
   nothing was remembered as a switch-away).
4. **The rewrite never alters an answer, only its name**: a body without a `model` field, a non-JSON
   body or an error response is returned byte-identical (unit test), and the rewritten case drops
   `content-length` so axum reframes it.
5. **Not measured:** a *streamed* request for the second name of a group (the probe used
   `stream: false`); the process is shared, so the only untested part is the chunk's `model` string,
   which item 1 already states.

## 40. Current gate numbers (as of 2026-11-20, after B1c)

`cargo test --release --workspace -- --test-threads=1` →

| suite | count |
| --- | --- |
| `gw-server` lib | **89** |
| `gw-server` bin (`main.rs`) | **16** |
| `chat_ui_integration` | **43** |
| `inference-backends` lib | **83** (+1 ignored) |
| `managed-process` lib | 0 |
| `staticmodelconfig` lib | **13** |

**Where the numbers went**: A3 added three `main.rs` tests (13 → 16). B1a moved the KV-cache store,
the header and the `/slots` client out of `gw-server` into `inference-backends::llamacpp::slotcache`
and **49** tests with them (lib 163 → 114, engine 26 → 75); B1b added 8 for the engine's own
save/restore protocol (→ 83). B1c then deleted the **25** service-level tests of a protocol the
gateway no longer implements (they tested blob names, headers, planted manifests, budget files — all
of it the engine's now, and covered there) and added **16** tests of the service's actual
responsibility, driven by a fake engine: `gw-server` lib 114 → 89.

**Therefore**: total 269 → 244, and that is a *deliberate* coverage move, not a loss — the same
mechanisms are asserted one layer down, where the code now is. The one behaviour that left with no
direct replacement is the exact **ordering of manifest-removal before the save POST**; it is
implemented in `LlamaCppSlotCache::save` and asserted indirectly (a save whose blob length disagrees
with the backend leaves no header, and a rejected header is deleted before the restore).

All green; `cargo test -q -p gw-server --lib` is green in parallel too. `cargo fmt --all --check`
is **empty** with the pinned toolchain (`rust-toolchain.toml`: `1.98.0`, `rustfmt 1.9.0-stable`).

Every earlier count in this file is a *historical* observation and says so at the point of use; this
table is the one to compare against. `AGENTS.md` §4 carries the same numbers.

## 41. Profiles on the wire (2026-11-16, after the operator's pi agent hit a 404)

`/slot-3/api/v1/…` answered `404` with `profile segment 'slot-3' does not route`. Not a regression: the
gate is `44f265d` (P2 step 2.1) and the arithmetic is D43's — `--kv-cache-profiles N` counts **table
entries**, entry 0 is the chat profile and has no URL, so the default `3` enables
`default`/`slot-1`/`slot-2` and routes two. `slot-3` needs 4. Everything in the tree already said so
(`profile.rs`'s own comment on the entry, the module doc's D43 paragraph, the test
`routing_only_accepts_the_enabled_subset`, the design doc §5); what misled was the **method name**
`is_routable`, which returns `index > 0` and therefore `true` for `slot-3` at any count. Renamed to
`has_url_segment` with a doc comment that says what it is not, and the test now pins both halves.

**Changed:** the five `gw-server` launchers pass `--kv-cache-profiles 4`; `run_sd_examples.sh` and
`run_kolibri.sh` do not start a gateway and are untouched.

**Verified:** mirroring `run_local_rocm.sh`'s exact flag set on the spare ports gave
`profiles=4 table entries, routed: slot-1, slot-2, slot-3` and `200` for `/slot-1|2|3/api/v1/models`;
the flag's absence gives `404` for `slot-3` and `routed: slot-1, slot-2`.

**Not verified:** a *restarted* pi agent end-to-end on `slot-3` — the route answers, but no completion
was driven through `/slot-3/api/v1/chat/completions` on this box today (the harness itself was not
available). Two things to keep in mind when it is: an API-route request must **name a model** (D45) or
it inherits the tracked chat model, and `slot-3` is a KV *identity* on the single slot (S=1, D71), so
three profiles mean three saved contexts and serialized switches, not three live contexts.

**A trap worth keeping:** a `#` comment placed inside a `\`-continued command line ends the command —
the first version of the launcher patch would have started the gateway *without* `--rocm`,
`--memfree-reserve-gib 6` and the profile flag, with the remaining words run as a second command
(reproduced with a three-line bash script before fixing). `bash -n` does **not** catch it; looking at the
spawned argv or the `profiles=N … routed:` log line does.

## 42. Inkling 2 Mini on build 12679 (2026-11-24, D81)

`staticmodelconfig/static_config_files/inkling-2-mini-ud-q8-k-xl-cq8.json` is the first profile whose
binary is not `b94959a64`: it pins `/data0/inference/llama.cpp/build-vulkan-af5c58347f/bin/llama-server`
(build 12679), because the `inkling2_loop` layout needs upstream #32694 + #32704.

**Verified** (bounded jobs on the spare ports `--port 18443 --llamacpp-llm-port 11999
--llamacpp-embeddings-port 11988`, each with a group-kill trap and a 5-minute `timeout`, each printing
`CLEAN`; no production backend was live):

* the file is the mainline layout: GGUF v3, 744 tensors, `general.architecture inkling2_loop`,
  `inkling2_loop.block_count 24` with `loop.start 6 / end 18 / count 3 / gate_rank 64 / varying 0`, and
  every `blk.6..17.loop_msg_query|loop_{q,k,v}_ctrl_{down,gain,forget}|loop_ffn_ctrl_*` present at the
  shape mainline asks for (checked against `src/models/inkling2-loop.cpp`'s `create_tensor` calls);
* it loads fully offloaded: `offloaded 49/49 layers to GPU`, `type nvfp4: 40 tensors`,
  `Vulkan0 model buffer size = 20913.27 MiB` under `--load-mode mlock`, device
  `Vulkan0 : AMD Radeon 8060S Graphics (RADV STRIX_HALO)`;
* through the gateway: `/model inkling-2-mini-ud-q8-k-xl-cq8-large` → served in 4 s, `MemAvailable`
  116.42 → 87.88 (**28.54 GiB consumed**, hence `memory-gib: 29`), a text completion 200 with pp 52.7 /
  tg 17.03 t/s, and a 640×640 PNG described correctly (pp 208.1 t/s on 281 prompt tokens) — vision works
  with the root `mmproj-F16.gguf` (`projector_type inkling2v`);
* KV geometry as predicted by `llama_kv_cache_iswa`: `non-SWA 262144 cells = 4352.00 MiB` and
  `SWA 1536 cells = 127.50 MiB`, the SWA cache identical at 131072 and 262144;
* pp/tg at equal prompt length are the same on both windows (§D81), and `/v1/models` lists 613 ids
  (24 of them inkling) with `n_vocab 200058, n_ctx_train 1048576, n_embd 2304`.

**Not verified:**

* **which NVFP4 kernel runs.** `ggml-vulkan.cpp` uses the OCP microscaling path only when
  `device->ocp_fp4` (extension + `shaderFloat4`) holds, else it dequantizes through a
  `ue4m3_fp32_lut[256]` in push constants — RDNA 3.5 almost certainly takes the LUT path, and whether a
  `Q4_K_XL` file would decode faster was never measured. The 15 t/s observed sits in the KB's
  6.3 GiB/token band, which says the traffic is being read at a sane rate, not which kernel did it.
* **two `W ggml_vulkan: Failed to allocate pinned memory` lines on every load** — in both load modes, at
  both contexts, gateway-spawned and hand-spawned. The load succeeds and the weights still land in
  `Vulkan0`; the cause and the consequence are unidentified, and it is the first thing to look at if
  this profile ever behaves oddly under memory pressure.
* **save/restore of an `inkling2_loop` context.** No blob was ever written: the policy's
  `min-tokens=2048` was never reached (the probe sessions ended at 376 tokens). Upstream does not save
  the loop control tensors ("the loop tensors are not saved and the cache slots are expanded at load"),
  so a restore rebuilds them from the file — plausible, unproven. Also unproven is a blob written by
  12679 and read by 12557, or the reverse.
* **the `reasoning-effort` aliases as behaviour.** Only their values are checked (the template's
  `effort_map` accepts none/minimal/low/medium/high/xhigh/max). With `max_tokens 64` the whole answer
  arrived in `reasoning_content` and `content` was empty — a client that reads only `content` sees
  nothing at the default effort, which is a caller-side trap, not a gateway bug.
* **dspark drafting.** `--spec-type draft-dspark` exists in build 12679 and unsloth ships
  `dspark-Inkling-2-Mini-Q8_0.gguf`, but nothing in this catalogue wires it for this model and no draft
  for inkling has been merged upstream (`origin/pwilkin/inkling2-dspark` is an open branch).
* **`memory-gib: 29` under a heavier desktop.** The quiet-box number is now backed by live-desktop
  measurements (42.1 below: 26.70 and 30.10 GiB with gnome-shell, a compositor and firefox holding the
  GPU), but nothing heavier was run while loading, and the `mmap` arm (27.56 GiB, with 883.41 MiB in
  `CPU_Mapped`) stays unshipped under D60's 60 GiB line anyway.

### 42.1 Measured after D81 shipped (2026-11-24, D82)

The model file was renamed `Inkling-2-Mini-UD-Q8_K_XL.gguf_file` → `.gguf` (operator's call: consistency
with every other file in the catalogue), the profile path follows it, and the load was re-verified
through the gateway: 613 ids / 24 inkling ids, `n_ctx_slot = 65536` for the `-moderate` alias, request
200, teardown `CLEAN`.

Measured **with the desktop live** — 31 processes holding `/dev/dri/renderD128` (gnome-shell,
mutter-x11-frames, Xwayland, firefox, nautilus, code), which is the condition §4 demands:

| what | number |
| --- | --- |
| `MemAvailable` consumed, `-large` (ctx 131072) | **26.70 GiB** (116.09 → 89.39) |
| `MemAvailable` consumed, `-moderate` (ctx 65536) | **30.10 GiB** (116.01 → 85.91) — repeat run 30.07 |
| gateway pp / tg, 11 573-token prompt | 257.68 / 14.11 t/s (first request 48.97 s wall) |
| gateway tg with 11 057 tokens cached | 14.81 t/s, pp 204.43 on the 525 new tokens |
| gateway pp / tg, 2 022-token prompt at ctx 65536 | 287.38 / 14.89 t/s |

The spread (26.7–30.1 GiB) is why the declaration is 29 and not 28: the guard is a refusal threshold, and
the higher reading is the honest one.

**The backend question is now measured, not inherited.** Same model (21.29 GiB, 26.07 B), same build
(12679 — `build-rocm-af5c58347f` built for the comparison), same flags (`-ngl 99 -fa on -b 2048 -ub 512
-ctk q8_0 -ctv q8_0 -t 16 -r 1 --no-warmup -p 512,2048,8192 -n 128 -d 24576`), serial runs, live desktop:

| backend | load mode | pp512 | pp2048 | pp8192 | tg128 |
| --- | --- | --- | --- | --- | --- |
| Vulkan | `mlock` | 199.96 | 200.26 | 191.12 | **15.38** |
| ROCm | `mlock` | 133.12 | 130.16 | 122.19 | 12.16 |
| ROCm | `none` (pinned) | 133.84 | 129.93 | 121.76 | 11.69 |

Vulkan wins 1.55× prefill and 1.27× decode, so **D52 holds for this model** and the profile stays
Vulkan. Two things this disproves about the inherited policy: ROCm's historical fast path (`-lm none`,
which beat Vulkan on the 104 GiB MoE) is not faster here, and ROCm did **not** hang at context init for a
21 GiB model — the D64 hang belonged to `mmap` + GPU experts at 104 GiB, not to the backend.

Capability lines worth keeping (they bound what the quants can do): Vulkan
`fp16: dot2 | bf16: 0 | fp4: 0 | warp size: 64 | matrix cores: KHR_coopmat`, ROCm
`gfx1151 (0x1151), VMM: no, Wave Size: 32`. With `fp4: 0` the 40 NVFP4 tensors cannot be MMA'd on either
backend — which sharpens the open "which kernel runs" question above and makes the
`Q4_K_XL`-vs-`Q8_K_XL` comparison the next measurement worth doing.

Depth is part of every number here: Vulkan pp512 at `-d 8192` is 257.57 and tg32 is 16.21, against
199.96 / 15.38 at `-d 24576`. The harnesses are now tracked — `tools/probes/gateway-load-probe.sh`,
`tools/probes/bench-build.sh`, `tools/probes/mkpayload.py` — and the procedure is
[`docs/model-onboarding.md`](model-onboarding.md).

**Still open, and queued by the operator (2026-11-24):** the catalogue-wide build-adoption pass —
bench each of the other 49 profiles' captured argv on `b94959a64d` (12557) versus `af5c58347f` (12679),
pp/tg at a realistic depth plus the `MemAvailable` delta, and only then repoint
`backend.config.executable`. Until that runs, 45 profiles stay on the Vulkan 12557 tree and 4 on the
ROCm 12557 tree. The NVFP4 kernel question, the pinned-memory warning, KV save/restore of an
`inkling2_loop` context, the effort aliases as behaviour and dspark drafting stay open as above.

**Trap:** the root `Inkling-2-Mini-UD-Q8_K_XL.gguf` is *not* a mainline file. Pointing a profile at it
fails on missing `blk.N.loop_msg_query` tensors — it is not a silent-garbage case, but it is also not
fixable by renaming anything: the layout differs.

## 43. Ternary Bonsai 2.5 27B on build 12855 (2026-11-30, D83) — what was NOT verified

`staticmodelconfig/static_config_files/ternary-bonsai-2.5-27b-q2-0-mtp.json` ships on
`build-vulkan-9a278b02b8` (build 12855). Verified on a quiet box, spare ports, bounded jobs:

* **Multimodal load works** — `loaded multimodal model` (mmproj-BF16.gguf), one 128-token
  multimodal-capable request at ctx 262144, decode 33.08 t/s first / 28.57 t/s with a warm prefix,
  `draft_n` 110–113, `draft_n_accepted` 89. **Not** verified: an actual image-carrying request
  (the probe sends text; `image=no`), so the vision tower is loaded but not proven to answer.
* **Memory** — 27.75→28.10 GiB measured on the quiet box at depth 0; `memory-gib 28` is a
  quiet-box number, not a live-desktop one; a `-d 24576`+desktop number is what the declaration
  ideally reads.
* **Qwen-named profiles**: flash-next moved to the new Vulkan build and re-verified live
  (decode 23.14 t/s first / 22.13 t/s warm, `memory-gib 111` unchanged — measured 111.89 GiB).
  The **swift15** profile stays on 12557: the new build is not faster (within noise), so nothing
  changed there. **Not** verified: both profiles on a live desktop (the probes ran on the quiet
  box); swift15's MTP drafting specifically is server-side and not benched here (llama-bench does
  not exercise it).
* **Kolibri 1.1 remains unsupported by 12855** — the merged `kolibri1.cpp` cannot load the published
  Q8_0 (`blk.0.ffn_gate_inp.weight` not found; the dense prefix `blk.0/1.ffn_gate/ffn_up/ffn_down`
  has no handler). It ships instead on a build of PR #32891; see §45 (D85).
* **Qwen3.8-Flash-Next at 262144 ctx uses the whole pool on a quiet box** (~10 GiB free after load);
  on a live desktop this is the cold-box envelope — do not declare it the default chat model.

## 44. The chat UI "loading model" loop of 2026-11-30 — stale service worker, fix half-verified

`./run.sh`, browser on `/chat`: the UI looped on "loading model" forever and the log filled with
`llama-server GET /props?autoload=false failed: client error (Connect)` + `503` every second.
Diagnosed from `logs/gateway-20261130T061112Z.log`: **no `GET /chat/` document request reached the
gateway at all** — the browser's *previous* visit (log `20261126T055647Z`, backend up) had fetched
the real workbox worker from `/chat/service-worker.js` (18×200 that day) and precached the document.
This run served the page from that cache, so the chat-model ensure on the document route
(`chat_ui_document_for`) never ran, no backend was ever started, and every proxied `/props` answered
`503`. The kill-switch worker existed only at `/chat/sw.js` — the upstream bundle renamed the
registration to `service-worker.js`, and the current bundle never re-registers, it only polls
`getRegistration(...).update()`, which re-fetches the *existing* registration's script url. Verified
in the installed UI: `tools/server/public/bundle.js` contains `getRegistration(Ri||"/") ... t.update()`
and no `register()`.

Fix (shipped same day): `/chat/service-worker.js` is answered by the same inert kill-switch worker
(`chat_router.rs`, test extended to the new uri). Verified on a spare-port gateway
(18443/11999/11988, bounded job, CLEAN): the url answers 200 kill-switch JS with **no backend
running**; `GET /chat/ --compressed` then triggers ensure → inkling-2-mini loads ("model loaded",
~4 s) → document 200 (13556 B); `/chat/props` with the bearer answers 200
(`model_alias: inkling-2-mini-ud-q8-k-xl-cq8-131072`, `total_slots: 1`).

**What was NOT verified:**

* **the browser side of the recovery.** The self-heal chain — `update()` fetches the kill switch →
  worker replaced → `caches.delete` → `client.navigate` → document reaches the gateway — is the
  existing design, exercised here only server-side. The operator's tab should recover on the next
  load with the new binary; a hard reload (or DevTools → unregister) is the manual equivalent.
* **`/chat/props` key shape on b12679**: it answers `model_alias`, not `model`/`model_loaded`
  (b12855's props keys differ again). Unauthenticated reads answer `401 Invalid API Key` from the
  *backend* — the gateway's "reads stay public" only covers its own bearer, so a UI without the
  key sees 401/JSON errors, not 200s; not part of this failure but worth knowing when debugging.
* **the root `/service-worker.js` url is unrouted** (deliberately): this box's browser has no
  root-scoped registration (zero root fetches in every log), so serving the kill switch there
  would only hide a future 404. Profile-prefixed chats still forward the real worker — §16a.

## 45. kolibri 1.1 on a build of PR #32891 (2026-11-30, D85) — what was NOT verified

`staticmodelconfig/static_config_files/kolibri-1.1-q8.json` ships on `build-vulkan-5f4d222898`
(`b12572-5f4d22289`), built from `refs/forks/hirschsn/kolibri-1.1` = `5f4d222898`, the head of an
**open, `mergeable_state: dirty`** PR. Verified on a quiet box, spare ports, bounded jobs:

* **Load and answer** — `Vulkan0 75911.77 MiB + Vulkan_Host 332.03 MiB`, 51/51 layers, 0 errors,
  `MemAvailable 116.05 → 36.79` (≈79.3 GiB) at ctx 262144; one 64-token request through the gateway
  (`http 200`, 9949 prompt tokens) and a coherent direct `/completion`. **Not** verified: a long
  generation, a 262144-wide real prompt (the probe used ~10 k tokens), or the four-caller concurrency
  the catalogue otherwise assumes.
* **`memory-gib 80` is a quiet-box number** measured at ctx 262144 from a warm page cache; on a live
  desktop with a 79 GiB resident set and only ~36 GiB left, the mlock pinning is the whole pool — this
  is a cold-box-style profile, not a default chat model.
* **Vulkan `llama-bench` instability on this shape** — 2 of 4 invocations that ran
  `PP=512,2048,8192` **in one process** aborted with `vk::DeviceLostError` /
  `vk::Queue::submit: ErrorDeviceLost`; every single-test run and the serving `llama-server` were
  clean. Not explained; until it is, bench one PP per invocation and treat a lost device in a
  multi-test run as a harness artefact, not a model defect. Prefill on this shape is also noisy
  (984.15 vs 657.82 for the same command at depth 0) — repeat before believing a prefill delta.
* **The ROCm fork tree is built but unused** (`build-rocm-5f4d222898`): measured 20 % slower decode
  than Vulkan and no ROCm-specific advantage. It exists only so the comparison is reproducible.
* **The PR can change.** `mergeable_state: dirty` means upstream has moved since the PR branched; if
  the author force-pushes, `build-*-5f4d222898` keeps working but the migration marker in
  `data/forks.tsv` must be updated by hand (`fork-check.sh` says so when the ref no longer matches).
* **Builds archived so far** (moved, not deleted): `build-vulkan-dd6b945be2`, `build-rocm-dd6b945be2`,
  `build-rocm-af5c58347f` → `/data0/inference/llama.cpp-archive/`. Not verified by a load: that no
  *unwritten* consumer (a shell alias, a script outside this tree) names an archived path — the check
  was `grep` over the catalogue only.
* **The six remaining named targets have no row on build 12863** (`flint-q8-cq8`,
  `inkling-2-mini-ud-q8-k-xl-cq8`, both 27B mtp shapes, `qwen3.8-27b-byteshaped-cq8`,
  `qwen3.8-flash-next-ud-q4-k-xl-262k-cq8`): the skill reports them as missing baselines
  (`self-check.sh`, 5 WARN); they stay on their pinned builds until measured.

## 46. Inkling-2-Mini onboarding (2026-12-04, D89) — what was NOT verified

Both profiles ship on `build-vulkan-ee4671584c`. `build-rocm-ee4671584c` was built for the apples-to-apples
comparison (and kept), but the Vulkan numbers above are the adopted ones; ROCm was not loaded through the
gateway at all.

* **Load and answer** — both profiles serve through the gateway on spare ports (http 200, non-zero completion;
  `inkling-2-mini-gsq-rco-iq3-cq8` shows `draft_n 81 / accepted 49` and 33–39 t/s with the DSpark draft).
  **Not** verified: a long generation, a real 262144-wide prompt, or the multi-caller concurrency the
  catalogue otherwise assumes.
* **The DSpark draft is used as-is** (`spec-draft-n-max: 7`, `has_confidence_head: false`, `sample_from_anchor: false`).
  It was not tuned from a fixed-`n-max` baseline; `7` is the maximum the block layout allows (block_size 8 minus the
  anchor), not a measured-best `n-max`. A 0-token baseline was not benched with the draft enabled — the gateway
  measurement (33–39 t/s) is the closest thing to an acceptance-rate measure.
* **`memory-gib` is a quiet-box number** (22 and 24 GiB), measured as the `MemAvailable` delta at ctx 262144 on a
  free box. On a live desktop with a 22 GiB resident set the pinning is the whole pool.
* **The ROCm benchmarks are from `llama-bench` at depth 24576 only** — one run each, `-r 1`; prefill on this shape is
  noisy (see §45) and was not repeated.
* **The Q4_K uncensored profile has no speculative draft** — its 27.32 t/s (Vulkan) is a base number, not a
  spec-enabled one. If a matching draft appears later, it should reuse the same shape as the sq-rco profile.

## 47. Qwen4-35B-A3B-Uncensored onboarding (2026-12-07, D90) — what was NOT verified

The profile `qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8` ships on `build-vulkan-59b716523f` (b12973).

* **`memory-gib: 52` is an estimate, not a measurement.** It was never measured as the `MemAvailable`
  delta of a gateway load at ctx 262144 on this box. The real number needs a bounded probe job (§1 D):
  start the gateway on spare ports with this profile, read `MemAvailable` before and after the load,
  and restate the declaration. Until then the guard's reserve is the only thing keeping a too-small
  declaration from OOMing the box — and 52 is *above* the 38.58 GB weights + projector, so it is
  conservative, but the KV/compute share is unmeasured on this `qwen4exp` hybrid.
* **No gateway-through verification.** The model was loaded directly with `llama-server` on the spare
  port 11997 (multimodal load confirmed, 1-token generation at 42.4 t/s), but the profile was **not**
  served through the gateway (`/{slot}/api/v1/chat/completions`), so the `ensure_requested…` path,
  the KV save/restore protocol, the §9 case table and the chat-UI ensure are all untested for this
  profile. A `gateway-check.sh` run is the next step.
* **The 262144 ctx was never loaded.** The probe ran at `--ctx-size 4096`. `qwen4exp` is a hybrid
  (DSA indexer + SSM layers); the KV footprint at full ctx is unmeasured, and the `memory-gib` estimate
  assumes q8_0 KV does not blow past the estimate at 262144. A real 262144-wide prompt was not sent.
* **No long generation, no concurrency.** One 1-token completion was verified; multi-caller behaviour
  (the catalogue's `--parallel 1` invariant) and a sustained decode were not exercised.
* **The MTP/engram drafts are not wired.** The repo ships `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` and
  `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, and the model bundles `blk.40.nextn.*` tensors (logged
  as *unused* by the loader because no draft is loaded). Whether `spec-type: draft-mtp` with the MTP
  file (or the in-model nextn path) actually accelerates this build is unmeasured; the profile ships
  without speculation, matching the `inkling-2-mini-uncensored-ad-q4-k-cq8` shape.
* **`vocab-type: 2` (BPE) is asserted, not derived.** The GGUF carries `tokenizer.ggml.model` but the
  gateway's `vocab_type` is an opaque override carried through to `/v1/models`; it was set to `2` to
  match the catalogue's BPE models. Whether llama.cpp's `llama_vocab_type()` actually returns BPE for
  this tokenizer was not cross-checked against a `/props` field (the probe's `/props` does not expose
  `model_vocab_type` in the fields inspected).
* **The 30 `unused tensor` warnings (`blk.40.*`) are assumed inert.** They are the `nextn`/`hc_`/
  `indexer` tensors of the final block that the `qwen4exp` path does not consume without a draft. No
  accuracy regression was measured with and without them; the assumption is that they are simply not
  loaded, not that loading them would change behaviour.
* **Backend choice is inherited, not measured.** Vulkan is pinned because `59b716523f` is the tree the
  catalogue already uses and it carries the `qwen4` arch; a ROCm-vs-Vulkan decode comparison for this
  specific model (the D89-style `ab.sh` run) was not performed. Per D52 Vulkan is the serving backend
  on this box, so this is consistent, but it is not a measurement for *this* model.

## 48. Muse Glimmer 1.5 30B + LoRA onboarding (2026-12-23, D102) — what was NOT verified

* **No 1M-token prompt was sent.** The 1M-context profiles loaded with `n_ctx_slot = 1048576` and
  answered 8-16 tokens; a real prompt near 1M tokens (prefill time, KV growth, the dflash draft at
  depth) was not exercised.
* **The uncensored LoRA effect was not evaluated for output quality.** `--lora <adapter>` was confirmed
  in the spawned argv (`log-request-info`), the load+completion succeeded and its memory matched the
  base profile (23.62 vs 23.67 GiB), but no comparison of base vs LoRA generations was performed.
* **`spec-type: draft-dflash2` acceptance/speed was not benchmarked against no draft.** The probes log
  `draft_n`/`draft_n_accepted` (e.g. 34/11 at 198 tokens) but no `ab.sh` depth run or llama-bench row
  exists yet for these profiles; `bench.sh` cannot carry `--lora`/`--mmproj`/draft so run
  `ab.sh --capture` or `probe-load.sh` before adopting a new build for them.
* **`request-defaults` sampling (temp 1.0/top-k 64/top-p 0.95) and the `low`/`xhigh` alias mapping are
  taken from the model card/template, not tuned or verified against a client.** Template effort map
  accepts low/medium/high/xhigh only; max is intentionally not exposed.
* **KV cache isolation between base and uncensored LoRA variants** is implemented by hashing
  `lora_path` into the key and manifest, covered by unit tests, but was not observed live with a real
  save/restore across the two profiles.
* **Q8_0 1M has no draft and no alias** (matching the NemoChonk Q8 shape); its decode speed at depth
  is unmeasured.
