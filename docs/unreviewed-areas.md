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

Not solved: a graceful shutdown path. `PR_SET_PDEATHSIG` would be the clean fix but is a footgun
under tokio (the signal is tied to the *thread* that forked, and blocking-pool threads are
reaped). If a shutdown hook is added later, that is the place.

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
| `runtime.tensor-overrides` | parsed; the loader logs a warning and does **not** emit `--override-tensor` |
| `runtime.prio` | wired |
| `aliases` | unused (see above) |

`tensor-overrides` is the interesting one: on Vulkan the `qwen4exp` per-layer embedding table
(`ple.*`) stays host-side, and `-ot 'ple.*=CPU'` would make that placement explicit instead of
implicit (P3.1). Ten lines in `LlamaCppConfigArgs::apply`.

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
rebuilt llama.cpp UI cannot keep running a precached bundle. Under a profile prefix the request
lands in the transparent forward of `/{profile}/chat/{*path}` and reaches the *real* upstream
worker, which precaches the document at `/{profile}/chat/`. Risk: stale UI after a backend rebuild
on the profile surface only. Fix (one route + one call, when it is wanted):
`.route("/{profile}/chat/sw.js", get(profile_chat_service_worker))`.

**b. Resumable streams are keyed by conversation id only — and there is no gateway-side
registry.** The design (`docs/kv-cache-profiles.md` §4) assumed a gateway stream registry whose key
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

Verdict: **not implemented, deliberately** (it was deferred in `agentic-state/PROGRESS.md`). A clean
fix needs a per-profile storage key in the ui *and* gateway-side namespacing of all three shapes;
neither is phase-1 work, and neither is possible without a ui change — which the profile design
explicitly avoided. Revisit in phase 4 together with the shutdown-save hook.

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
is covered by unit tests plus the parse order in `main.rs`, not by starting a second gateway (which
needs spare ports and `--no-default-embedding-startup`; see `AGENTS.md` §4). Until that is done those
three claims are reasoned, not measured.

**d. Only `chat/completions` carries the profile into the pipeline.** `/api/v1/models`,
`embeddings` and the `{*path}` fallback are profile-agnostic by design (stateless endpoints,
separate process). Not verified: whether any of them should ever record a `last_used_at` for the
profile.

---

## Deliberately not changed (so nobody "fixes" them by accident)

* The context suffix is the transport for context size; a suffix may ask for **less** than the
  configured maximum, never more.
* Sampling, `chat_template_kwargs` and `reasoning_effort` stay out of the process identity.
* `reasoning` and `reasoning_budget` stay **in** it — llama.cpp only accepts them as process
  flags.
* The frozen chat-UI surface: routes, alias names, `/v1/models` payload.
* `ensure_any` not overriding a starting backend.
* No wall-clock timeout on model loading.