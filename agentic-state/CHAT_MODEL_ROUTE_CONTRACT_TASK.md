# CHAT_MODEL_ROUTE_CONTRACT_TASK — the chat route, the tracked chat model, and the route contract

Status: **decided 2026-11-09; P5.1a (the 307) landed 2026-11-09; P5.0 ran and PASSED 2026-11-11 (§28);
P5.1b (the route contract) landed 2026-11-12; P5.2a (state + ports + service) and P5.2b (the router
half, six integration tests) landed 2026-11-13 — **P5.2 is complete.** Next is **P5.3 (aliases)**, then
P5.4+; the only other open path is **P6.1**, independent and waiting on one operator decision about the
D40 guard and an SD render. See `AGENTS.md` §5 for the landing note. Decisions **D43-D50** in
`docs/PLAN.md` §2; the design amendment is `docs/kv-cache-profiles.md` §21; this file is the
implementation plan and the only live handoff for this phase.

Phase-4 of the KV-cache-profiles plan is complete (4.1 + 4.2, 2026-11-05). This is a **new phase
(P5)** on the same machine, the same invariants, and the same gates (AGENTS.md §4).

---

## 1. The problem, with the evidence

### 1a. Model selection reads the process, not the conversation

`gw-server/src/application/openairouter.rs::post_chat_completions_impl` — the single completion
path for **every** route (bare and `/{profile}/…` alike):

```rust
let default_model_alias = application_config.models_service()
    .get_running_languagemodel_alias().await          // <- the PROCESS, not the conversation
    .unwrap_or_else(|| application_config.models_service().get_default_languagemodel_alias());
let mut payload = normalize_chat_completions_payload(&request_body, &default_model_alias)?;
...
let requested_model =
    extract_model_override_from_last_user_text_in_chat_completions_request(&mut payload)
        .unwrap_or_else(|| payload.get("model")…unwrap_or(default_model_alias.as_str())…);
```

Today's precedence is `/model` prefix > payload `model` > **whatever the one process currently
serves** > `DEFAULT_CHAT_LLM`. A request that names no model therefore runs on the last thing that
loaded a model, and `get_running_languagemodel_alias()` returns
`LlamaCppProcessState::Running(cfg).args_handle.alias` — the alias that *first started* that
process, which need not be the alias anyone is conversing with.

Operator scenario this breaks: the browser chat (no slot part) uses model A; an MCP tool issues an
independent completion on `/slot-1/api/v1/…` naming model B; the tool's *response* turn comes back
on the bare route and either names no model or a stale one — so the chat silently continues on B
(or bounces between A and B).

Two amplifications, both from the same resolved value:

* **request defaults follow the wrong alias.** `get_request_defaults(&requested_model)` feeds
  `apply_request_defaults` — temperature/top-k/top-p/min-p/penalties/`chat_template_kwargs`/
  `reasoning_effort`. A mis-resolved turn applies the *other* agent's template and sampling. Because
  two different aliases can share one `group_key()` (`README.md`: "two names that resolve to the
  same key share one process"), the fallback can name a *different agent file* than the one being
  chatted with, and pick its template kwargs.
* **the KV attribution goes wrong.** `ensure_requested_languagemodel_is_served` ends with
  `mark_dirty(profile, &config_key)` for the *resolved* configuration. A mis-resolved chat turn
  attributes profile `default`'s live context to `p0__<B key>.slot`, so the chat's real
  `p0__<A key>.slot` goes stale and the prefill is lost even after the model is back.

### 1b. The `/model` prefix is scanned on every route and mutates the payload

`extract_model_override_from_last_user_text_in_chat_completions_request` runs in the shared path, so
an API/tool payload whose last user text begins with `/model ` **re-targets the one process and has
its message content rewritten**. In agentic traffic that is a plausible accident (documents about
this gateway, prompts quoting `/model`, chat-history replays).

### 1c. What is *not* the problem

Model switching. It costs a stop + start, and that is accepted (see §2). Everything below keeps the
switch machinery exactly as phase 3 built it.

---

## 2. Why a switch is the right cost (operator's rationale, recorded)

A switch *preserves* KV; interleaving on the one slot *loses* it. Measured in 3.2e
(`docs/unreviewed-areas.md` §19c): after a restore, the post-switch turn re-prefilled **135 of 2312**
prompt tokens (next turn 139 of 2482) — ~94 % of the prefix was skipped. Interleaving two
conversations on the one slot has the opposite shape: E3 proved a full re-prefill of A's 20-turn
history after B interleaved (§21), every turn, with nothing to restore from.

So paying a reload to keep a prefix is a good trade on this box, and it is the reason the tracked
chat model matters: it makes the switch *deliberate and returning* instead of *accidental and
stuck*. And when two models must alternate rapidly (agentic turns), the operator's lever is to point
both at the **same** model for the duration — which is cheap because profiles make same-model
concurrency a save + restore with no reload. That lever only exists because KV contexts are
preserved rather than lost; there is no version of interleaving that scales on large contexts.

Two honest caveats, recorded, not blocking:

* **The precondition was unverified — verified now (2026-11-11, P5.0).** `save p0 (A)` → stop A → serve B
  → stop B → reload A → `restore` re-prefilled **24 of 710 tokens** (96.6 % of the prefix skipped;
  3.2e's profile-only run saw 135 of 2312). Full evidence and four side-findings:
  `docs/unreviewed-areas.md` §28. One limit worth knowing before P5.2: the **detourer's** context is
  saved only past `--kv-cache-min-tokens`, so a short detour pays the reload and still loses its own
  prefix (measured: B's 351-token context at `min-tokens 512` was never written).
* Alternating **two very large** models is the worst case for a 124.9 GiB unified pool (the other
  model's pages must leave it; `docs/unreviewed-areas.md` §22 is what GTT pressure did to
  production). Big chat model + small tool model alternates; two 90 GB ones is where the trouble is.

---

## 3. The contract (what we are building)

| | **CHAT-ROUTE** | **API-ROUTE** |
| --- | --- | --- |
| paths | `/chat`, `/chat/`, `/chat/{*path}`, `/api/v1/{*path}` (bare host) | `/slot-n/api/v1/{*path}` |
| profile | `Profile::default_profile()` (`p0`) — internal only, **not a URL segment** | `slot-n` (`p1`…) |
| model source | `/model <alias>` in the last user text, **else** the tracked `chat_model_alias` | payload `model`, else the tracked `chat_model_alias` |
| payload `model` | **ignored**, then overwritten with the resolved alias before forwarding | authoritative |
| `/model` prefix scanned | yes | **never** |
| writes `chat_model_alias` | yes, every request | **never** (read-only) |
| `/stop` | yes (chat-only handle) | no |
| `GET …/models` | open (no apikey) | open (no apikey) — **already true** |
| `…/api/v2/…`, `…/api/v4/…` | `404` **by absence** of a handler (no explicit route) | same |

Rules that follow, and must be written where a reader will hit them:

1. **The running process never influences which model is served.** After this change
   `get_running_languagemodel_alias()` has **no caller on the request path**.
2. **The chat model is the system-wide default.** Every path resolves a model without knowing what
   is loaded; only the chat route can change that default.
3. **Version segment is the gate, the suffix is not.** `v1` is the only defined version at each API
   root; anything else 404s because nothing claims it. An unknown *suffix under `v1`* keeps being
   forwarded (`api_fallback` → `forward_api_request`), so upstream endpoints the gateway never heard
   of keep working — the transparent pass-through survives, unchanged.
4. **`404`, never `403`.** A 403 says "this exists and you may not"; the whole `Profile` module is
   built so nothing leaks whether a name is real (exact match, no echo, `p0` is not a valid
   segment, D28).
5. Absent ≠ unknown on API routes: **no `model` field → the chat model; a `model` that does not
   resolve → `503`**, never a silent fallback. Absent means "I don't care, give me what's hot";
   unresolvable is a client bug and must stay visible.

---

## 4. Steps

Order matters: P5.0 is a precondition probe, P5.1 is routing-only (no model-behaviour change), P5.2
is the core, P5.3-5.6 are consequences, P5.7 closes. One step per commit (AGENTS.md §2), docs in the
same commit, one `SESSION-LOG.md` row.

### P5.0 — Precondition probe: does a model switch preserve KV across a restart? **DONE 2026-11-11, PASS**

> **Result** (see `docs/unreviewed-areas.md` §28 for the table and the captures): the blob written before
> the stop was restored into a freshly reloaded process (`kv-restore: restored 686 tokens
> (1616952616 bytes) from 'p0__c723d40bc0711ba2.slot'`) and the next prompt re-prefilled **24 of 710**
> tokens. Two models, one profile, `-small` ctx, `min-tokens 512`, spare ports, same build as the box
> serves. Ran as a **bounded job** (`tmp/p5-0-job.sh`, 133 s, `CLEAN` on exit) per the new
> `AGENTS.md` §1 D. **P5.2 is unblocked.**

**Why first:** every promise in §2 and every fallback in §3 leans on
`save_kv(current, A)` → stop A → start B → … → stop B → start A → `restore_kv(default, A)`
producing a usable context. 3.2e proved only the profile-only shape (`current_profile` swap, same
configuration, no restart).

**How** (memory ladder AGENTS.md §1 + rule A + the GTT clause + the new §1 D bounded-job rule; the
box's `build-rocm` is now identity `b12242-3b4d6ab3f` — re-read it before every probe, it moved since
`b12098-149f5641b`, and a probe must use the **same** build as what is serving):

1. `free -g` → the ≥ 40 GiB rung before anything loads.
2. Probe gateway on **spare** backend ports `--llamacpp-llm-port 11999 --llamacpp-embeddings-port
   11998` (never 11440/11441 — a second instance reaps a live backend by binary + port), own
   `--kv-cache-persistence-location` (a fresh dir under `target/debug/`), `--no-default-embedding-startup`,
   `--kv-cache-min-tokens 512`.
3. Two small models only (the ~10 GB `swift15` class and one other small one). Chat in `default`
   past the min-tokens gate, switch to model B (different `group_key`), one turn, switch back to A.
4. **Pass:** the log names `restore` of `p0__<keyA>.slot` after A reloads, and the next prompt's
   eval skips the restored prefix (compare with 3.2e's 135/2312). `p0__<keyA>` survives the
   detour with a fresh `last_used_at`.
5. **Fail** (blob rejected by the manifest, or the restore errors, or the full prompt re-prefills):
   stop. Record it in `docs/unreviewed-areas.md` as §28, and re-open the premise of P5.2's fallback
   (a fallback that silently costs a full re-prefill per tool turn is a different decision).

Capture `logs/kvprobe-p5-0-<ts>.log` + a `.jsonl` of the turns; outcome row into
`docs/unreviewed-areas.md` §27e.

### P5.1 — Route contract (routing only) — **DONE (5.1a 2026-11-09, 5.1b 2026-11-12)**

> **As landed, and where the plan was wrong.** Everything below shipped. Three deltas worth knowing
> before reading on: **(a)** U7 undercounted — the claim was two tests pinned `/default/api/v1/models`
> → `200`, it was **three** (`a_defined_but_disabled_profile_is_a_404` interpolates the segment, so a
> literal-string grep missed it); all three moved to the 404 side. **(b)** class 3 needed a signature
> change, not just a new `warn`: `api_fallback_impl` now takes `Option<Profile>` (`None` = the bare
> `/api/v1` root), which P5.2 keeps. **(c)** two tests were deleted with their routes
> (`profile_chat_document_and_ui_calls_carry_the_profile`, `profile_chat_redirects_to_the_trailing_slash`)
> and replaced by one (`the_removed_profile_chat_routes_are_404_and_touch_nothing`), so the integration
> count is **31**, not 32. `unmatched_paths_answer_404_and_are_logged` now pins all three classes. The
> `chat_ui_dispatch_for` / `chat_ui_document_for` profile parameters stayed: their only caller now
> passes `Profile::default_profile()`, and P5.2 needs that threading.

**`gw-server/src/domain/profile.rs`**

* Routability: the default entry (index 0) **is not a URL**. Keep `from_url_segment` (internal
  table lookup, used by `default_profile()` and diagnostics) and make the *routing* function
  reject index 0:
  ```rust
  /// A profile is routable when its URL segment exists. The chat profile (index 0) is
  /// deliberately **not** routable: the chat route is the bare host (`/chat`, `/api/v1/…`),
  /// there is no `/default/…` (D43).
  pub fn is_routable(self) -> bool { self.index > 0 }
  pub fn from_url_segment_enabled(segment: &str, enabled: usize) -> Option<Self> {
      Self::enabled(enabled).find(|p| p.url_name == segment && p.is_routable())
  }
  ```
* Keep `--kv-cache-profiles N` = "first N table entries" (entry 0 is the chat profile, so the
  default of 3 routs `slot-1`, `slot-2` — **the same set as today minus `default`**). Say so in
  the module doc, the flag's help text and README. *Rejected alternative:* counting slot routes
  (would silently make `slot-3` routable at the current default).
* Tests to rewrite: `routing_only_accepts_the_enabled_subset` (assert `default` is rejected while
  `default_profile()` still resolves, and `enabled(2) == ["default","slot-1"]` stays true as a
  *table* statement but the routed set is `["slot-1"]`), and `everything_else_is_rejected` gains
  `"default"` as a routing input (separate test — `from_url_segment("default")` must stay `Some`).

**`gw-server/src/application/openairouter.rs`**

* Delete the explicit `.route("/api/v2/{*path}", any(|| async { StatusCode::NOT_FOUND }))` — the
  root `.fallback(unmatched_route)` already answers `404`, and now also logs it (D46).
* Delete `/{profile}/chat`, `/{profile}/chat/`, `/{profile}/chat/{*path}` and their handlers
  `profile_chat_redirect`, `profile_chat_document`, `profile_chat_dispatch`. One UI document, on
  the chat route. `profile_api_dispatch` keeps `/{profile}/api/v1/{*path}`.
* ~~`redirect_chat`: `Redirect::permanent` → `Redirect::temporary`~~ — **done 2026-11-09 (P5.1a)**:
  both sites are `Redirect::temporary` now (axum's `permanent` was **308**, see U2/D49), and the two
  tests that pinned `PERMANENT_REDIRECT` pin `TEMPORARY_REDIRECT`.
* Logging, the three 404 classes (§27c) — the client sees the same bare `404`, the log says which:
  ```rust
  // 1. no route claims the path (wrong API version, junk)              -> unmatched_route (exists)
  // 2. first segment is a profile name that does not route: an unknown
  //    name, a disabled one, or `default`                              -> NEW warn in profile_api_dispatch
  warn!("profile segment '{segment}' does not route (unknown, disabled, or `default` \
         — the chat route is the bare host) -> 404");
  // 3. an unexpected path under a live v1 root is forwarded; its warn must
  //    name the profile (profile_api_dispatch currently passes only the tail)
  warn!("unexpected {method}-request to /{profile}/{api_path}");
  ```
  Never echo the segment into the *response*; logs are for the operator (D13).

**Tests:** update `gw-server/tests/chat_ui_integration.rs` — the removed-route tests, `/default/…`
now `404` (both `/default/chat/` and `/default/api/v1/chat/completions`), `/slot-1/chat/` `404`,
`/api/v2/anything` `404`, `/slot-1/api/v2/x` `404`, `GET /slot-1/api/v1/models` still open and still
`200`.
  **Concretely, from U7:** the `"/default/api/v1/models"` entry has to move from the `200` list to the
  `404` list in `profile_api_models_are_open_and_answered_by_the_gateway` (`chat_ui_integration.rs:787`)
  **and** in `stateless_routes_are_unaffected_and_the_removed_agent_surface_stays_gone` (`:997`); add
  `/default/chat/` and a `/slot-1/chat/` → `404` case; the two redirect tests are already on 307.

**Docs same commit:** `README.md` surface table, `docs/PLAN.md` §3.1 contract, design §4 + §21.

### P5.2 — The tracked chat model (the core)

**State** — `defaultmodelsservice.rs`, next to the 3.1 identity state:

```rust
pub struct KvSlotState {
    pub current_profile: Option<Profile>,
    pub last_known_cfg: Option<Arc<LlamaCppConfigArgs>>,
    pub dirty: HashMap<(Profile, String), bool>,
    pub last_n_prompt_tokens: HashMap<(Profile, String), u64>,
    /// The alias the chat route converses with (D44). `None` until the first chat request,
    /// which resolves to `DEFAULT_CHAT_LLM`. Only the chat route writes it; API routes read it.
    pub chat_model_alias: Option<String>,
}
```

**Port** — `domain/ports/mod.rs`. Two methods instead of one with a flag, so the invariant is
structural: an API route *cannot* write the chat entry.

```rust
/// Chat route: resolve the chat model (`/model` prefix, else the tracked alias, else
/// `DEFAULT_CHAT_LLM`), make it served on the default profile, **record** it, and return
/// the alias actually served so the router can rewrite `payload["model"]`.
async fn ensure_chat_model_is_served(
    &self, command_alias: Option<String>, cancel: &Arc<dyn RequestCancel>) -> Result<String, ()>;

/// API route on a slot profile: the alias is the caller's (payload, or the chat-model
/// fallback already resolved by the router). Never touches `chat_model_alias` (D45).
async fn ensure_api_model_is_served(
    &self, profile: Profile, alias: &str, cancel: &Arc<dyn RequestCancel>) -> Result<(), ()>;

/// The tracked chat alias, or `DEFAULT_CHAT_LLM` when nothing has been tracked yet.
/// Reads may drop an unresolvable tracked alias (see "validation" below).
fn current_chat_model(&self) -> String;
```

Implementation notes:

* `ensure_requested_languagemodel_is_served` stays as the **single activation body** (the §9 case
  table, the D40 lock, the C1b observation), reached by both wrappers. Refactor the trait method into
  a private `async fn activate(&self, profile, alias, cancel)` so the wrappers can hold
  `activation_lock` across *resolve → activate → record* — that is what makes "tracked alias"
  and "served configuration" impossible to desynchronize under concurrency. Do **not** hold the
  `std::sync::Mutex` on `KvSlotState` across an `await`.
* Record **only on success** (the activation returned `Ok`), and only an alias that resolved. A
  failed switch leaves the tracked value where it was.
* Latest-wins when two chat requests race (same semantics as D40).

**Router** — split `post_chat_completions_impl` into the two classes with a small shared tail
(`read_request_head_and_body` → normalize → `apply_request_defaults` → serialize → forward):

```rust
// CHAT ROUTE  (/chat/v1/chat/completions, bare /api/v1/chat/completions)
let command = extract_model_override_from_last_user_text_in_chat_completions_request(&mut payload);
let served  = svc.ensure_chat_model_is_served(command, &cancel).await?;   // 503 on failure
if payload["model"] != served { warn!("chat route ignores payload model '{}' -> '{served}'", …); }
payload["model"] = served.into();                                          // llama.cpp sees the truth

// API ROUTE  (/slot-n/api/v1/chat/completions)
let requested = match payload.get("model") {
    None | Some(Value::Null) | Some(Value::String(s)) if s.is_empty() => {
        let m = svc.current_chat_model();
        info!("POST /{profile}/api/v1/chat/completions carries no model — using the chat model '{m}'");
        m
    }
    Some(Value::String(s)) => s.clone(),          // unknown alias -> 503 from ensure_api_*, no fallback
    Some(_) => return Err(StatusCode::BAD_REQUEST),
};
svc.ensure_api_model_is_served(profile, &requested, &cancel).await?;       // never writes the entry
```

(`apply_request_defaults` keeps taking the **resolved** alias in both classes — that is the point.)

* `chat_ui_document_for` (`/chat/`) must call `current_chat_model()` instead of
  `get_default_languagemodel_alias()`, so opening the page neither forces the env default nor
  fights the tracked one (`--no-chatui-model-ensure` unchanged).
* Remove `get_running_languagemodel_alias()` from the request path. Keep the method (P5.4/P5.5
  status readout uses it).
* Embeddings untouched (`ensure_requested_embeddingmodel_is_served`, separate process, own default).

**Validation (both read and write):**

* write: only a resolvable alias (`model_loader.get_model_configuration(alias).is_ok()`).
* read: if the tracked alias no longer resolves (agent JSON removed/renamed), drop it, `warn`, and
  use `DEFAULT_CHAT_LLM`. Without this a deleted agent pins **every** chat request to `503` with no
  escape except a hand-typed `/model`.
* a `/model <unknown>` on the chat route → `503` (unchanged behaviour) **and no write**.

**Tests.** Service (`defaultmodelsservice.rs`, mock controller + stub slot server):
1. chat route with no command and no tracked → resolves to `DEFAULT_CHAT_LLM`, records it;
2. `/model B` on the chat route → serves B and records B; a following model-less chat request serves B;
3. `ensure_api_model_is_served(slot-1, B)` does **not** change `current_chat_model()`;
4. an unresolvable tracked alias → `current_chat_model()` falls back + clears (warn);
5. a failed activation does not record;
6. `ensure_chat_model_is_served` returns the served alias and two racing callers converge
   (latest-wins, no interleaved write).
Integration (`chat_ui_integration.rs`, mock pipeline, captures the forwarded payload):
7. `POST /slot-1/api/v1/chat/completions {"model":B}` then `POST /chat/v1/chat/completions {}` →
   the forwarded payload's `model` is still A (this is the regression test for the reported bug);
8. same pair with the *bare* `/api/v1/chat/completions {}` → A;
9. bare `/api/v1/chat/completions {"model":"something-else"}` → forwarded `model` is the tracked A
   + the mismatch warn;
10. `/slot-1/…` with no `model` → forwarded `model` = the tracked chat alias, slot profile unchanged,
    `p0`'s dirty key untouched;
11. `/slot-1/… {"model":"nope"}` → `503`, tracked alias unchanged;
12. `/model X` text arriving on `/slot-1/…` does **not** switch and does **not** rewrite the message.

**Docs same commit:** README (the deviation on bare `/api/v1/*` — it is **not** OpenAI-conformant by
decision: `model` is ignored there; a client that needs model control uses a slot route), PLAN §3.1,
design §21, `AGENTS.md` §3 (the new "the running process never selects the model" fact).

### P5.3 — `/stop` = "go idle", chat route only

Wanted semantics (operator, 2026-11-09): `/stop` is the operator's local handle to make the server
idle. It must stop **all** `llama-server` processes **and** the stable-diffusion work, and everything
must come back lazily from ordinary requests. It is reachable **only through the chat route**.

Reading of the current `/stop` branch in `openairouter.rs`: `check_user_prompt_for_stop_llamacpp` →
`save_current_before_stop()` (3.5) → `languagemodelmanager.stop_llamacpp_process()` →
`embeddingmodelmanager.stop_llamacpp_process()` (D42) → the synthetic SSE "No llama.cpp-processes
running". **Stable diffusion is not stopped**: `stable_diffusion_service().abort_all()` sits further
down the function, in the normal completion path. Verify with grep before editing
(`grep -n "abort_all" gw-server/src -r`), and read
`DefaultStableDiffusionService::abort_all` to see whether it cancels the running job or also kills
the `sd-cli` child (§27d — unverified here).

Changes:

1. `/stop` is recognized **only on the chat route** (consistent with D44: prompt prefixes belong to
   the chat). Keep the exact-match rule (the C4 fix): only `/stop`, never a message containing it.
2. Add the SD stop to the branch, after the two llama-server stops: `abort_all()` plus, if it turns
   out `abort_all` only cancels, whatever it takes to end the child (decide from the code, and write
   the answer into `docs/unreviewed-areas.md` §27d either way).
3. Keep `chat_model_alias` across the stop (lazy restart should return to the model you were
   chatting with, not `DEFAULT_CHAT_LLM`), with an `info` line naming it.
   *(Operator 2026-11-11, deciding D51: `/stop` **aborts all** the work — LLMs, embeddings, SD — but
   **persists** the KV contexts where they apply: the save rules are unchanged, and a context under
   `min_tokens` is cheaper to re-prefill than to write and read back, so saving it would win nothing.)*
4. Clear the KV identity claims that stop invalidates: `current_profile = None`, `last_known_cfg =
   None` after `save_current_before_stop()`, so the state does not assert a live context the dead
   slot no longer holds. (Dirty flags: a successful save already cleared the one for the stopped
   configuration; leave the rest.) Log it.
5. Lazy restart must be proven, not assumed: after `/stop`, an embeddings request restarts the
   embeddings backend (D42 already claims this), a chat request reloads the chat model + restores
   `p0`, and an `/slot-1` request loads its own model. Pin the order in a test:
   `save → stop llm → stop embeddings → sd abort`.
6. `kill -9` stays documented-and-not-fixed (4.1).

Tests: 2-3 service + 1-2 integration (the order pin; `/stop` on `/slot-1/…` is **not** a stop and
hits the model as an ordinary prompt).

### P5.4 — `/model` readout, local replies, the mismatch warns — **LANDED 2026-11-14**

What shipped (`gw-server/src/application/openairouter.rs`, tests in `model_command_tests` + three
integration tests):

* `take_chat_model_command` classifies the **first word** of the last plain-text user message:
  `Readout` (bare `/model`), `SetOnly(alias)` (the command is the whole message), `SetAndAsk(alias)`
  (command + prompt). `/modelx`, `/models/…`, `/model_x` and a `/model` deeper in the sentence stay
  prompts — pinned by `words_that_merely_start_with_the_command_are_prompts`.
* Bare `/model` answers **before** `ensure_chat_model_is_served`, so it cannot load anything
  (verified live: the process count does not move) — the read side D47 left behind.
* `SetOnly` switches, then answers with the state instead of forwarding the empty prompt (D50).
* `local_chat_answer` honours `stream`: SSE `chat.completion.chunk` + `[DONE]` for the UI, a plain
  `chat.completion` otherwise. `usage` is all zeros — no model ran.
* The API-route fallback (no `model` in the payload) escalates to `warn` **only when it also changes
  the served backend**, naming both aliases: that is the expensive surprise (R5).
* New port method `ModelsServiceInPort::is_kv_persistence_enabled()` for the `kv:` field.
* Known limitation, documented not fixed: `/model` inside a **multimodal** content array is not
  detected (`process_last_user_prompt_in_chat_completions` only reads string content).

Live (spare ports, rebuilt binary): bare `/model` JSON + SSE, `/model <27B>` command-only (local reply,
`usage` 0, model loaded), readout afterwards naming it, `/models are listed where?` still forwarded.


* **`/model` with no argument** → local reply, no model call:
  `chat model: <tracked> · serving: <running alias or "nothing"> · profile: default · kv: <on|off>`.
  This replaces the read side of the withdrawn admin API (D47) where the operator actually is.
* **A command-only message** (`/model X`, `/stop`) gets a local reply instead of forwarding an empty
  user message — today `/model X` strips to `""` and still pays a turn.
* Warn once per request whenever the payload model ≠ the resolved alias on the chat route (P5.2), and
  an `info` when the API-route fallback to the chat model fires (P5.2); **escalate to `warn`** if
  that fallback also causes a model switch (the expensive surprise), naming both aliases and both
  config keys. Same instinct as step 1.5's `unmatched {method} {path}`: make the silent cross-route
  mistake visible.
* Known limitation to document, not fix: `/model` in a **multimodal** content array is not detected —
  `process_last_user_prompt_in_chat_completions` only reads string content.

### P5.5 — Withdraw the admin API (D47) — **LANDED 2026-11-16**

Delete, do not runtime-disable (precedent: `/agent/{agent}` in 1.3a and `/api/{n_parallel}/…` in
1.3b were pure deletions):

* `gw-server/src/application/modelmanagerrouter.rs` + `application/mod.rs::model_manager_router` +
  the mount in `main.rs` (find it with `grep -n "model_manager_router" gw-server/src`), and any
  `LlamaCppRunConfigDto` sites that exist only for it.
* Reason to record in PLAN: `PUT /admin/llamacpp/llm` accepts a full `LlamaCppRunConfigDto` and
  starts a process with arbitrary argv, bypassing the agent policy, the D40 activation lock, the §9
  case table **and** the tracked chat alias. It is the one way to make `current_profile` lie.
* **Check callers first** (cannot be checked this session — no shell): `run_*.sh`, `*.py`/harness
  scripts, `examples/`, tests, and the docs. Anything that probes `/admin/llamacpp/llm` moves to
  `/model` (P5.4) or the optional read-only `GET /status`.
* Optional, only if the operator wants a machine-readable readout: `GET /status` returning
  `{ running_alias, chat_model, current_profile, kv_persistence, kv_store_dir }` — read-only, no
  config injection, so it does not inherit the problem. Leave it out if `/model` is enough.
* Update README known-gap 6 ("the admin API can start a backend with arbitrary arguments") →
  "removed by decision D47".

### P5.6 — Persist the tracked chat model across restarts (optional, low priority)

* One small file in the KV store directory, written on change, read before the first spawn:
  `<kv-dir>/chat_model.json` (`{"chat_model_alias": "…", "updated_at": "…"}`).
* Constraints: the name must not match `*.slot` or `*.manifest.json`, **and** the §12 sweep must
  provably ignore an unexpected file there — read the sweep's rules before choosing the name; if the
  sweep is not tolerant of extra files, this step is dropped, not worked around.
* With `--kv-cache-persistence-location none` or a directory locked by another instance (D30) there
  is no place for it → in-memory only, which is exactly today's behaviour. Never fail a request over
  it (invariant 4).

### P5.7 — Closeout

* Gates (AGENTS.md §4): `cargo check --workspace --lib --bins --tests -j 1`; `cargo test -q
  --workspace --lib` (expect the §24b stub-server flake, ~50 %, run until green); `cargo test -q -p
  gw-server --bin gw-server`; `cargo test -q -p gw-server --test chat_ui_integration`. No
  `cargo fmt --all` (AGENTS.md §2); format only touched files.
* **Live scenario** (the point of the phase), spare ports, small models, same build as production:
  1. chat on the bare route, model A, several turns past the min-tokens gate;
  2. a tool-shaped request on `/slot-1/api/v1/chat/completions` with `{"model": B}`;
  3. back to the bare route, **no** `model` field → answers on A, and the prompt-eval skips the
     restored prefix (compare with 3.2e's 135/2312);
  4. `p0__<keyA>.slot` is the file that got restored and its dirty key never became `p0__<keyB>`;
  5. a `/slot-1` request with no `model` answers on A and writes nothing to the chat entry;
  6. `/model C` in the chat changes the bare route only; `/stop` idles everything; the next chat
     request comes back on C.
  Capture `logs/gateway-p5-<ts>.log` + a jsonl; outcome into `docs/unreviewed-areas.md` §27/§28.
* Docs final pass: README surface + behaviour, PLAN status block (`DONE P5.x`) + §3.1 + the D43-D50
  rows and their NEXT/OPEN lines, design §21 status, `AGENTS.md` §3/§5, `SESSION-LOG.md` rows, and
  `PROGRESS.md` rewritten to whatever is actually left.

---

## 5. Known unknowns — **all closed 2026-11-09** with a working shell

The first drafting pass had no shell (context-mode hooks failing `NODE_TOO_OLD`), so every call-site
claim was marked for verification. Node is now 24.22.2 and these are answered from greps and the
green gate set. Two of them **changed the plan** (U7, U2).

| # | answer | effect |
| --- | --- | --- |
| **U1** | `get_running_languagemodel_alias` has exactly **one** request-path caller: `openairouter.rs:514`. Others are the trait (`ports/mod.rs:99`), the impl (`defaultmodelsservice.rs:801`) and the two mocks (`main.rs:1522`, `chat_ui_integration.rs:242`) | P5.2 removes one call site + keeps the method for the status readout; the mocks keep compiling unchanged |
| **U2** | **two** tests pinned `StatusCode::PERMANENT_REDIRECT`: `chat_redirects_to_slash_with_308` (`chat_ui_integration.rs:402`) and `profile_chat_redirects_to_the_trailing_slash` (`:901`) — and axum 0.8's `Redirect::permanent` is **308**, not 301 (`axum-0.8.8/src/response/redirect.rs:54`) | **D49 corrected and landed** (both sites → `Redirect::temporary`, both tests → `TEMPORARY_REDIRECT`, the first renamed `…_with_307_not_a_cached_permanent`); the doc wording "not 301" was wrong and is fixed in PLAN/README/design §21.3 |
| **U3** | callers of `/admin/llamacpp/*`: `gw-server/examples/start_model_via_admin_api.rs`, `gw-server/http/curl.sh:7` (operator script), the mount `main.rs:830`, the router `application/mod.rs:19` | P5.5 deletes the router + **the example**, and edits `http/curl.sh` (ask the operator before touching their script) |
| **U4** | `abort_all()` → `DefaultStableDiffusionService::abort_all` → the adapter's `config.stop()` → `StableDiffusionCppConfig::stop` (`stablediffusionconfig.rs:580`) sends the kill sender and **awaits** `killed_receiver` — it kills the child, it does not merely cancel | P5.3's SD half is **one awaited call** in the `/stop` branch; no extra machinery needed |
| **U5** | `kv_cache_store::sweep` classifies by byte-suffix only — `.slot` → blob, `.manifest.json` → manifest, **anything else is ignored** (`kv_cache_store.rs:439-448`); budget accounting likewise counts only `.slot` (`:1065`) | **P5.6 is viable**: `chat_model.json` in the store directory is invisible to the sweep and to the budget. No workaround needed |
| **U6** | live callers of the activation entry points: `openairouter.rs:325` (`ensure_any…`, the UI document) and `:608` (`ensure_requested…`); `stablediffusionrouter.rs:83` is **commented out** (a dead block marked "WRONG: STABLE DIFFUSION PROCESSES ASYNC…"); ~25 test call sites in `defaultmodelsservice.rs`, plus the two mocks | P5.2 has two real call sites to re-shape. the dead SD block **stays** (Q1 answered 2026-11-11: it is D51's unimplemented intent, not dead code — P6 replaces it, see `agentic-state/SD_POOL_BORROW_TASK.md`) |
| **U7** | **two integration tests assert `/default/api/v1/models` answers `200`**: `profile_api_models_are_open_and_answered_by_the_gateway` (`:787`) and `stateless_routes_are_unaffected_and_the_removed_agent_surface_stays_gone` (`:997`) | P5.1 must move `"/default/…"` from the `200` list to the `404` list in **both** tests (it is currently evidence that `/default/` routes, i.e. the thing D43 removes) |
| **U8** | still open, and it is a llama.cpp question, not a gateway one: does `llama-server` reject a `model` value it does not serve? Check `/data0/inference/llama.cpp` @ `149f5641b` `server_chat.cpp` during P5.2 | decides whether the forced `payload["model"] = served` rewrite is *required* for correctness or only for honest logs. Do the rewrite either way |
| **U9** | the "first N entries" wording lives in **four** places: `domain/profile.rs` module doc (`:22`, `:44`, `:50`), `model.rs:34-39` (`kv_cache_profile_count` doc), `main.rs:293` (the clamp warning) and README's flag table | P5.1 updates all four to "entry 0 is the chat profile and is not a URL" — otherwise the flag reads as if `default` were reachable |

Measured 2026-11-09 with the redirect change in the tree: `cargo check --workspace --lib --bins
--tests -j 1` clean; workspace `--lib` green; `-p gw-server --bin gw-server` **13 passed**; `-p
gw-server --test chat_ui_integration` **32 passed**. `rustfmt --check` on the two touched files reports
only **pre-existing** hunks (the `from_url_segment_enabled` call groups, the blank-line runs, the
`stop_llamacpp_process` chain, and one in the test file at `:1636`) — none at the lines P5.1a touched,
left exactly as they are per AGENTS.md §2 (no repo-wide `cargo fmt`).

---

## 6. Risks and accepted costs

| # | risk / cost | disposition |
| --- | --- | --- |
| R1 | bare `/api/v1/*` is **not** OpenAI-conformant: `model` is ignored | **accepted by the operator** (single user; a client needing model control uses `/slot-n/api/v1`). Must be stated in README and §3.1, not discovered |
| R2 | a tool pointed at the bare base URL now joins the chat's profile → interleaves on the one slot and churns `p0` | the C1b busy-slot WARN (D39) is the detector; README rule "tools go on `/slot-n/…`"; the payload-mismatch WARN names it per request |
| R3 | the chat route ignoring the payload breaks the UI's model selector (it displays X while the server answers Y) | **accepted**: the UI's selector is cosmetic on the chat route; `/model` is the lever, `/model` bare is the readout |
| R4 | `/default/…` and `/slot-3/chat/` bookmarks 404 | accepted ("I am the only user"); no redirects, plain 404 |
| R5 | an API-route fallback to the chat model can trigger a **model load** (minutes on the 90 GB class) | logged at `warn` when it changes the served model; documented next to the flag list |
| R6 | two large models alternating = GTT pressure (§22: production lost its device once under a second GPU stack) | operator lever: keep the tool on the *same* model or a small one; probe rules in AGENTS.md §1 still apply |
| R7 | a model switch only preserves KV **if** P5.0 passes | **closed 2026-11-11: P5.0 passed** (24 of 710 tokens re-prefilled after a restore across a restart, §28). The residual is R6 (two large models), not R7 |
| R8 | removing the admin API takes away a read handle | `/model` bare (P5.4) + the optional read-only `GET /status` |
| R9 | `payload["model"]` rewrite makes request logs differ from what the client sent | intentional; the warn in R2 records the client's value |

---

## 7. Explicitly out of scope

* Real concurrency: `--parallel > 1`, multiple `llama-server` processes, per-profile quotas
  (design §20 keeps this out; one `id_slot = 0` stays).
* A per-**conversation** chat model. The chat model is one global value, and so is profile
  `default`'s KV: two browser tabs already share the one slot. A second simultaneous chat is a chat
  *identity* feature, not a URL profile — do not fake it with `slot-n`.
* Stream-key isolation (`X-Conversation-Id` / `conv::model`, §16b): still an open decision, untouched.
* Group-key canonicity (PLAN OPEN line, FINDINGS C6b): untouched.
* `kill -9` handling (4.1 documented it, did not fix it).
* Credential/log hardening (D13).

## 8. Tree state and commits (2026-11-09 closeout) — **committed**

Two commits on top of `a91a398`, gates green before each:

| commit | content |
| --- | --- |
| `0f22bf2` | `docs: decide D43-D50 — the chat route and the tracked chat model (P5, not implemented)` — AGENTS.md, README.md, `docs/PLAN.md`, `docs/kv-cache-profiles.md`, `docs/unreviewed-areas.md` |
| `2b54297` | `P5 step 5.1a: /chat and /{profile}/chat redirect 307, not axum's 308 (D49)` — `openairouter.rs` (2 sites) + the two pinning tests |

Still uncommitted, and **left alone on purpose** — these are the operator's own edits, never to enter
an index (never `git add -A`): modified
`docs/kv-persistence-and-agents.md`, `docs/preview-v2/{agents/coder,agents/research,qwen3.8-flash-next}.json`,
`staticmodelconfig/static_config_files/{kolibri-1-q8,kolibri-1-q8-cq8,qwen3.8-flash-next-no-thinking-iq4-xs,qwen3.8-flash-next-no-thinking-iq4-xs-cq8,qwen3.8-flash-next-thinking-iq4-xs,qwen3.8-flash-next-thinking-iq4-xs-cq8}.json`;
untracked `package-lock.json`, `prompt-injection-smell-2026/`,
`staticmodelconfig/static_config_files/{flint-q8,flint-q8-cq8,qwen3.8-27b-byteshaped,qwen3.8-27b-byteshaped-cq8}.json`.

The commit messages, kept here because they carry the reasoning the diffs do not:

```bash
# 1. the decision record (no behaviour change)
git add AGENTS.md README.md docs/PLAN.md docs/kv-cache-profiles.md docs/unreviewed-areas.md
git commit -m "docs: decide D43-D50 - the chat route and the tracked chat model (P5, not implemented)

The bare host becomes the chat route (/chat, /api/v1/…), /slot-n/api/v1/… the API routes; the
chat's model is tracked server-side instead of falling back to whatever the one process happens
to serve. That fallback (openairouter.rs:514) is the bug: the same resolved string also picks
the agent's request defaults (chat_template_kwargs, sampling) and the (profile, config key) the
KV dirty flag is recorded under, so one mis-resolved request applies another agent's chat
template and attributes p0's context to the wrong blob (unreviewed-areas §27a).

No behaviour change in this commit. PLAN §2 gains D43-D50, §3.1 marks the P5 rows, README gains
the two-route-class table and the deliberate OpenAI deviation, design gains §21, unreviewed-areas
§27a-f, AGENTS §5 the open phase. Checks U1-U9 ran with a working shell (Node 24.22.2) and two of
them changed the plan: two integration tests pin /default/api/v1/models -> 200 (P5.1 moves them to
the 404 list), and axum's Redirect::permanent is 308, not 301."

# 2. the one code change that landed (D49)
git add gw-server/src/application/openairouter.rs gw-server/tests/chat_ui_integration.rs
git commit -m "P5 step 5.1a: /chat and /{profile}/chat redirect 307, not axum's 308 (D49)

Redirect::permanent in axum 0.8 is 308 Permanent Redirect (redirect.rs:54) and, like 301, is
cacheable by default: a cached trailing-slash normalization outlives the code that issued it, so a
later decision to serve the document at /chat directly would be fought by every browser that ever
visited. Both sites become Redirect::temporary; the two tests that pinned PERMANENT_REDIRECT pin
TEMPORARY_REDIRECT and the first is renamed to say why.

Verified: cargo check --workspace --lib --bins --tests -j 1 clean · workspace --lib green ·
-p gw-server --bin gw-server 13 passed · -p gw-server --test chat_ui_integration 32 passed.
rustfmt --check on both touched files shows only pre-existing hunks, none at the lines changed
(AGENTS.md §2: no repo-wide fmt)."
```

Flake measurement 2026-11-09 (for §24b): `cargo test -p gw-server --lib` ran **7 times, 2 red** (1
failure each time, name not captured — `cargo -q` suppressed it and it was gone on rerun), the
integration suite 32/32 every time, 13/13 bin. Same profile as the recorded ~50 %.

**P5.0 is done and passed (2026-11-11); P5.1b is done and green (2026-11-12).** Next: **P5.2** — the
tracked chat model (`chat_model_alias`, the two port methods, the chat/API split of
`post_chat_completions_impl`, the `payload["model"]` rewrite, `get_running_languagemodel_alias()` off
the request path), which P5.0 unblocked. Two standing rules this phase learned the hard way: a live probe is a **bounded job**
(`AGENTS.md` §1 D — the tool call returns only after `CLEAN`), and re-prefill counts come from the
gateway log's `prompt eval time`, not from `usage.timings` (§28d).
