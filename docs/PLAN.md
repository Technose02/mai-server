# PLAN — llama.cpp integration rework

Authoritative plan. Background: `docs/llamacpp-runtime-audit.md` (findings/measurements) ·
`docs/kv-persistence-and-agents.md` (agent/group/slot design) · `docs/preview-v2/` (target files) ·
`../LLAMA_STRIX_HALO_KB.md` (the machine: decode law, load modes, every measured configuration).

Branch: **`vibed`** (pinned 2026-11-20 from the then-current `chat-model-tracking`, which was itself
fast-forwarded from `branch-for-research-only` on 2026-11-14). It is a pure superset of `main`
(189 commits, linear history, no merge commit): merging it later is a fast-forward.
**Status (2026-11-16): P0-P5 complete** (KV profiles, agents/aliases, the chat-route contract, the tracked
chat model, the `/model` readout, **the admin API deleted**), **P3 closed and reviewed** (P3.1-P3.4
measured; P3.4 deep-reviewed in §37), **P6.1/P6.2 landed** (the SD borrow; shape **B1** until
**D78 took B3** on 2026-11-18), and the serving/memory layer is **D56-D78**:

* guard on `MemAvailable` only, `memory-gib` = the `MemAvailable` a start consumes (D59/D67);
* `mlock` everywhere it fits, `cpu-moe` for the 104 GiB window, **`mmap`+GPU-experts refused** (D60/D64);
* **ROCm is the desktop backend** (D64), Vulkan keeps the full-GPU profile;
* lazy + evicted embeddings (D65); the **whole catalogue's** page cache dropped before a cold-box start,
  never a file a process maps (D58/D69);
* a **refusal is one attempt with its reason in the `503` body** (D68);
* the catalogue **folds to aliases**: 50 files = 50 process groups / 110 names (D73/D74; renamed 2026-11-17,
  `inkling-2-mini` added 2026-11-24 by D81);
* **one profile runs on a newer engine than the rest**: `inkling-2-mini` pins build **12679**, the other 49
  stay on **12557**, and its Vulkan-over-ROCm choice is measured rather than inherited (**D82**). The
  catalogue-wide build-adoption pass is **queued, not run**; the procedure for all of this —
  engine compatibility, `memory-gib`, bench method, backend comparison — is
  [`docs/model-onboarding.md`](model-onboarding.md);
* **aliases of one group share the process** (D75); `slots.count` stays **S=1** (D71); a stream-key
  registry, if ever built, is keyed by **profile** (D72).

**Read `agentic-state/HANDOFF-NEXT-SESSION.md` first** — rewritten 2026-11-20: state, the vocabulary,
the rules as implemented, the ordered open work (A3 → B1 → C1 → B2/B3 → C2 → C3), the twelve traps and
the ten-minute verification recipe. `agentic-state/SESSION-PROMPT.md` is the ready-to-paste first
message for the next session.

**Backend abstraction (agreed 2026-11-19; first steps landed, the rest planned):** the design is written down in
`agentic-state/BACKEND_ABSTRACTION_DESIGN.md` — gw-server supplies only `(slot, alias)`, the engine owns
persistence and its own file, capabilities are optional (`SlotCacheOutPort`), variations (vulkan/rocm,
which binary) live inside the engine's config, and **the chat surface is deliberately llama.cpp-shaped
and on its way out**. The chat surface already lives in its own module (`application/chat_router.rs`,
with the neutral plumbing in `application/completions.rs`), so removing it later leaves the API surface
untouched. **The executable plan is §9 (A0, A5, A1, A2, A3, B1, B2, B3, C, D — each a commit with its
own tests and acceptance); §9b holds the decisions, all answered.** Landed so far (all 2026-11-19): the
vocabulary — a catalogue entry is a **profile**, the KV identity is a **slot** (`4f12fce`, `18924b7`) — and
**A0** (`09948e5`): ten slots, fixed, all routable, `--kv-cache-profiles` deleted. **A3 landed
2026-11-20**: the default cache location is the user's cache root (`$XDG_CACHE_HOME/mai-server` →
`~/.cache/mai-server`, `~/Library/Caches/mai-server`, `%LOCALAPPDATA%\mai-server\cache`),
`--kv-cache-root` / `MAI_KV_CACHE_ROOT` override it, and `using cache_root … (kv persistence: on|off,
<cap> GiB, <age> days)` is logged on every start. **B1 is complete too** (`9133f6d`, `aaa7869`, and
B1c): store, header, `/slots` client and the whole save/restore protocol live in
`inference-backends::llamacpp::slotcache`, the gateway talks to them only through
`SlotCacheOutPort`, and `rg '\.slot|manifest\.json|config_key_of' gw-server/src` finds no code.
Also recorded
there: **no default engine and no default executable** — a profile *is* bound to a backend kind and that
kind's config, and there is no global vulkan/rocm switch for good reasons (§6d).

**Backend abstraction, remaining:** **B3** (policy at construction — `CachePolicy { root, max_bytes,
max_age_days, min_tokens }`, `enforce()` on start, and the *alias identity* the "alias gone" rule
needs) · **B2** (collapse the §9 case table into `start(target)`/`stop()`, deleting
`KvSlotState.last_known_cfg`/`last_n_prompt_tokens`) · **C1-C3** — and C is **not** just a rename: measured 2026-11-20,
`gw-server` still holds **239 references** to five llama.cpp-named types, with `LlamaCppConfigArgs` and
`LlamaCppProcessState` *in the port signatures* (`ports/mod.rs:55,250`), so no other engine could
implement the port. C1 introduces `EngineLaunch`/`EngineState` so the gateway holds no engine type, C2
renames the rest, C3 proves it with a fake engine through the API routes. C1 depends on B1 (the
`config_key` lives with the store). See `agentic-state/BACKEND_ABSTRACTION_DESIGN.md` §9.

**Next:** the one §29e item left (a *second* concurrent SD request on the same `sd_config`), then the
catalogue-wide `memory-gib` declarations — still derived, not measured per agent. P3.3's cold-box arm,
R5, §29e/B3 (D78) and P5.6 (D76) all closed 2026-11-17/18. Every gate number lives in
`docs/unreviewed-areas.md` §40 (114 + 16 + 43 + 83 [+1 ignored] + 13, 2026-11-20; the totals moved
because B1 moved 49 tests from `gw-server` into `inference-backends`).

```
DONE      audit · agent/group/slot design · target file shape · plan
DONE P0   load-mode mmap · --fit off · threads = physical cores · --cache-ram 4096 · env parity
DONE      P0 acceptance measured on a free machine (see §4.1)
DONE P1.1 agents/*.json schema, GGUF-derived metadata, dual-read loader (+6 tests)
DONE P1.2/1.4 process identity = group key; sampling/template applied per request (+3 tests)
DONE P1.3a additive agent routes live; existing API untouched (25 integration tests)
DONE P1.1b 34 deprecated configs deleted (model/mmproj path gone): 129 -> 95 files, 0 unusable
DONE P1.1c 95 configs migrated to the nested schema; legacy reader still supported
DONE      docs: new README, crate/module rustdoc, docs/unreviewed-areas.md
DONE      P1.1b 34 deprecated configs deleted · P1.1c 95 configs migrated to the nested schema
DONE      design: docs/kv-cache-profiles.md (complete, implementation not started)
DONE P1.4  phase 1 complete: 1.1 profile table · 1.2 Profile threaded through ensure_*
          · 1.3a /agent removed · 1.3b /api/{n_parallel} removed · 1.4 per-profile routes
          `/{profile}/chat/…` + `/{profile}/api/v1/…` live · 1.5 unmatched paths logged
          (24 lib + 30 integration tests; no KV code yet)
DONE P2.1  the 5 KV flags/env parsed + validated, effective policy logged once, and
          `--kv-cache-profiles` gates the `/{profile}/…` routes (defined-but-disabled → 404, D28).
          The heavy `sd-cli` render test is now `#[ignore]`d (D29)
DONE P2.2  the cache directory is created + canonicalised, `flock(.lock)` is held for the life of
          the process, and the filesystem under it is reported (type, size, free, usage %, tmpfs /
          overlay warning, fs-bound budget). A directory this run cannot use warns and switches
          persistence off **for that run** (D30) — the gateway serves anyway. Report line, budget
          line, contention, tmpfs warning **and** the live `404` for a disabled profile measured
          from real processes (design §11). Was inert: no sweep (came in 2.3), no `--slot-save-path`
          (2.4), nothing saved or restored (phase 3).
          Green: 51 lib (+1 ignored) + 10 bin + 31 integration
DONE P2.3  the startup sweep is live and complete: the manifest type (§8), the fnv1a64 config key
          (§6) and the `<stem>__<key>.slot` naming (§7) landed together with the full §12 rule
          table — manifest missing/unparseable/unknown-format, foreign llama_build, model file gone
          or changed in size/mtime, config_key inconsistent (with its own fields or its file name),
          effective age `max(blob mtime, last_used_at)` over `--kv-cache-max-age-days`, and
          manifests without a blob. It runs under the store lock, before the first spawn; the
          current build is read from the llama-server binary itself (`--version`), and an
          unreadable build skips that one rule instead of clearing the store (D31, D32). Measured
          from real processes: all six deletion reasons logged live, valid entries survived, the
          unknown-build run kept everything. Green: 70 lib (+1 ignored) + 11 bin + 31 integration
DONE P2.4  the spawned LLM backend gets the store's canonical directory as `--slot-save-path`
          (`LlamaCppBackend.slot_save_path`, `inference-backends`); the embeddings backend gets
          none. The orphan reaping + port wait moved into `main` above the store open and the
          sweep (D33, review F2). Argument construction unit-tested; the live spawn-line is
          deferred to the operator (headroom below the 40 GiB band).
          Green: 72 lib (+1 ignored) + 11 bin + 31 integration
DONE P2.5  `kvslotclient` — `GET /slots` and `POST /slots/{id_slot}?action=save|restore` against
          the wire shape verified in the installed llama.cpp source (D35: the design's
          `?id_slot=` shorthand and "n_past" are corrected to the real path param and
          `n_prompt_tokens`); no wall-clock timeouts (D20). Built and unit-tested against a local
          stub server; not wired into a service yet — that is phase 3. **Phase 2 is complete:**
          the directory is created, locked, swept, the LLM backend can save, and the client can
          ask it to — nothing triggers a save/restore yet.
          Green: 76 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.1  the KV identity state in `DefaultModelsService` (design §9, §13): `current_profile`
          (the profile whose context the running slot holds), `last_known_cfg` (the configuration
          of a backend the process state no longer carries — set when a model switch is about to
          stop the running backend, cleared once the requested configuration is served again) and
          the per-`(profile, config key)` dirty flags (set when a chat request is forwarded to the
          slot; cleared on a successful save — that is 3.2). `config_key_of(&LlamaCppConfigArgs)`
          is the §6 key of a resolved configuration. **State only** — nothing saves or restores
          yet; 3.2 is the first caller of the 2.5 slot client and implements the §9 case table.
          Green: 83 lib (+1 ignored) + 11 bin + 31 integration
DONE      P3.1 reviewed (deep review of `11290d7`): state transitions re-derived against design
          §9/§13 and re-verified — no defect. Review F1 ("dirty key hashed before the wait")
          **rejected**: `wait_until_served` succeeds only on group-key equality and every config-key
          input is a group-key input, so the pre-wait key is the served key (unreviewed-areas §20e).
          F2/F4 became §20a/§20c rewrites + 2 pinning tests; the review's two blind spots became
          the two OPEN lines below.
          Green: 85 lib (+1 ignored) + 11 bin + 31 integration, clippy 0 new, rustfmt clean
DONE P3.2a  canonical model path (D41): `load_agents` (`staticmodelconfig`) `fs::canonicalize`s
          `model.model_path` once per agent, after the existing `is_file()` check — the config
          key, the blob file name and the manifest all inherit the canonical string, satisfying
          §6/§8 as written (unreviewed-areas §20f). Measured 2026-10-29: every agent JSON
          carries an absolute `/model_data/...` path and `/model_data` is a real directory, so
          configured == canonical for the whole tree today — canonicalization changes no keys.
          Green: 97 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.2b  the activation lock (D40): one `tokio::sync::Mutex` in `DefaultModelsService` for
          the single LLM slot — switch detection, `wait_until_served` and the KV-state update
          run under it, so concurrent requests for different models serialize on the one slot
          (latest-wins). `wait_until_served` gained the two D40 exits: the state is `Running`
          a *different* configuration (re-targeted — it bails, no fight), and the client's
          request was cancelled (a new `RequestCancel` port parameter, threaded from the axum
          handlers; no deadline, D20). axum 0.8.x exposes no observable client cancellation
          (no `cx.is_cancelled()`; the body stream is consumed before the wait) — the HTTP
          layer passes the never-firing signal and the disconnect exit is wired at the port
          level, unit-tested (unreviewed-areas §20h).
          Green: 100 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.2c  `save_kv` / `restore_kv` on `DefaultModelsService` against the 2.5 slot client
          (unwired — the §9 case table that calls them is 3.2d): no-op branches (persistence
          off, no profile, clean slot, below `min_tokens`, `GET /slots` unavailable, no
          blob), a successful save clears the dirty flag, a failed save keeps it, a failed
          restore proceeds empty. 10 tests against a controllable stub slot server.
          Green: 109 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.2d  the §9 case table in `ensure_requested_languagemodel_is_served`, under the 3.2b
          activation lock: a matching configuration does `save_kv(current_profile, cfg)` →
          `restore_kv(profile, cfg)` **without a restart** (a profile-only switch is a save +
          restore, never a reload); a switch does `save_kv(current_profile, last_known_cfg)`
          **before** the stop → `wait_until_served` → `restore_kv(profile, wanted)` →
          `current_profile = Some(profile)`. 7 new tests cover the table (mock controller +
          stub slot server).
          Green: 117 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.2e  phase-3 closeout: gates green 2026-10-30 (117 lib +1 ignored / 11 bin / 31
          integration) and the manual swift15 scenario (design §17) **verified live
          2026-10-31** — profile-only switch `default` → `slot-2` saved `p0__<key>.slot`
          (2146 tokens) with no backend restart, the switch back saved `p2__<key>.slot`
          (2110 tokens) and restored `p0__<key>.slot` (2146 tokens), the prompt-eval
          skipped the restored prefix (135 of a 2312-token prompt), both blobs on disk,
          one `spawning backend` in the whole run (unreviewed-areas §19c; capture
          `logs/kvprobe-32e.jsonl` + `logs/gateway-32e-20261031T221104Z.log`). The same
          commit fixed the stale startup line ("not implemented yet (phase 3)" →
          "KV-cache save/restore is live (P3.2)").
          Green: 117 lib (+1 ignored) + 11 bin + 31 integration
DONE      P3.2 reviewed (deep review of 3.2a-e, 2026-11-03): the four focus areas re-derived
          and re-verified — **no defect**. (1) The activation lock serializes the whole
          activation block, the 500 ms start re-issue is idempotent for an equal config
          (`managed-process`: `Running`/`Starting`/`Stopping(_, Some(cfg)) == config` → no-op),
          and the D40 re-target exit cannot fire through this service (nothing mutates the
          process state outside the lock) — defensive, and correct if it ever did. (2) The
          dirty flag is cleared by exactly one write — a successful save **and** a successful
          manifest write; no other path touches it, a failed save keeps it. (3) The §15
          `min_tokens` gate (policy, inside `save_kv`) and the C1b observation (diagnostic,
          outside the lock) are independent — neither gates the other. (4) The live-verification
          gap (a model switch, the failed save/restore branches) is a coverage note, not a
          defect: the branches are unit-tested against the controllable stub and the wire was
          verified in 2.5. One minor race noted and accepted: the C1b observation runs outside
          the lock, so concurrent same-profile requests can leave `last_n_prompt_tokens` one
          observation stale — diagnostic only, self-correcting, no action (§24c). Lock ordering
          checked: `activation_lock` (tokio) always encloses `kv_state` (std), never the
          reverse — no deadlock path. Report `archive/DEEP-REVIEW-P3-3.2.md` (no code changed;
          gates unchanged at 145 lib +1 ignored / 11 bin / 32 integration).
DONE P3.3a  the §8 manifest write in `save_kv` (3.3, first of a/b/c). After a successful
          `POST /slots/0?action=save`: the previous sidecar is deleted, the model file is
          stat'd, and the fresh `KvCacheManifest` (`KvCacheManifest::for_save` — build
          identity, config key, profile url name, model path/size/mtime, the §6 fields,
          `n_tokens`, `saved_at` = `last_used_at`) is written to `<sidecar>.tmp` then
          `rename`d into place (atomic — `kv_cache_store::write_manifest_atomic` /
          `remove_manifest_if_present`). A save that cannot be described by a manifest
          (this run has no known build identity, the model file cannot be stat'd, or the
          write fails) is left manifest-less on purpose — the sweep deletes it at the next
          start — and keeps the dirty flag set so a later save can replace it; a failed
          save keeps the previous sidecar exactly as it was (the 3.2c failure semantics
          survive). The build identity is asked of the binary once in `main` (the same
          call the sweep already made) and shared: `KvCacheStartup.current_build` →
          `DefaultModelsService` (new `create_service` parameter). 9 new tests (5 service
          tests against the stub slot server + a real temp store dir, 3 for the store
          helpers, 1 for `for_save`).
          Green: 126 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.3b  the §8/§9 manifest validation in `restore_kv` (3.3, second of a/b/c). A
          present blob is now restored only when its sidecar passes
          `kv_cache_store::check_manifest_for_restore` — present, parseable,
          current-format, `llama_build` matching this run's build, model file
          present with the saved size and mtime, the manifest's fields hashing to
          its own `config_key` (the sweep's rule 4 at restore time), and that key
          matching `config_key_of(cfg)`. Outcomes: `Restorable(manifest)` →
          `POST …?action=restore`, and only on success is `last_used_at` refreshed
          and the sidecar rewritten via the 3.3a `.tmp` + `rename` helper (a failed
          restore is not a use, §13); `Rejected(reason)` → log, `delete_blob_and_
          manifest`, proceed empty (design §9); `UnverifiableBuild` → skip the
          restore and delete **nothing** (the sweep's rule 2 skips the same way).
          7 new tests (valid → restore + `last_used_at` refreshed on disk; missing
          manifest, corrupt manifest, foreign build, changed model size/mtime,
          config-key mismatch → both files deleted, no POST; unknown build → no
          restore, nothing deleted). The 3.2c/3.2d tests that planted manifest-less
          blobs for a restore now plant valid sidecars (`plant_valid_entry`); the
          shared temp model file is created once per process (an mtime bump from a
          sibling test was flaking the new checks). 2 new store helpers
          (`ManifestCheck`, `check_manifest_for_restore`, `delete_blob_and_manifest`).
          Green: 133 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.3  closeout: the §8 write protocol (3.3a) and the §8/§9 restore-time validation
          (3.3b) are both live. The unknown-build case is fail-closed in both directions
          (write skipped / restore skipped-without-deleting — unreviewed-areas §23a); the
          3.2e manifest-less blobs on disk sweep as expected (§23b); `last_used_at` is
          refreshed only by a successful restore (§23c). 16 new tests over 3.3a+b; the
          3.2c/3.2d tests that planted manifest-less blobs now plant valid sidecars.
          Green: 133 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.4  budget eviction live (2026-11-02): `save_kv` skips the save with a warning when a
          fresh `statfs` of the store directory leaves under 1 GiB free after the reserve
          (`pre_save_space_ok`), and after a successful save + manifest `enforce_budget`
          deletes the oldest entries by `last_used_at` (blob-mtime fallback) — never the
          file just written — until the directory total is within `effective_budget_gib`
          of that fresh statfs; re-scan after every deletion, so a delete race converges.
          7 new tests (5 store + 2 service). Live closeout probe (spare ports, build-rocm
          `b12033-785322d17`, `--kv-cache-max-gb 1`): sweep deleted the two manifest-less
          3.2e blobs (9.5 GiB), a switch saved `p0` (776.3 MiB) within budget, the switch
          back saved `p2` (935.4 MiB) and evicted `p0` — log + summary lines as designed
          (unreviewed-areas §24a). 24b: pre-existing flake found (stub slot server can
          miss an early POST; verified on the pristine tree, not fixed). Green:
          140 lib (+1 ignored) + 11 bin + 31 integration
DONE P3.5  `/stop` saves the current context before stopping (2026-11-02): the `/stop`
          short-circuit calls `save_current_before_stop()` (new `ModelsServiceInPort`
          method on `DefaultModelsService`, under the 3.2b activation lock) *before*
          stopping both managers — a `Running`/`Starting` configuration is saved as
          `save_kv(current_profile, cfg)`, inheriting the 3.2c no-op branches
          (persistence off, no profile, clean slot, below `min_tokens`); a failed save
          logs and the stop proceeds (design §14). D42 pinned, not implemented: the
          handler already stopped both backends; the new integration test asserts the
          order `save → stop → stop` with the mock controllers. 6 new tests (5 service
          + 1 integration). Green: 145 lib (+1 ignored) + 11 bin + 32 integration
DONE      P3.3 reviewed (deep review of 3.3a-c, 2026-11-04, tip `1e1b5a8`): **one defect.**
          The **restore** side is upheld — `check_manifest_for_restore`'s reject reasons were
          mapped rule by rule onto §12 and **agree** with the sweep's rules 1/2/4 (the
          "manifest key ≠ the configuration being restored" row through rule 4's file-name half,
          because `restore_kv` names the blob with `config_key_of(cfg)`), with one documented
          conditional (D32's rule-2 skip) and one deliberate exemption (no age check at restore —
          §12 runs before the first spawn, so uptime > `max-age-days` softens the age rule);
          `UnverifiableBuild` deletes nothing; the `last_used_at` refresh is successful-restore-
          only, rewrites the checked manifest (every identity field survives), and is what 3.4's
          LRU keys off (§23c upheld). The **write** side is not: §8's step 1 (delete the sidecar
          *before* the save) was implemented after the save, and llama.cpp gives that reordering no
          protection — `llama_context::state_seq_save_file` opens the destination `"wb"` and the
          server then makes two `ios::app` appendices, so an interrupted save leaves a partial blob
          under the previous, valid-looking manifest, invisible to both gates (§12 reads the
          manifest and the model file, never the blob; the manifest carries no blob length or
          digest). F1. F2 is the same pair under an unknown build, where §23a's save-side argument
          ("skips the manifest → manifest-less → rule 1") holds only for a fresh entry, since the
          build check precedes the sidecar removal — a re-save leaves a sidecar vouching for a build
          this run never observed. Severity bounded by upstream: a short read throws
          (`llama_file::read_raw`), is caught, answers an HTTP error, and `restore_kv` proceeds
          empty — an un-restorable zombie entry, not corrupt KV. Fix + the §15/log rewording = step
          3.6 (operator decision). Also corrected: the `GGML_ASSERT`-compiled-out premise of D11/
          D26/§8 (§25c), and a 3.4 ordering note (§25d). Report `archive/DEEP-REVIEW-P3-3.3.md`;
          no code changed by the review. Green before and after: 126 + 9 + 10 lib (+1 ignored) +
          11 bin + 32 integration
DONE P3.6  the §25a fix from the P3.3 deep review (2026-11-04; operator decision: both closes
          plus the save-time check): §8's step order is restored — `save_kv` removes the
          previous sidecar **before** the save `POST` (a failed removal aborts the save), so an
          interrupted save leaves a manifest-less blob (sweep rule 1), never a partial blob under
          the previous sidecar; the manifest gains `n_blob_bytes` (`Option<u64>`,
          `#[serde(default)]` — no format bump, `None` = written before the check existed),
          populated from the save response's `n_bytes` (= `file.tell()` of the main payload plus
          the two appendix writes, i.e. the final file size), compared against
          `metadata(blob).len()` in `evaluate_blob` **and** `check_manifest_for_restore`, and
          verified against a fresh stat **before** the manifest is written (design §8 step 3's
          "stat the blob", which the code now actually does). F2 is closed by the same move (the
          sidecar now goes before the unknown-build check). The two false claims went with it:
          §15's "save fails → keep the old file state" and `save_kv`'s failure log line. 7 new
          tests (the short-blob-under-an-honest-manifest state no test covered, at all three
          levels; failed-save-leaves-no-manifest; unknown-build and gone-model re-saves over an
          existing entry; save-with-length-mismatch). Also corrected in the same commit: §25a's
          "only the last pass's failure is reported" (all three passes send errors,
          `server-context.cpp:3247-3261`) and its severity classification (a truncated
          *appendix* is ignored on restore — `load_slot_checkpoints` returns 0 — the zombie
          class is main-payload truncation). Green: 130 gw-server lib (+1 ignored) + 11 bin
          + 32 integration
DONE P3.6  **reviewed** (deep review of `97dc977`, 2026-11-05, tip `6168018`): **no defect.**
          All four planned focus areas upheld: the delete-failure abort is correct and placed
          after every skip gate (a save skipped for min-tokens / free-space / an unavailable
          slot table never removes the sidecar; a failed removal returns before the `POST`,
          pair kept, dirty flag kept — its arm is untested, environment-dependent, §26a);
          the `None` length semantics are as designed (`for_save` always writes `Some`, no
          format bump, cross-version readable both ways) with one stated blind spot (a
          pre-3.6 zombie pair — short blob + `None` sidecar — is cleaned only by rule 5;
          none known on disk, and it can never be restored, §26b); the new length reason
          agrees in **both** gates, placed before the build-unknown branch in both (a
          byte-level fact, build-independent — §25b updated), with one noted asymmetry
          (stat-failure: restore `Rejected`s and deletes, the sweep aborts and defers —
          §26c); and the durability note holds (no directory fsync after unlink/rename;
          every power-loss state of the pair is honest, caught by B, or caught at load time
          by upstream's magic/content checks — the one successfully-restoring interleaving
          misses only auxiliary appendices, which upstream tolerates, §26d). Report
          `archive/DEEP-REVIEW-P3-3.6.md`; no code changed by the review. Green before and
          after: 149 lib (+1 ignored) + 13 bin + 32 integration
DONE P4.1  the graceful-shutdown save hook (2026-11-05, design §14): a SIGTERM/SIGINT
          handler on the tokio runtime saves the current profile via the 3.5
          `save_current_before_stop()` (best-effort — a failed save logs inside `save_kv`
          and the shutdown proceeds; a save that is still running finishes, D20) and then
          stops **both** backends (idempotent — a signal that follows a `/stop` is a no-op
          save over stopped backends), before the server drains in-flight requests
          (`axum_server::Handle::graceful_shutdown(None)`) — a manual kill no longer
          silently drops the current context, and a signal-killed gateway no longer
          orphans `llama-server` children (D21). `kill -9` leaves no time for a save:
          documented, not fixed. `create_app` now returns the `ApplicationConfig` with
          the router so `main` reaches the services. 2 new bin tests (the
          `save → stop → stop` order; both stops after a no-op save). Live-verified
          2026-11-05 on a model-less probe gateway (spare ports 11435/11999/11998):
          SIGTERM and SIGINT each log the hook line and exit cleanly, no orphans.
          Green: 130 gw-server lib (+1 ignored) + 13 bin + 32 integration
DONE P4.2  the docs/README/unreviewed-areas final pass (2026-11-05, the last step of phase 4):
          the README's gate counts and known-gap list brought current (persistence live,
          the 4.1 shutdown behaviour, the stream-key item left open on purpose), the
          PLAN status block and the design doc's phase status (phases 1-4 complete),
          `unreviewed-areas.md` updated where phase 4 closed a finding (§1c graceful
          shutdown, §16b's phase-4 deferral, the §24b flake re-measured at 4.1), and
          `AGENTS.md` §5's "what remains" line. No code changed.
          Green: 149 lib (+1 ignored) (130 gw-server + 9 + 10) + 13 bin + 32 integration
DECIDED P5  **the chat route and the tracked chat model** (operator, 2026-11-09): the bare host is
          the CHAT route (`/chat`, `/api/v1/…`), `/slot-n/api/v1/…` are the API routes, and the model
          the chat converses with is **tracked on the server** instead of derived from the running
          process. D43-D50; design amendment docs/kv-cache-profiles.md §21; implementation plan
          P5 plan (closed 2026-11-16, archived as `agentic-state/archive/P5-CHAT-MODEL-ROUTE-CONTRACT.md`). **No code changed yet** — this is the
          decision record, the §3.1 contract marks what it changes, and P5.0 (does a model switch
          preserve KV across a restart?) is the precondition probe that runs first.
          Why: `post_chat_completions_impl` resolves the model as `/model` > payload `model` >
          **the running process's alias** > `DEFAULT_LLM`, so a request naming no model runs on
          the last thing that loaded one — and that one value also picks the agent's request defaults
          (`chat_template_kwargs`, sampling) and the `(profile, config key)` the dirty flag is
          recorded under. Unreviewed-areas §27a.
DONE P5.1a  the redirect half of the route contract (D49): `/chat` and `/{profile}/chat` answer
          **307** instead of axum's `Redirect::permanent` = **308**; the two tests that pinned
          `PERMANENT_REDIRECT` now pin `TEMPORARY_REDIRECT`, and the `/chat` one is renamed
          `chat_redirects_to_slash_with_307_not_a_cached_permanent`. Green: 32 integration, 13 bin,
          workspace `--lib`, `cargo check`. Nothing else of P5 is implemented.
DONE P5.0  **the precondition probe, measured PASS** (2026-11-11, no code changed): `save p0 (A)` → stop A →
          serve B on the same profile → stop B → reload A → `restore` — the blob comes back and the next
          prompt re-prefills **24 of 710 tokens** (96.6 % of the prefix skipped; 3.2e's profile-only run
          saw 135 of 2312). Probe gateway on spare backend ports 11999/11998, same llama.cpp build as the
          box serves (`b12242-3b4d6ab3f`), two 12-13 GB models at `-small` ctx, private store,
          `min-tokens 512`; 133 s end to end as a bounded job (`AGENTS.md` §1 D). P5's premise — paying a
          switch to keep a prefix — holds, so P5.2 may be built. Four side-findings, none of them a
          defect claim: the C1b "prefix shrank … -> 0" WARN fires on every restore-across-a-restart and is
          a false alarm (§24c seen live); the 4.1 shutdown save cannot run when the signal reaches the
          whole process group; a config whose process aborts still counts as one of the "99 usable"
          agents and costs ~90 s of D20 retries per request; `usage.timings` no longer arrives through the
          gateway, so re-prefill counts come from the log, not the response — all in
          `docs/unreviewed-areas.md` §28/§27e.
DONE P5.1b the routing half of the contract (D43, D46), 2026-11-12: `Profile::has_url_segment()` (then
          `is_routable()`) says entry 0
          (the chat profile) has no URL, so `/default/…` is a plain 404 while `from_url_segment("default")`
          still resolves it; the explicit `/api/v2/{*path}` 404 route is deleted so a wrong version 404s
          **by absence** through the root fallback (and is logged); `/{profile}/chat`, `/{profile}/chat/`
          and `/{profile}/chat/{*path}` plus their three handlers are gone — one UI document, at `/chat/`;
          and the three 404 classes log distinctly while the client still gets the same bare 404 with
          nothing echoed (D13). The flag keeps counting **table entries** — `--kv-cache-profiles 3` enables
          `default`+`slot-1`+`slot-2` and **routes** two — now worded the same way in `profile.rs`,
          `model.rs`, the startup line (`profiles=3 table entries, routed: slot-1, slot-2`) and README
          (U9, four places). Gates: `cargo check` clean · workspace `--lib` green · 13 bin · **31**
          integration (two tests pinned routes this step deletes — the `/default/api/v1/models` → `200`
          assertions moved to the 404 side in all three tests that had them, beyond the two U7 named;
          one new test pins the removed shapes and the class-2/class-3 log lines).
NEXT      **P5.2** — the tracked chat model (D44/D45): `KvSlotState.chat_model_alias`, the two port methods
          (`ensure_chat_model_is_served` / `ensure_api_model_is_served`, so an API route structurally cannot
          write the chat entry), the chat/API split of `post_chat_completions_impl`, the
          `payload["model"] = served` rewrite, and `get_running_languagemodel_alias()` off the request path.
          P5.0 proved its precondition (§28). **P6.1** (D51, the SD pool borrow) stays independent of it and
          fixes live data loss — but it needs one operator decision first: the D40 guard cannot span the
          render, because `process_prompt` returns `Sse::new(stream)` and the `sd-cli` child is driven by the
          response body afterwards (unreviewed-areas §29b/§29d). Phase 4 stays complete and its planned
          reviews stay closed (3.1/3.2/3.3/3.6); nothing from them is re-opened by P5.
DECIDED P6  **SD borrows the pool** (D51, 2026-11-11): save → stop LLM **and embeddings** → render →
          *lazy* restore, all of it under the D40 activation lock, on the chat path. **Live data loss today**
          (KV-LOSS-FINDINGS C3, `docs/unreviewed-areas.md` §29): an SD request stops the LLM and writes no
          blob. P6.1 — the save + the honest state + the embeddings stop + the lock — is independent of P5.2
          and may be taken first. Plan: `agentic-state/SD_POOL_BORROW_TASK.md`
CLOSED    **P3.4 is deep-reviewed (2026-11-16)** — verdicts upheld, one catalogue defect found
          (`--cache-ram -1` on 24 gemma configs bypasses P3.4's 4096 default and puts up to one
          context of KV state into host RAM outside the guard's accounting):
          `docs/unreviewed-areas.md` §37. **Fixed the same day**: the 24 files are `cache-ram: 4096`
          (the decided machine default; the four 104 GiB-class flash-next configs stay at 2048).
OPEN      §25d already carries an
          ordering note for it (the budget pass runs before the activation's restore, so at a
          tight budget it can evict the blob about to be restored) — queue it if the operator
          wants one
OPEN      stream-key isolation — no gateway registry exists; phase 4 closed without touching
          it (an open decision — ask before fixing, AGENTS.md §5); the evidence is in
          docs/unreviewed-areas.md §16b. **Still not to be fixed unilaterally (2026-11-13):** the
          registry has to answer "which SSE streams believe they own the one slot" *across* the
          `/chat/…` and `/{profile}/api/v1/…` route classes, and every shape I could defend
          (per-slot holder, per-request key, per-conversation id) changes a client-visible contract
          (D40/D44/D45). **Decided 2026-11-16 (D72): the profile.** Not built — the registry is a
          separate step, and nothing in the request path changes until it is.
CLOSED    group-key canonicity (KV-LOSS-FINDINGS C6) — **fixed 2026-11-13, D56.** The key is now the
          canonical form of the executed argv: `cache_ram`/`fit` are canonicalised (equal argv ⇒ equal
          key), and the seven sampling flags are no longer baked into the spawn at all (they are
          per-request by design, and the gateway injects them at the single `apply_request_defaults`
          call site). Test: `inference-backends` `equivalent_spawns_are_one_group` +
          `per_request_fields_do_not_reach_the_process_argv` + the widened
          `equal_group_keys_give_equal_argv_modulo_alias_and_key` (no more "known gap" list).
          Also closed in the same pass: the `kv_state_tests` **parallel flake** — root cause was
          `temp_model_file()`'s check-then-write on a path every test shares (a sibling's manifest
          check reads len+mtime), reproduced 4/6 parallel runs, 0/10 after making it a locked
          once-per-process creation.
DROPPED   /agent/{agent}/… and /api/{n_parallel}/… — superseded by the profile paths (D23)
```

---

## 1. Points of interest (scope filter)

Only work that serves one of these four belongs in this plan:

| # | Goal | |
| --- | --- | --- |
| G1 | Agents with an arbitrary but **fixed** config (weights, ctx, sampling), each with its own KV context; N configurable (4 → 15+), never hard-coded | feature |
| G2 | Stop reloading the model for things that are per-request (thinking, sampling, ctx variant) | time |
| G3 | Make long-prompt work cheaper (12 k prefill ≈ 58 s today; 100 k ≈ 11–14 min) | speed |
| G4 | Remove the memory cliff (11.7 GiB available, 26.8 GiB pinned by `mlock`) | stability |
| G5 | **Both backends first-class** — every behaviour correct and measured on Vulkan *and* ROCm | switching |

Everything else is out — see §9.

Constraints: single user, one request at a time, one resident model, single-operator machine
(started and read by the owner only). Production runs from a **different checkout**
(`/data0/dev/rust/mai-server`), so nothing is applied without an explicit restart.
`--rocm` / `--vulkan` is a startup flag the operator flips **frequently**, so neither path is
allowed to rot: both must stay correct, and the numbers must exist for both.

**The existing HTTP API is frozen.** The chat UI depends on it: `/chat/v1/…`,
`/api/{n_parallel}/v1/…`, the `/model` and `/stop` prompt commands, the ctx-suffixed aliases
(`…-max`) and the current `/v1/models` payload must keep working unchanged. Agents are an
**additional** surface, never a replacement (D17). Removing or renaming any of those is out of
scope for this plan.

Baseline, captured read-only from the live process:

```
PP 254 t/s @2k · 212 @6k · 209 @12k (≈157 t/s effective on a 17k prompt)
TG 20–22 t/s · load 57 s · n_slots 1 · n_ctx_slot 262144
MemAvailable 11.7 GiB · GTT 67.8/115 GiB · VmLck 26.8 GiB · swap 0
ROCm (operator-reported, not measured in this audit): prefill 1.2–1.5× Vulkan, decode far slower
Both build dirs: build 11829 / commit 184f65360 · ROCm lib offload arch: gfx1151 only
```

---

## 2. Decision log

| # | Decision | Why |
| --- | --- | --- |
| D1 | **Agent → Group → Slot**; groups *derived* by hashing identity+runtime | weights and `ctx-size` are construction-time → different ones cannot share a process |
| D2 | **`ctx-size` belongs to the group**, not the agent | a "32 k quick" + "256 k deep" agent on one model would otherwise be 2 groups = 57 s reload per alternation |
| D3 | Sampling/template params leave the process identity, become payload defaults | already per-request in the API and already forwarded verbatim |
| D4 | Slots are **RAM**, agents are **disk**; never size slots by agent count | 15 × 256 k would be ~50 GiB KV; `S = 1` for the 90 GB class, `S = 2` ≤ 60 GiB |
| D5 | Only one group resident → RAM = **max over groups** | makes 15+ agents affordable on 124.9 GiB |
| D6 | **`mlock` is the default** (D6 revised after measurement) | `mmap` does free ~30 GiB of pinned host memory on Vulkan, but on the **ROCm** path it hangs inside `load_tensors` for the 93.7 GB model (>120 s, no progress, memory not exhausted) while `mlock` loads it in 73 s. Decode is identical either way. `mmap` remains opt-in per agent, documented as experimental for very large models |
| D7 | `-ngl` stays explicit, `--fit off` written out | `--fit` aborts when `-ngl` is set, so it is dormant today; activating it could *reduce* offload |
| D8 | **Both backends first-class.** Backend is a *process*-level property, flipped by `--rocm`/`--vulkan` | operator uses both; ROCm PP is 1.2–1.5× faster, Vulkan TG far faster → the better choice depends on prompt/output ratio |
| D9 | No extra slots / `--kv-unified` for *concurrency* | single-user requirement |
| D10 | KV persistence `min-tokens` = 2048 | blobs hold only used tokens: 2 k ≈ 26–66 MiB, already saves ~10 s |
| D11 | Gateway-side **manifest** per KV blob | restore validates only magic+version — the blob carries no model/ctx/KV/build identity at all (`state_write_data`'s own TODO). *(Premise corrected 2026-11-04, unreviewed-areas §25c: the "`GGML_ASSERT` is compiled out in Release → silent corruption" half is wrong on b12098 — `GGML_ASSERT` aborts unconditionally, and a wrong-but-complete blob usually fails as a caught `std::runtime_error` → an error, not corrupt KV. The decision stands: upstream still cannot refuse a blob from the wrong weights/ctx/build, which is exactly what the manifest is for.)* |
| D12 | Delete the `-cq8` alias family | a 93 GB reload to save 1.7 GiB of KV on hybrid models |
| D13 | **No credential/log hardening** | single-operator machine: the key in argv and in your own logs is accepted as-is |
| D14 | Scope filter (§1) governs; side findings stay in the audit doc, not in this plan | keeps the rework small and reviewable |
| D15 | Group hash **excludes** the backend; the process key includes it; **KV blobs are backend-neutral** | flipping the backend then costs a reload but keeps every agent's context; the blob records the backend as advisory metadata only |
| D16 | Both build dirs must come from the same commit | aligned today (`11829 / 184f65360`); the manifest's `llama-build` check must never pass across drifted binaries |
| D17 | ~~The existing HTTP API is frozen; agents are additive~~ **superseded by D23** | the operator accepted the URL change: the profile moves into the path, `/api/{n_parallel}/…` and `/agent/…` disappear. `/chat`, `/api/v1/…`, `/model`, `/stop`, the ctx-suffixed aliases and the `/v1/models` payload stay |
| D18 | Agents share the **single** language-model controller | invariant: at most one LLM process. An agent request stops the running model exactly like a model switch does today |
| D23 | **A profile is a persisted KV identity carried in the URL path** (`/{profile}/chat/…`, `/{profile}/api/v1/…`); stateless paths mean `default` | the operator's model: one instance, model still chosen by alias, the *only* new information is which KV cache to save to / restore from |
| D24 | **Profiles never affect the process identity**; a profile change with an unchanged model is an in-process `save` + `restore` via `POST /slots`, not a restart | llama.cpp can swap a slot's KV at runtime, so switching agent context must not cost a 60 s model load |
| D25 | **One blob per (profile, config)**, file name `<stem>__<fnv1a(config)>.slot`; filename never contains URL input | returning to an earlier model restores its context; a changed ctx/KV type is a different KV shape and must not share a file |
| D26 | **Manifest is the only compatibility gate**; manifest-first write protocol; mismatch → delete, never restore | upstream validates only magic+version and nothing else about identity (same correction as D11 — the `GGML_ASSERT` clause was wrong; the manifest remains the only gate, and its job is to not make the request at all). **Its "manifest-first" half is what step 3.6 has to restore** — the write order implemented in 3.3a leaves an interrupted save described by the previous sidecar (unreviewed-areas §25a) |
| D27 | **Bounded disk**: 64 GiB budget, LRU by last use, 6-day age sweep from *last use*, min 2048 tokens, dirty-flag skip, `flock` against a second instance | caches are large (up to ~16 GiB at full context) and experiments must not accumulate forever; see docs/kv-cache-profiles.md §12-13 |
| D19 | **The ctx suffix in the alias is the transport for the context size** — kept, not removed | that is what the alias is for: `…-max`, `…-32768`, bare name. The agent's `runtime.ctx-size` is the *upper bound*; a suffix may ask for less, never more, and a bare name means the configured maximum. Reload on a ctx change is inherent (KV is allocated at process start) |
| D21 | **Reap orphaned backends at startup + refuse a busy port explicitly** | `kill_on_drop` never runs on `SIGTERM`, so a stopped gateway leaves `llama-server` children holding ports and GTT. Orphans are re-parented to `systemd --user`, not PID 1 |
| D22 | **Decode speed is reported together with its sampling** | MTP draft acceptance depends on the sampler: 0.60 at `temp 0.0` vs 0.44 at `1.0` (22.2 vs 18.7 t/s) |
| D20 | **No wall-clock timeouts on model loading.** Removed the 3-minute waits (4 sites) and the 60 s embedding wait | a 93.7 GB load legitimately exceeds 3 min. The wait now ends only on success, on an unresolvable name, or after 4 consecutive backend deaths for the same target; progress is logged every 10 s |
| D28 | **A defined but disabled profile is a `404` at route time** — it is not routed and then silently excluded from persistence. `--kv-cache-profiles` is the one gate for both the URL surface and the set of profiles KV persistence may write (P2.1) | "routes fine, keeps its context, never persists it, nothing says so" is the failure mode to avoid; enabling is one flag (`docs/kv-cache-profiles.md` §4-5, unreviewed-areas §16c). Cost: `slot-3` goes from 200 to 404 at the default of 3 |
| D29 | **Verification stays in the session that made the change, run under a systemd cgroup cap** (`MemoryHigh=1500M MemoryMax=2500M Nice=19`); the one heavy test in the workspace (`run_krea2_job_works`, which execs the real `sd-cli` and renders an image) is `#[ignore]`d | compiling next to the resident 93.7 GB model OOM-killed it twice — the ignored test was visible in the OOM dump. The cap makes a runaway *build* the victim instead of the model, so the normal loop survives: measured green with the model resident |
| D30 | **An unusable KV-cache directory disables persistence for that run and never stops the gateway** — lock held by another process, path not creatable, `statfs` failing: one `warn` with the path and the reason, the policy line marks the location `off for this run`, and everything else behaves like `none`. The `flock` is held by the value that opened it, for the whole lifetime of the process (P2.2) | serving a model does not depend on the cache (invariant 4), and a probe instance must be startable while the real gateway runs — refusing to boot would mean an operator cannot look at a second UI. Losing persistence is a visible, survivable state; a gateway that will not start is not. Measured: a second instance on the same directory logged the reason and served requests (docs/kv-cache-profiles.md §11) |
| D31 | **The manifest type, the config key and the file naming land together with the 2.3 sweep, which implements the complete §12 rule table** — not the manifest-free subset (age, orphan blob, blob without manifest) the phase plan left open | six of the eight rules are *about* manifest fields, so a subset sweep would be throwaway code; rule 1 ("manifest missing → delete blob") is what makes the §8 crash protocol work at all; and nothing writes blobs before 2.4/3.3, so an enabled full-rule sweep only ever touches files planted by something else — exactly the files §12 wants gone (P2.3) |
| D32 | **The current llama.cpp build identity comes from the binary that will be spawned** — `llama-server --version`, parsed to `b<build>-<commit>` (`llama_build_info()` form) — and an unreadable build **skips the `llama_build` sweep rule with a warning**, it never mass-deletes (P2.3) | measured on this machine: one checkout held git HEAD `184f65360`, a stamped `build/common/build-info.cpp` of 11783/339f3242c, and a binary reporting 10087/1f66c3ce1 — the source tree and the CMake stamp are not evidence about the *binary*, and it is the binary that writes and reads blobs. `--version` exits before any model or socket exists (44 ms measured). Fail-open on deletion: keeping one stale blob costs a disk slot, deleting every blob the sweep cannot match destroys the whole cache |
| D33 | **The orphan reaping and the port wait run in `main` above the KV store open and the sweep** (P2.4, review F2) — not in `create_app` after them | an orphan from a signal-killed run no longer holds the `flock` (it died with its gateway), so the new instance legitimately owns the lock while the old child may still be writing to the directory — reaping first closes the window the §12 rule "never delete anything while a backend is running" exists to close. With no code yet writing blobs the order was harmless; from 2.4 onward it is not |
| D35 | **The slot client speaks the verified wire, not the design's shorthand** (P2.5): `GET /slots` and `POST /slots/{id_slot}?action=save\|restore` with `filename` in the body — `id_slot` is a path parameter, and the token count field is `n_prompt_tokens`, not "n_past" | verified in `/data0/inference/llama.cpp` @ `184f65360` (`tools/server/server-context.cpp`): the route is `ctx_http.post("/slots/:id_slot", …)`, `action` comes from the query, the body's `filename` is required and checked by `fs_validate_filename`, and the slot JSON carries `n_prompt_tokens`. The client also has **no wall-clock timeout** (D20): a 16 GiB save can take minutes, and a client-side deadline would be exactly the failure the manifest-first protocol is built to absorb |
| D36 | **`--chat-template-kwargs` and `--reasoning-effort` are no longer passed to the spawned `llama-server`** (KV-LOSS-FINDINGS C6a, 2026-10-28) — they are per-request payload defaults via `LlamaCppConfigArgs::request_defaults()` (D23), and every chat completion passes the one gateway point that injects them (`post_chat_completions_impl` is the single `apply_request_defaults` call site) | baking them into the process made the *first* spawner's values the per-key defaults for every later agent sharing the group key (llama.cpp merges request kwargs per key over the process defaults, `server-common.cpp`). No group key changes (both fields were already excluded); agent JSONs are untouched. The argv is now built by `argv_args()`, with a test pinning "equal `group_key()` ⇒ equal argv modulo `--alias`/`--api-key` **and the seven sampling flags**" — the sampling flags are the remaining gap of this family (OPEN line, FINDINGS C6b) |
| D37 | **`apply_request_defaults` merges client `chat_template_kwargs` over the agent's, per key** (KV-LOSS-FINDINGS C2, 2026-10-28) — the client's keys win, the agent's fill the rest; a client value that is not a JSON object is left alone | whole-object replacement dropped the agent's other keys for every request that sent *any* kwargs, so one client kwarg re-rendered the conversation (reasoning block emitted or not on every assistant turn) and broke the KV prefix at the first assistant message. Per-key is exactly llama.cpp's own merge semantics (`server-common.cpp`), so gateway and backend now agree |
| D38 | **A switch between context-size variants of the same model is logged at WARN** (KV-LOSS-FINDINGS C5, 2026-10-28) — `"cache-invalidating switch: <alias> -> <alias> (ctx N -> M): … full reload, the slot's KV is lost"` in `ensure_requested_languagemodel_is_served`, logging only | `ctx_size` is in `group_key()`, so `X-max` → `X-large` is a kill + reload with total KV loss while the operator's mental model is "same model, different context" — and `/api/v1/models` publishes every ctx variant per agent, so an external client can trigger it with one click. The live log had already shown the operator typing model names mid-session; the cost of such a switch was invisible |
| D39 | **C1b divergence visibility: `DefaultModelsService` observes `GET /slots` after every served chat request** (KV-LOSS-FINDINGS C1b, 2026-10-29) — it records the slot's `n_prompt_tokens` per `(profile, config key)` in `KvSlotState.last_n_prompt_tokens` and WARNs when (i) the slot was `is_processing` at request start (a second client queued on the one slot) or (ii) the tracked prefix **shrank** since the last observation (a divergence / `seq_rm` discarded it). The slot client is built only when persistence is enabled for the run (`slot_save_path: Some`, D30); an unavailable `GET /slots` skips the observation | one slot (`--parallel 1`) serves every profile and conversation, and until 3.2 nothing saves or restores — two interleaved conversations silently discard each other's KV prefix (C1, decided *accept until 3.2, and make the loss visible*). The observation is a pure function (`observe_slot`) over the slot-table entry, so the decision is unit-testable; `is_processing` is a **bool**, not a count |
| D40 | **Activation is serialized by one lock for the single LLM slot, latest-wins, and cancels on client disconnect** (2026-10-29, operator decision) — the activation block of `ensure_requested_languagemodel_is_served` (`save → stop → start → wait_until_served → restore`, design §9) runs under one `tokio::sync::Mutex`; a later, differing start acquires the lock and cancels the in-flight activation (the wait loop already re-issues `start` every 500 ms and a differing queued config cancels the running process — `managed-process`); `wait_until_served` gains two exits: the state is `Running` a *different* configuration (the request was re-targeted by a newer one), or the client's HTTP request is cancelled (axum `cx.is_cancelled()`). No deadline — D20 | two concurrent requests for different models already fight today, each re-issuing its own start; inside a minutes-long 90 GB `save → stop → start → restore` "whose context is this" is undefined without serialization. Latest-wins (not first-wins) is what makes the lock safe: queueing *behind* a model load is the right semantics for a one-slot gateway, but a client that changes its mind must be able to retarget the slot, not be wedged behind the old activation. unreviewed-areas §20g |
| D42 | **`/stop` stops both backends — LLM and embeddings — so no `llama-server` is left running after a successful `/stop`** (operator decision 2026-11-02; verified already in the code) — the `/stop` short-circuit in `openairouter.rs` stops `languagemodelmanager_service()` **and** `embeddingmodelmanager_service()` (each a managed-process `stop()` of its child); the next embeddings request restarts the embeddings backend lazily via `ensure_requested_embeddingmodel_is_served` | the operator had always wanted the embeddings backend stopped too and now confirmed it; checked in the code 2026-11-02 — the existing test pins only the *detection* (`check_user_prompt_for_stop_llamacpp`), so 3.5 pins that both backends are stopped |
| D43 | **The route contract: the bare host is the CHAT route, `/slot-n/api/v1/…` are the API routes.** `/default/…` is not a URL (no redirect — a plain `404`), `/{profile}/chat…` does not exist, one UI document lives at `/chat/`. `--kv-cache-profiles N` keeps counting *table entries* (entry 0 = the chat profile, not routable), so the default of 3 routs `slot-1` and `slot-2` — today's set minus `default`. `Profile::default_profile()` stays internal (operator decision 2026-11-09; step P5.1) | "nothing for chat, `slot-n` for a machine" is the convention; a profile that is also a URL would give one KV identity (`p0`) two model-resolution rules, which is the inconsistency this phase exists to remove. Cost accepted by the only user: `/default/…` bookmarks break, and `Profile::from_url_segment_enabled("default", _)` goes from `Some` to `None` |
| D44 | **The chat model is tracked server-side.** `KvSlotState.chat_model_alias: Option<String>` (next to `current_profile`/`last_known_cfg`), resolved on the chat route as `/model <alias>` in the last user text **else the tracked alias** else `DEFAULT_LLM`, recorded on every successful chat-route activation, and `payload["model"]` is **overwritten** with the resolved alias before forwarding. On the chat route the payload's `model` is **ignored** (operator decision 2026-11-09; step P5.2) | the tool detour must not move the chat's model, and a value derived from the one process is not the conversation's model (D44 rationale in §1a of the task file): the same resolved string also selects the agent's request defaults and the `(profile, config key)` of the dirty flag, so a mis-resolution silently applies another agent's chat template and attributes `p0`'s context to another blob. Total ignoring is defensible only because it is total — a partial rule is unpredictable, and OpenAI clients that need model control belong on an API route (R1) |
| D45 | **An API route reads the chat model, never writes it.** Its model comes from the payload `model`; **no `model` field → the tracked chat alias** (logged at `info`, at `warn` when that also forces a model switch); **a `model` that does not resolve → `503`, no fallback**; the `/model` prefix is **not scanned on API routes** and message content is never rewritten there. Enforced structurally: two port methods, `ensure_chat_model_is_served(command) -> String` and `ensure_api_model_is_served(profile, alias)`, so an API route has no way to write the entry (operator decision 2026-11-09; step P5.2) | absent means "I don't care, give me what is hot" and the chat model is the cheapest thing to be hot — better than the `400` first proposed. Unknown means a client bug: falling back would hide it. And a tool payload that happened to begin with `/model ` must not be able to re-target the one process *and* get its text edited (unreviewed-areas §27b) |
| D46 | **`v1` is the only defined API version, and an undefined one 404s by absence.** The explicit `.route("/api/v2/{*path}", … NOT_FOUND)` is **deleted** — the root `fallback(unmatched_route)` answers `404` and logs it; `/{profile}/api/v2/…` already 404s the same way. An unknown **suffix under `v1`** keeps being forwarded (`api_fallback` → `forward_api_request`), so the transparent pass-through survives: the gate is the version segment, not the suffix. `404` everywhere, never `403`; all three 404 classes log distinctly, and `api_fallback`'s line gains the profile (operator decision 2026-11-09; step P5.1) | "undefined means nothing claimed it" is the rule the operator wants; a hand-mapped v2 route invites the next v3 to be mapped too, and would hide the mistyped-version case from the log. `403` would leak whether a name exists, which is what the `Profile` module (exact match, no echo, `p0` not a segment) and D28 are built against |
| D47 | **The admin API is withdrawn — done 2026-11-16 (P5.5)** — `/admin/llamacpp/{llm,embedding}` deleted outright (precedent: `/agent/{agent}` in 1.3a, `/api/{n_parallel}/…` in 1.3b), not runtime-disabled. Expected to be reworked or eliminated; nothing replaces its *write* side. Read side: `/model` with no argument (D50) and, only if the operator wants it, a read-only `GET /status` (step P5.5) | `PUT /admin/llamacpp/llm` accepts a full `LlamaCppRunConfigDto` and starts a child with arbitrary argv, bypassing the agent policy, the D40 activation lock, the §9 case table **and** the tracked chat alias — it is the one way to make `current_profile` lie. The operator has no use for it: harness settings pin the alias explicitly in agentic contexts, `/model` does it in chat |
| D48 | **`/stop` means "go idle", and is a chat-route-only handle**: exact `/stop` → save the current context (3.5) → stop the LLM backend → stop the embeddings backend (D42) → **and stop the stable-diffusion work** (`abort_all()` today sits in the normal completion path, not in the `/stop` branch, so this half is a real gap); the tracked chat alias **survives** the stop, and `current_profile`/`last_known_cfg` are cleared so the state stops claiming a context the dead slot does not hold. Everything comes back lazily from ordinary requests (operator decision 2026-11-09; step P5.3) | it is the operator's local idle switch, reachable only through the chat, so a prompt prefix that no other route honours. Whether `abort_all()` kills the `sd-cli` child or only cancels the job is an open check (task file U4/§27d) |
| D49 | **`/chat` → `/chat/` is a `307` temporary redirect, not `308`** — `Redirect::permanent` in axum 0.8 is **`308 Permanent Redirect`** (verified in `axum-0.8.8/src/response/redirect.rs:54`, and pinned by the test formerly named `chat_redirects_to_slash_with_308`), and 308 is cacheable by default like 301. Both sites now use `Redirect::temporary` → `307`. **LANDED 2026-11-09** (code + both tests; gates green) | a trailing-slash normalization must not outlive the code that issued it: a permanent redirect is cached by browsers indefinitely, so a later decision to serve the document at `/chat` directly would be fought by cached redirects in every browser that ever visited. 307 keeps the method, is not cached by default, and costs one word per site |
| D50 | **`/model` with no argument answers locally** (`chat model: <tracked> · serving: <running> · profile: default · kv: <on\|off>`), and a **command-only** message (`/model X`, `/stop`) gets a local reply instead of forwarding an empty user message (today `/model X` strips to `""` and still pays a turn) — step P5.4, **landed 2026-11-14** | with the admin API withdrawn (D47) the chat needs a read handle where the operator actually is, and a command that changes the state should not cost a generation to say so |
| D51 | **Stable diffusion *borrows* the pool: save → stop → render → *lazy* restore.** There is no SD server: `sd-cli` is spawned per request and needs the whole pool, so the LLM (and, to finish the job, the **embeddings** backend as well) is stopped for the duration. Decided (operator, 2026-11-11): before the stop, `save_kv(current_profile, last_known_cfg)` — the same pre-stop save 3.2d/3.5 do; then stop both `llama-server`s; then run the job; then **restore nothing eagerly** — the next chat request resolves the chat model and the §9 case table reloads and restores the blob (P5.0 measured exactly this shape: 24 of 710 tokens re-prefilled). The whole borrow **holds the D40 activation lock**, so a chat request arriving mid-render waits instead of loading a second resident model into the pool; `current_profile`/`last_known_cfg` are cleared on the stop as in D48. `abort_all()` (D48's `/stop`) still aborts the render, and the save rules are unchanged — under `min_tokens` nothing is written, and there is nothing to win. SD stays on the **chat path** (bare host): the save belongs to the *evicted profile*, not to the route, so a "special SD route with no KV" would re-create today's bug and cost a third route class for nothing (evaluation in `agentic-state/SD_POOL_BORROW_TASK.md`). **Landed as P6.1 (the code) + P6.2 (the live proof), 2026-11-14** — the implementation and its measurements follow the table | today an SD request destroys the chat's context with **nothing written** (`stop_llamacpp_process()` with no `save_kv`, dirty flag left set) — KV-LOSS-FINDINGS C3, deferred there to "3.2ff"; and a restore hung on `process_prompt(...).await` would reload while the job is still streaming, which is why the old block is commented out (§29). Lazy is the variant that cannot race the pool or a dropped SSE connection, and costs nothing when no chat follows |
| D41 | **The canonical model path is `fs::canonicalize` of the configured one, applied once per agent at load time** (2026-10-29, operator decision) — `load_agents` (`staticmodelconfig`) canonicalizes `model.model_path` after the existing `is_file()` check; `LlamaCppConfigArgs.model_path`, `config_key_of`, the blob file name (3.2) and the manifest `model_path` (3.3) all inherit the canonical string, so the §6/§8 "canonical path" wording is satisfied as written | `config_key_of` hashes the configured string while §6/§8 say canonical (unreviewed-areas §20f); a *split* — file name and manifest hashing different strings for the same file — makes sweep rule 4 delete every cache at the first restart. Measured 2026-10-29: every agent JSON carries an absolute `/model_data/...` path, `/model_data` is a real directory (no symlink), so configured == canonical for the whole tree today — canonicalization changes no keys and adds no failure mode (the `is_file()` check already rejects missing files) |

---

**D51 as implemented (2026-11-14 — P6.1 the code, P6.2 the live proof).** The borrow is one port method,
`ModelsServiceInPort::borrow_pool_for_render()`: it takes the D40 activation lock with `lock_owned()` and
returns a `PoolBorrow` that **travels into the render's response body**, because `process_prompt` returns
while the child is still streaming (§29b) — a handler-scoped guard would be gone before the first
diffusion step. Inside it: `save_kv(current_profile, running_cfg)` (the only moment that knows what the
slot holds; it does not take the activation lock, which is already held — tokio's mutex is not
reentrant), then `stop_llamacpp_process()` on **both** controllers, then `KvSlotState::clear_claims()`.
Nothing is restored here. **One route, one render at a time** (the operator's three constraints,
2026-11-14): the route table keeps only `POST /api/sd/{config}` and `GET /api/sd` at the root, and a
second render — or a chat request — waits on that one lock. `/stop` now calls `abort_all()` **before** its
pre-stop save (D51 item 6): with a render holding the lock the save would otherwise wait for the render,
and `/stop` mid-render is exactly "stop everything now". The stale eager-restore block in
`stablediffusionrouter.rs` is deleted and replaced by a comment saying why restoring there is wrong.

Measured live on the spare ports (`zimageturbo`, 512×512, 8 steps; 27B chat model): chat 1 evaluated
**4480** prompt tokens, filling `p0` above the 2048 `min_tokens` gate → `POST /api/sd/zimageturbo` logged
`stable diffusion borrows the pool: saving profile 'default' …` and `has the pool`, `MemAvailable` went
**81.6 → 113.6 GiB** (both backends gone) → the render produced its image → the next chat request
reloaded the model and logged `kv-restore: restored 4487 tokens (802491508 bytes) from
'p0__af15cee8e0d03df9.slot'`, re-prefilling only **517** tokens (`cache_n` 3964). Two renders started 2 s
apart were **serialized**: the second borrow was logged 0.7 s after the first render ended. 0
`amdgpu_vm_validate`/`ErrorDeviceLost` lines, clean teardown. **P6.3's §29e was measured 2026-11-18 and
the answer is the bad one**: a dropped SSE body does **not** kill the child — `sd-cli` kept rendering
(185 s observed, flat 7.7 GiB RSS, `kill_on_drop: false`, the log full of
`error sending StableDiffusionEvent::…: channel closed`) — so the borrow releases at the drop and a chat
request arriving then is served (`200` in 17.9 s) with the guard reading `MemAvailable 99.7 GiB - ok`
next to the live render, **which dies ~13 s into that load and produces no output** (kernel:
`amdgpu … VM memory stats for proc sd-cli(…): is non-zero when fini`; no OOM, no `amdgpu_vm_validate`).
Same-size control with nothing else running: **96 s, complete**. Pool recovery after an `sd-cli` exit is
immediate. That is **B3 trigger 1 and 3**; the switch is the operator's, and §6b of
`agentic-state/SD_POOL_BORROW_TASK.md` carries the three steps and their acceptance tests. Also measured
there: `StableDiffusionPromptDto`'s `steps`/`cfg_scale`/`guidance` are accepted and ignored (only
width/height/prompt/init_png/ref_png reach the job) — `docs/unreviewed-areas.md` §35.1/§35.3b.

**D52 (2026-11-13) — backend policy: Vulkan only for LLM serving on this box; `mmap` everywhere.**
Measured, same build, same flags: the 104 GiB MoE decodes 22.1 t/s on Vulkan vs 16.9 on ROCm, and
`MODE=gpu` on ROCm never finishes context init (spins at 100 % of one core, no I/O, `/health` stuck;
reproduced at ctx 16384 and 262144). Decode throughput is the metric that matters at scale, so ROCm is
dropped from the serving path; its one working fast path (`-lm none`/pinned, 16.9 t/s, but 389 t/s
prefill and 111 GiB resident) is documented for prefill-heavy work only. Consequence: the `mlock`
default was a ROCm workaround and is now deprecated — `mmap` measures identical in speed and keeps the
weights reclaimable, so all 68 shipped `mlock` configs were migrated. `--rocm` stays (stable diffusion
also selects `sd-cli` by backend), but no agent may assume it. Evidence and the profile table:
`LLAMA_STRIX_HALO_KB.md` §3.2, §5, §19.7.

**D54 (2026-11-13, after a hard freeze) — a default chat model must fit the *desktop*, not just RAM.**
At 06:35 the machine froze and restarted while `run_vulkan.sh` was running: the gateway started bge-m3
and then the 104 GiB MoE (default chat model, 82 GiB declared, guard reserve 8 GiB, `MemFree` 115 GiB at
spawn), and during the upload the Vulkan device was lost (`amdgpu_vm_validate() failed`, `Not enough
memory for command submission`, `vk::Queue::submit: ErrorDeviceLost`). Three defects, all fixed:
(1) the default was a >½-RAM model, so opening the chat page could kill the desktop — it is now the
18 GiB 27B (`qwen3.8-27b-thinking-ud-q4-k-xl-cq8`, 18.2 t/s with its MTP head);
(2) the guard's 8 GiB reserve did not cover the desktop plus the embeddings backend — default is now
**24 GiB** (`--memfree-reserve-gib` stays overridable, and it is lower only on a headless box);
(3) footprints understated their own overhead — they now include KV, compute and the projector
(Q4_K_XL 88 GiB, low-RAM profile 30, 27B 22), and `bge-m3` declares 3 GiB so the embeddings tenant is
part of the arithmetic. Verified after the change: the 27B default loads and answers at 59 GiB free;
the 104 GiB agent is refused at 58 GiB free with a 503 and no device-lost line. **Rule: the 104 GiB
agents are cold-box only — the guard enforces it now instead of the operator remembering it.**

**D55 (2026-11-13 evening) — `mlock` for GPU-offloaded agents; `mmap` only for what cannot be pinned.**
D52 also migrated all 68 `mlock` configs to `mmap` (speed-identical, reclaimable). That was wrong, and
it froze the machine twice more (06:35 with 88 GiB, 18:14 with 22 GiB, the second taking the whole
session): `--load-mode mmap` turns the model's file pages into **userptr** mappings, and validating those
ranges under desktop memory pressure fails (`amdgpu_vm_validate() failed`, `Not enough memory for command
submission`). Measured placement: `mmap` → `CPU_Mapped` buffers; `mlock` → **`Vulkan0` device buffer**
(15718 MiB for the 27B), and the same load on the same live desktop produced **0** such kernel lines at
16.64 t/s. Policy now: `mlock` when the **shard set** fits pinned (≤ ~60 GiB — 88 agents), `mmap` only
for larger models (cold-box-only, the guard's `MemFree` tier enforces that) and for `cpu-moe` agents
(the CPU reads the file). Sizing trap: shard 1 of a split GGUF is ~10 MB; always sum the shard set.

**D56 (2026-11-13, closing the C6 line) — the group key is the canonical form of the argv: the seven
sampling flags leave the spawn line, and `cache_ram`/`fit` are canonicalised in the key.**
`cache_ram: null` and `cache_ram: 4096` emit the same `--cache-ram 4096` (`unwrap_or(DEFAULT_CACHE_RAM_MIB)`),
and `fit: null` next to a set `n_gpu_layers` emits `--fit off` — so those two pairs now hash equal
(`group_key()` builds a canonical `fit`/`cache_ram` local, `equivalent_spawns_are_one_group` pins it);
before, two aliases of one model could sit in two groups and reload a 100 GiB model for nothing. The
other direction was open too: `--temp/--top-k/--top-p/--min-p/--repeat-penalty/--presence-penalty/--seed`
were baked into the *first* spawner's process while being per-request by design (D23) — and the key did
not carry them, so the argv was coarser than the identity. They are **removed from `argv_args()`**
(the same move D36 made for `chat_template_kwargs`/`reasoning_effort`), because the gateway injects
them on **every** completion route through the single `apply_request_defaults` call site in
`post_chat_completions_impl` (`openairouter.rs:644`) — verified: `/api/v1/chat/completions` (chat
route) and `/{profile}/api/v1/chat/completions` both go through it, and no other route reaches the
backend's completion endpoint. `reasoning`/`reasoning_budget` stay in both, because llama.cpp accepts
them only as process flags. Net: **equal key ⇔ equal argv (modulo `--alias`/`--api-key`)**.

**D57 (2026-11-14, operator directive) — the guard's reserve goes back to 8 GiB.** The operator asked
for it after a `/model qwen3.8-flash-next-…-cq8-small` switch was refused at `MemFree` 83.4 GiB (88 + 24 =
112 needed). The number's history, stated plainly so nobody re-derives it: the guard shipped with 8, and on
2026-11-13 06:35 an 88 GiB `mmap` agent **passed at 115 GiB `MemFree` with that 8 GiB reserve** and lost
the Vulkan device during its 76 GiB upload (freeze, reboot); `7e3afc8` raised the reserve to 24 to make
that shape impossible, which is what made the big agents cold-box-only. So 24 was a policy gate, not a
headroom estimate — the operator's reading is fair, and the directive is now: **8**.
Consequence, measured: `88 + 8 = 96` GiB, so the 88 GiB agent starts from a live-desktop `MemFree` of
106.2 GiB (the maximum this box produces after `./dropfile` on the shards) — **below the 115 GiB at which
the same shape froze**. The guard therefore no longer protects that case, and a `WARN` on the ok-path says
so once per spawn (`DESKTOP_RESERVE_GIB = 24` survives only as that warn threshold). Recorded, not
endorsed: the physical hazard is the `mmap` **userptr** path, which no reserve value can fix (incident #4
froze on a 22 GiB model with the whole box free); `mlock` removes it and `cpu-moe` avoids the upload
altogether. Anything that must be safe on a live desktop is still `mlock` (≤60 GiB), `cpu-moe`, or a cold
boot.

**D58 (2026-11-14, the missing preflight) — the gateway drops the target model's page cache itself,
right before the guard reads `MemFree`.** D57 lowered the reserve to 8 GiB, and the next switch still
failed: `MemFree 36.2 GiB (short by 59.8)` while `MemAvailable` was **118.5 GiB** with `Cached 80.9 GiB`.
Nothing was leaking — those were the **GGUF pages of the models that had just run**, and the guard's
big-agent tier is `MemFree` *by design* (06:35: the loader streams the file through the page cache it
would have to reclaim). The actual defect: `llama_serve.sh` has run `./dropfile` as preflight since the
beginning (line 125) and **the gateway never inherited it** — the guard's own error text tells a human to
run `./dropfile`, and nothing in the chat path can. So: `inference-backends/src/llamacpp/pagecache.rs`
(`posix_fadvise(POSIX_FADV_DONTNEED)` over the model's **whole shard set**, resolved from
`-NNNNN-of-MMMMM.gguf`, plus mmproj and draft) is called from `run_backend_process` **only when the
agent's tier is `MemFree`**, immediately before the meminfo read. Safe only there, which is why it lives
in the backend and not in a script: the previous backend has been stopped and its port is free (the bind
check above passed), so no live userptr mapping is backed by those pages — evicting them while an `mmap`
model runs is the `amdgpu_vm_validate()` failure this project paid for twice. Measured 2026-11-14:
`dropped the page cache of 2 model file(s) … MemFree 92.4 -> 109.6 GiB` in ~40 ms, turning a refusal
(`88 + 8 = 96 > 92.4`) into a start; `MemFree 36.1 -> 113.0 GiB` (80.9 GiB of cache) on the operator's
box. The guard's semantics are unchanged — only its *input* becomes honest. Cost: the load re-reads the
file from disk, which it does anyway.

**D59 (2026-11-14, the gate was measuring the wrong thing) — every agent is gated on `MemAvailable`;
the `MemFree` tier is gone.** D58 made the input honest and the start *still* failed: `MemFree 94.9`
against `88 + 8 = 96`, **short by 1.1 GiB**, while `MemAvailable` was 118.7 (`Cached` 22.3, `Buffers` 1.9,
`SReclaimable` 0.7, genuine use 5.2). Three refusals in one night on an agent that fits comfortably —
36.2 free/118.5 available, then 83.4/114.5, then 94.9/118.7 — all of them correct arithmetic on the wrong
number. What killed the tier:

* `MemFree` on this box is dominated by **reclaimable** cache (20-80 GiB of GGUF pages after any run), so
the gate refused configurations for holding the box's own cache. That is the same defect as incident #3
(`bge-m3` refused at `MemAvailable` 117.8), which the two-tier gate was invented to fix — for small
agents only. It should have been fixed for all of them.
* it never predicted the failure it was a proxy for. The 06:35 device loss happened at `MemFree`
**115 GiB**; incident #4 froze a **22 GiB** model with the box nearly empty. Capacity is not the variable
— the `mmap` **userptr** path is.
* the competition it guessed at is now handled directly: D58 drops the target model's page cache before
the spawn, so the loader no longer fights a page cache that holds its own file.

So: `need + reserve ≤ MemAvailable` for every agent (`MemAvailable` is the kernel's own promise that it
can hand that much out), the page-cache drop and an `mmap`-is-dangerous `WARN` still fire for any agent
over ⅓ of RAM, and `shortfall()` is unchanged. Measured after the change: `needs 88 GiB + 8 GiB reserve;
MemAvailable 117.5 GiB - ok`. **What this does not do is make `mmap` safe** — nothing in the guard can;
`load-mode: mlock` is the only structural fix for a big agent, which is why the warning says so and why
D55's mlock rule stands.

**D60 (2026-11-14 05:5x, the third device loss) — the stop is back, keyed on the configuration instead of
on memory: `load-mode: mmap` without `cpu-moe` above the pinnable size is refused unless
`ALLOW_LARGE_MMAP=1`.** D57 (reserve 8) and D59 (`MemAvailable`) together let the 88 GiB Flash-Next agent
start on a live desktop, and it **signed the operator's session out** — the same `amdgpu_vm_validate()` /
`ErrorDeviceLost` signature as incidents #2 and #4 (310 kernel error lines), with the WARN in the log
exactly as designed and exactly as useless: *a warning is not a gate*. What the three failures share is not
a memory level (115 GiB `MemFree` failed, 106 GiB failed, a 22 GiB model on a nearly empty box failed) but
the **shape**: `mmap` weights become `CPU_Mapped` userptr pages, and the driver cannot keep them validated
while a desktop shares the GPU. So the gate is now structural: in `run_backend_process`, before anything
else, `mmap_without_cpu_moe(load_mode, cpu_moe)` is refused when `memory_gib > MMAP_PINNABLE_GIB (60)` and
`ALLOW_LARGE_MMAP` is unset — the message names the date, the alternatives (`mlock`, `cpu-moe`) and the
cold-box escape hatch; at any size it warns instead of refusing (no footprint → no judgement, so the seven
unguarded legacy `mmap` configs are unaffected). Exactly **one** shipped agent matches: the 88 GiB
`qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8`. Verified: `GET /chat/` with that agent as the default returns
**503** and **zero** `llama-server` processes spawn — the refusal now costs nothing. D57 (reserve 8), D58
(page-cache drop) and D59 (`MemAvailable`) stay as they are; they were each correct about their own
question, and none of them was the protection this shape needed.

**D61 (2026-11-14, the 20 t/s answer) — the 104 GiB agent runs `load-mode: mlock` at ctx 65536, and
that is a *measured* 21.8 t/s with no device loss.** Four arms on the real model, same box, same
desktop, `-ngl 99`, `-ot per_layer_token_embd=CPU`, q8_0 KV, 0 `amdgpu_vm_validate` lines in every arm that
completed:

| arm | start | load | decode (t/s) | resident | verdict |
|---|---|---|---|---|---|
| `mmap`, ctx 262144 | MemFree 120.3 | 101 s | 22.29 / 21.94 / 21.52 | 86 GiB | **fast but only from an empty box** — the same shape crashed at MemFree 94.9 (operator, 04:32) and 115 (incident #2) |
| `mmap+mlock`, ctx 262144 | MemFree 114.6 | 121 s | 22.40 | 86 GiB | runs, but `VmLck` 0.6 GiB / `Unevictable` 0.5 GiB: the pin never took, so it is plain `mmap` with extra steps |
| `dio`, ctx 262144 | MemFree 121.0 | 80 s | 22.62 / 21.78 / 22.07 | **119 GiB** (`Cached 0.0`) | no page-cache churn at all, but lazy dies without mmap → does not fit a desktop |
| **`mlock`, ctx 65536** | MemFree 44.7 / **MemAvailable 88.5** | 97 s | **21.87 / 21.68 / 21.82** | 110 GiB | **ships**: loads from a *full* box, no userptr, no churn |

Why `mlock` + 65536 is the one to ship: it is the only arm that loads when the box is already busy
(`MemAvailable` 88.5 GiB, 68 GiB of it cache — the kernel reclaims instead of fighting the driver), and it
is the only one with no userptr mapping at all. The cost is context: KV at q8_0 is 12.75 GiB at 262144 and
3.2 GiB at 65536, and under `mlock` the lazy `ple` table is resident rather than streamed, so 262144 would
need ~119 GiB — a cold-box-only configuration. 65536 is what a 125 GiB box can hold *and* leave ~12 GiB for
a desktop; go higher (131072) and it is refused, which is the truth rather than a crash.

The agent `qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8` is therefore `ctx-size: 65536`, `load-mode: mlock`,
`memory-gib: 110` (measured resident 110-112 GiB; the first attempt declared 82 — an under-declaration that
only looked fine because the box happened to have room). Verified through the gateway: `/chat/` 200, guard
`110 + 8 ≤ MemAvailable 119.2 - ok`, a real completion from that model, 0 device errors. D60 still refuses
the `mmap` shape, which is the one that signed the desktop out three times; the 262144 variant stays
available as an explicit cold-box configuration (`ALLOW_LARGE_MMAP=1`).

**D62 (2026-11-14) — a ctx alias can only shrink the window, and a declared footprint below the weights
is refused.** Two invariants, because they are the two ways back to an unstable box:

1. **Aliases.** The alias suffix is the *only* transport for the context size (`…-min`, `…-max`,
   `…-<digits>`, `…-small`), and `LoadedAgent::ctx_for()` clamps it to the agent's configured
   `ctx-size` (test `alias_ctx_is_clamped_to_the_configured_maximum`). Verified live 2026-11-14 by asking
   for `qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8-262144` on an agent configured at 65536: the process
   that ran had `--ctx-size 65536`, `/chat/` answered 200, 0 device errors. An alias cannot change
   `load-mode`, `memory-gib`, `cpu-moe` or `cache-type-*` — those are per-agent — so **the crash shape of
   incidents #2/#4/#6 is unreachable through aliasing by construction**, and the only thing an alias can
   do is ask for a window the configuration already allows.
2. **Declarations.** New check in `run_backend_process`: for a **fully resident** agent (`mlock` / `none`,
   not `cpu-moe`) the GGUF's whole shard set is read into memory (the lazy table cannot stay file-backed —
   measured: 110 GiB at `mlock`/65536 vs 82 GiB at `mmap`), so the file size is a hard lower bound. If
   `memory-gib` is below it the start is refused with the two numbers. That is the mistake made earlier the
   same night (`memory-gib: 82` for a 104 GiB model), whose only symptom was that the box happened to have
   room; `mmap`/`dio`/`mmap+mlock`/`cpu-moe` are exempt because there the file size is an over-estimate.

**Max window on this box, measured rather than guessed:** 65536 is the shipped configured maximum for the
104 GiB agent; the arithmetic ceiling under `mlock` is ~76k tokens today (resident ≈ baseline 108.8 GiB +
51 KiB/token, and the guard needs `resident + 8 ≤ MemAvailable 120.6`), and raising it further needs free
RAM that this box does not have while 6.7 GiB of swap (crash residue, 2026-11-13/14) is still held. 262144
is a cold-box configuration: ~119 GiB resident, i.e. the `mmap` variant behind `ALLOW_LARGE_MMAP=1`.

**D63 (2026-11-14) — the `cpu-moe` path is re-opened on ROCm: that is how you get the 262144 window at
~15 t/s.** D52 dropped ROCm because `MODE=gpu` (`mmap`, experts on the GPU) spins at context init; it
never said the *streaming* path was bad, and it is the only one that fits a 262144 window on a live
desktop. Measured on this box, 2026-11-14, Q4_K_XL, **ctx 262144, `q8_0` KV**, `cpu-moe`, `-lm mmap`,
`-ot per_layer_token_embd=CPU`, all arms with **0** `amdgpu_vm_validate`/`ErrorDeviceLost` lines:

| backend | MoE cache | decode (t/s) | prefill | resident |
|---|---|---|---|---|
| Vulkan | 8192 | 9.06 (9.01/9.11) | 36.0 | 25.7 GiB |
| Vulkan | 16384 … 49152 | **fails**: `failed to allocate Vulkan0 buffer` (TTM needs physically free pages; the expert page cache holds them) | — | — |
| **ROCm** | **16384** | **14.68** (15.78/13.57) | **72.7** | **32.6 GiB** |
| ROCm | 32768 | 15.32 (14.44/16.20) | 49.5 | 48.1 GiB |
| ROCm | 49152 | 13.24 (10.99/15.49) | 12.8 | 65.2 GiB |

So the window is *free* in this mode (KV is 12.75 GiB of a ~34 GiB footprint) and the decode/prefill trade
is the MoE cache size: 16 GiB is the operating point (14.7 t/s, 72.7 prefill, 32.6 GiB); 32 GiB buys
+0.6 t/s of decode and costs a third of the prefill.

**Read those GiB correctly, and say it this way (correction, 2026-11-14, operator report "~120 GB"):**
they are the **unreclaimable** part (`124.9 − MemAvailable`), *not* the RAM the machine gives up. Measured
on the shipped 16 GiB-cache agent with a realistic 5.4k-token prompt: `MemFree` 10.5, **`Cached` 81.7**,
`MemAvailable` 91.5, process `VmRSS` **71.5 → 76.6** GiB, decode 14.00 → 12.43 t/s. The expert bytes sit in
the page cache and are **mapped into the process**, so `ps` and desktop monitors report ~115 GB used. That is
the design of `cpu-moe` (the CPU reads the file) and it is not the dangerous class — clean file pages,
reclaimed on demand, 0 device errors — but **the box is effectively full while the model runs**, and no
configuration of this 104 GiB model decodes above ~9 t/s with much less: the ~72 GiB of experts must be in
RAM (device or cache) or every token hits the disk (`decode = E / active_GiB`, KB §3). Shipped as
`qwen3.8-flash-next-thinking-ud-q4-k-xl-cpu-moe-262k` (16 GiB cache, `memory-gib: 34`), verified through
the gateway with `--rocm`: `/chat/` 200, guard `34 + 8 ≤ 118`, real completion, spawned argv
`--ctx-size 262144 --load-mode mmap --moe-cache-mib 16384`, 34.7 GiB resident, 0 device errors.
Consequence for the backend switch: it is **process-level**, so `--rocm` applies to every agent — and the
default 27B (`mlock`) measured **19.73 t/s** on ROCm (vs ~18.2 on Vulkan), load 14 s, prefill 131, 0
errors, so the switch is not a regression anywhere. D52 is amended accordingly: Vulkan stays the
full-GPU backend, ROCm owns the `cpu-moe`/large-window profile.

**D64 (2026-11-14) — ROCm becomes the desktop default; the backend switch is guarded at the shape.**
D63 showed ROCm is the faster *desktop* backend on every agent measured (27B, cpu-moe big, and below) and
the only one that can serve a 262144 window, so `run_rocm.sh` is the recommended launcher and
`run_vulkan.sh` stays for the full-GPU 22 t/s profile and the `mmap` agents. *(Superseded 2026-11-20:
there is one launcher, `run.sh` — A1/A2 made the binary a property of the profile, and the four
`flash-next-ud-q4-k-xl-*` profiles are the ROCm ones.)* The one shape ROCm cannot do —
`load-mode: mmap` with the experts on the GPU, which **spins at context init** (KB §7.1, D52) — is now
refused in `run_backend_process` (`rocm_hang_shape`, keyed on the configured binary path) with a message
naming `mlock`, `cpu-moe` and the Vulkan launcher, so an un-migrated agent fails fast instead of hanging.
Migration of the 7 `mmap` agents: **`kolibri-1-q8` / `-cq8` → `mlock`, `memory-gib: 88`** (77.4 GiB of
weights, measured below); `qwen3.8-flash-next-*iq4-xs*` (87.2 GiB) and `gpt-oss-120b-f16` (60.9 GiB) were
left on `mmap` at this point, deliberately — they are cold-box models, and on ROCm they refuse cleanly
instead of spinning. **Correction (2026-11-14, D66):** the catalogue-wide re-derivation migrated those
too, so `iq4-xs` is `mlock` 95 and `gpt-oss` is `mlock` 68/66; **no `mmap`-with-GPU-experts agent is
shipped any more** (the only two `mmap` files left are the `cpu-moe` ones, which are exempt by
construction). The `gpt-oss` row below is therefore a record of the refusal working, not of a shipped
configuration. Verification on ROCm through the gateway, 0 `amdgpu_vm_validate`/`ErrorDeviceLost`/
`amdkfd`-failure lines:

| agent | decode (t/s) | prefill | note |
|---|---|---|---|
| `qwen3.8-27b-thinking-ud-q4-k-xl-cq8` (default) | 17.45 (17.48/17.42) | 211.0 | via the gateway; 19.73 standalone |
| `…-swift15-gsq-rco-iq3-cq8` | 20.89 (20.85/20.93) | 186.5 | |
| `kolibri-1-q8` (now `mlock`) | 29.67 (29.84/29.49) | 338.7 | 77.4 GiB pinned, fits |
| `gpt-oss-120b-f16` (`mmap`) | — | — | `503`, refusal logged, no hang |
| `…-ud-q4-k-xl-cpu-moe-262k` | 14.68 | 72.7 | 262144 window, 32.6 GiB resident |

**D65 — embeddings are a lazy, evicted tenant.** They never start at boot (`--eager-embeddings` restores
the old behaviour), they load on the first embeddings request, and **every LLM activation stops them
before the memory guard runs**, so an embeddings backend is never resident while a prompt is processed.
A deliberate stop never triggers a restart — only a real embeddings request loads them again. Verified
live: boot `11451` closed, `/api/v1/embeddings` 200 → port up, chat 200 → port down with
`stopping the embeddings backend before the LLM request`, `died, restarting` = 0. The cost is a ~0.5 s
reload per embeddings request that follows a chat turn (bge-m3 is 1.2 GB and stays in the page cache).

**D66 (2026-11-14) — the whole catalogue re-derived from the model files, not from 98 experiments.**
The rules from D60-D65 were applied mechanically to all 98 configs that existed then (99 after D67's
`…-cq8-262k`) by
`audit_agent_configs.py` + `apply_agent_configs.py` (project root), which read each GGUF **header**
(no model load) and compute the footprint. Result: **96 `mlock`, 2 `cpu-moe`, and no `mmap` +
GPU-experts agent left** — the shape that loses the device on Vulkan and hangs ROCm is gone from the
tree. Names and aliases are untouched (104 names before and after); ids went 571 -> 579 because one
agent was added this session and **no** ctx suffix was removed (the first pass cut ctx on 13 gemma
configs; the final pass restored all of them).

What the audit had to get right, and how each was validated against llama.cpp's own numbers:
* **KV from the tensor shapes**, not from `block_count`: only layers that own `blk.N.attn_k/v` have a
  cache, and the width is `shape[1]` (n_embd_k_gqa). `qwen4exp` 262144/q8_0 -> 3.19 GiB (log: 3264 MiB),
  `qwen35` 27B -> 9.03 GiB (log: 8704 MiB; 17 vs 16 layers, i.e. 6 % conservative). Counting all layers
  over-estimates hybrid archs by 4-8x — that is what made the 262144 window look impossible earlier in
  the night.
* **compute allowance** calibrated from a measurement, not guessed: the 104 GiB MoE under mlock at
  262144 measured 115.9 GiB resident = weights + projector + KV + 7.5, so `max(3, 7 % of weights)`.
* **gemma4 is measured, not computed**: its header is unreadable for some quants and the shape-based KV
  over-counts it ~4x, so three real loads were taken (ctx 262144, mlock, q8_0 KV): 12b **17.0 GiB**,
  26b-A4B **25.9 GiB**, 31b **55.7 GiB**. With those anchors gemma-31b fits at **full 262144** (63 GiB
  declared) — the ctx reduction the first pass made was unnecessary, which is why the baseline ctx is
  now taken from a pre-apply snapshot so a re-run can raise it again.

Rule set as applied: `mlock` when the model fits resident (<=114 GiB measured-working); `cpu-moe` for a
MoE that cannot pin, or when the config already asked for it (the two `-lowram`/`-cpu-moe-262k`
profiles keep their intent); `q8_0` KV when KV exceeds the weights (gemma, flint); a smaller window only
as the last resort. Declarations above ~95 GiB need a clean box, and the memory guard says so per box
rather than the config pretending otherwise.

**Archive proposal, +2 later executed (see D73):** 98 files collapse to **46 distinct process identities** —
27 groups hold 52 files that differ *only* in `request-defaults`, which is precisely what aliases (P5.3)
are for. Folding them would cut the catalogue to ~46 files with the same 104 names. Not done in D66's
pass because it changes file ownership/notification per alias and deserves its own verified pass —
**executed 2026-11-16 as D73** (51 files, same 106 names, same 591 ids).

**D67 (2026-11-14) — `memory-gib` is the MemAvailable a start *consumes*, not the footprint it holds.**
The fully-resident 104 GiB agent (`…-ud-q4-k-xl-cq8-262k`) was shipped declaring 116 GiB — the measured
*non-reclaimable* result — and with the default 8 GiB reserve that demanded 124 GiB, which no realistic
state of this box provides: it was refused at `MemAvailable` 118.6 ("short by 5.4 GiB") and would have
been refused after a reboot too. The guard compares against `MemAvailable`, so the number it needs is
what the *start consumes*: measured 119.7 before / 9.0 after = **110.7 GiB**, because `mlock`'s read
reuses the file's own reclaimable cache instead of allocating all of it. Declared 111 now, and
`run_rocm.sh` passes `--memfree-reserve-gib 6` (117 GiB needed): verified through the gateway —
`needs 111 GiB + 6 GiB reserve; MemAvailable 118.5 - ok`, chat 200 in 66 s, **18.12 t/s** (18.65/17.58),
prefill 176, ~9 GiB available afterwards, 0 device errors. Same correction applies to every declaration
in D66's pass: they are available-side numbers, which is why they are all comfortably below the held
footprints.

**D67 amendment (2026-11-14, the review pass): the rule was applied to one agent and then contradicted
the next one.** `qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8` (the ctx-65536 sibling) had been
re-declared **113** by D66's derivation — a *footprint* (103 weights + 3.2 KV + 7 compute), i.e. exactly
the pre-D67 semantics — which with the 8 GiB default reserve demands 121 GiB and refuses the agent on
any box that has been used. Measured the same way as the 262k number above: `MemAvailable` **121.2
before / 13.5 after** with the model answering, i.e. **107.7 GiB consumed** (110 GiB held resident, the
rest reclaimable cache); declared **108** now, so it needs 114 GiB with `run_rocm.sh`'s reserve 6 and
116 with the default 8. Two consequences worth keeping: the `apply_agent_configs.py` `MEASURED` table
still carried `mem=116` for the 262k agent, so a documented re-run would have silently undone D67 and
made the agent unstartable again — corrected to 111 there as well; and four gemma-12b agents carried a
shape-based KV ~4× too large (69/60 GiB for a 17.0 GiB model) because the measured-KV override was keyed
`gemma-4-12B` while the directory is `gemma-4-12b-it-GGUF` — case-sensitive, so it never matched;
now 26/16. Reviewed and verified live 2026-11-14 (see `docs/unreviewed-areas.md` §32).

**D68 (2026-11-14) — a refusal is not a crash: one attempt, and the reason reaches the client.**
The memory guard's refusals (and the port check, and the two shape checks) reported themselves as
`ProcessFinished(None)` — indistinguishable from a child that started and died — so `wait_until_served`
counted them as deaths, re-issued the start `MAX_CONSECUTIVE_DEATHS` (4) times, and the client got a
generic `503`. Measured before the fix (2026-11-14, spare ports): one `/model <refusing agent>` produced
**4** `refusing to start` lines, 4 page-cache drops in the pre-F1 ordering, and a body-less `503`; the
only explanation was in the log. Now `ProcessProtocol::ProcessRefused(String)` is a first-class message
(`managed-process`), the state manager records `(config, reason)` and leaves the state `Stopped` (a
refused start is not a running process, and the next request may well be a different configuration), the
controller exposes `read_refusal()`, and `wait_until_served` bails on the **first** refusal whose config
equals the wanted one, returning `ActivationError::Refused(reason)`. The router answers `503` with
`{"error":{"message":<reason>,"type":"backend_refused","code":"model_refused"}}`; every other failure
(unresolvable name, re-target, crash loop, cancellation) stays `ActivationError::Failed` → the bare
`503` that echoes nothing (D13). The reasons are the guard's own sentences — a wrong `memory-gib`, a
missing `ALLOW_LARGE_MMAP`, too little `MemAvailable` — so the answer is actionable where the operator
already is. Verified live: two refusing agents, **one** attempt each, zero retry lines, zero page-cache
drops, `503` + reason in the body, 0 device errors.

**Amended the same day, from the first live run of the flagship:** refusing *everything* was wrong.
Asked for `…-cq8-262k` while the 27B still ran, the guard read `MemAvailable 92.8` — the just-killed
27B's ~29 GiB had not been returned to the kernel yet (83 ms after the kill; 29 GiB of mlocked pages
takes longer than that to unmap) — and the request failed on a box that fitted. So a refusal now
carries `retryable`: **structural** ones (port taken, D60, D64, D62) stop the waiter at once;
**transient** ones (`MemAvailable` short) are retried inside the existing 4-attempt budget and the
reason is what the client gets if they persist. The refusal is also **taken once** by the reader, not
remembered: the first version left it readable, so the retry's second attempt passed the guard, began
loading, and the stale refusal failed the request anyway (observed live: the load was cancelled by the
next request's fallback to the 27B). Re-verified: `/model …-cq8-262k` → one transient refusal logged,
second attempt `needs 111 GiB + 6 GiB reserve; MemAvailable 121.3 - ok`, **loading**, readout
naming the 262144 agent, `MemAvailable` 10.3 GiB while serving, decode 15.64 t/s on a 260-token
sample, 0 device errors, clean teardown. (That 15.64 next to the recorded 18.12/21.82 is a
measurement-style difference — 260 tokens and a different box state, not a config change: the
ctx-65536 sibling measured 15.5-15.7 the same day. Do not quote either number without saying how it
was taken.)

**D69 (2026-11-16, operator: highest priority) — a cold-box start drops the *whole catalogue's* page
cache, never a file that a process has mapped.** D58 dropped only the target model's files, which
flattened the number the loader needs while leaving the biggest consumer untouched: after a `cpu-moe`
or `mmap` run it is *that* model's pages that fill `Cached` (measured 78-80 GiB returned by one
`./dropfile`). So before a cold-box start the gateway now drops **every GGUF the catalogue names** —
model, projector and draft of every loaded agent, deduplicated, 48 paths today → 57 shard files — on
top of the target's own. Measured 2026-11-16 on the spare ports: `MemFree 46.0 -> 107.7 GiB` in one
sweep, after which `gemma-4-31b` (63 GiB declared) loaded in 36 s and served, 0 `amdgpu_vm_validate`
lines. The catalogue is read once at startup, so it lives on the backend (`LlamaCppBackend::
catalogue_model_paths`, filled by `catalogue_page_cache_paths(&model_loader)` — which is why
`main.rs` now builds the model loader *before* the two controllers), not in `LlamaCppRunConfig`, which
has to stay comparable for the group key.

**The sweep had to grow a guard that D58 did not need, and this is the load-bearing part:** a second
gateway on this box can be serving one of those very files. Production runs from its own checkout, and
`run_*.sh` can appear in any terminal — measured while landing this: a `run_local_vulkan.sh` instance
(cwd `/data0/dev/rust/mai-server`, port 11434, `bge-m3` on 11441) started *during* the session. In
`cpu-moe` the expert bytes are page-cache pages mapped into the process, and in `mmap` the weights
*are* device userptr pages, where eviction is the `amdgpu_vm_validate()` failure that signed the
desktop out three times. Dropping an unused page is free; dropping a mapped one is at best minutes of
re-read and at worst a lost device. So `pagecache::mapped_model_files()` reads `/proc/*/maps` and
`drop_page_cache` **keeps** any shard that appears there, reporting `(dropped, failed, kept_mapped)` —
`57 dropped, 0 kept` on the live run (nothing maps a GGUF when one backend runs). Unit-tested by
`mmap`ing a temporary `.gguf` and asserting it is detected and kept. The remaining exposure is honest
and documented: a *device-side* copy (`mlock` weights live in a Vulkan0/ROCm buffer, not in maps) is
not visible to that check, so a live `mlock` backend on another instance loses its file pages — a
re-read, not a fault (measured: bge-m3 was resident throughout and kept serving).

**D70 (2026-11-16, operator decision) — the SD borrow stays **B1**, and the road back to **B3** is written
down before it is needed.** P6.1 shipped as B1 (`lock_owned()` → a `PoolBorrow` that travels into the
render's response body), and the operator confirmed that shape with one condition: *if anything turns out
to be unstable or uncomfortable, the switch to B3 must be a documented, small step* — not a rediscovery.
The trigger, the exact change, and the acceptance test are in
`agentic-state/SD_POOL_BORROW_TASK.md` §6b ("the B3 escape hatch"); in one line: **B3 = the same borrow,
held until the child reports idle instead of until the response body ends**, which needs
`StableDiffusionServiceInPort` (or the config runner behind it) to signal "job done" — the one thing B1
cannot see when a client drops its stream (§29e).

**D78 (2026-11-18, operator decision "both: yes") — B3 taken: the SD borrow now lives until `sd-cli` exits.**
§29e was measured the same day and answered the open question the bad way: a dropped SSE body does **not**
kill the child, so B1 released the pool while the renderer ran, a chat request loaded a 25 GiB model next
to it and the **render died** with no output (§35.1 carries the numbers; same-size control alone: 96 s,
complete). That is B3 triggers 1 and 3, so the escape hatch in `SD_POOL_BORROW_TASK.md` §6b was taken as
written:
1. `StableDiffusionCppConfig::run` returns `(Receiver<StableDiffusionEvent>, JoinHandle<()>)` — the handle
   resolves when **the child is gone** (waited, killed, or failed), which is the job-idle signal;
2. `StableDiffusionConfigRunnerOutPort` gained `await_job_idle()`, implemented in the adapter next to the
   per-job config, and `DefaultStableDiffusionService::process_prompt` moves the `PoolBorrow` into a task
   that awaits it — **the response body no longer owns the borrow**;
3. acceptance tests (in `defaultstablediffusionservice.rs`): a dropped body keeps the pool borrowed until
   the child exits, an aborted render releases it only then and exactly once, and a job that never starts
   releases it with the error.
Verified live with the same probe that killed the render under B1: 97 one-second samples, **0 in which
`sd-cli` and `llama-server` were alive together**; the chat request that arrived mid-orphan waited
**87.9 s** (the render's remaining 82.4 s) and then answered `200`, and the render **completed** instead
of dying. What B3 does not fix: the `min_tokens` save gate (§35.2), the other configs (§35.3), two
gateways sharing ports (AGENTS §1 rule A) and the `steps`/`cfg_scale`/`guidance` DTO defect (§35.3b).

**D71 (2026-11-16, operator decision) — `slots.count` stays at S=1; S>1 is a feature, not a switch.**
`--parallel` is `1_u8` (`main.rs`), save/restore is always `id_slot = 0`, and the profile table is
multiplexed onto that one live slot by save → restore — so `docs/preview-v2/host-policy.json`'s
`slots.count: 2` is documentation, and stays documented as such. Measured price of S=2 (104 GiB MoE,
`-c 262144`, `agentic-state/SLOTS_VS_PROFILES.md` §2): 22.0 → 17.84 t/s per stream, aggregate 35.67,
and `n_ctx_per_slot` halves to 131072. If it is ever built, it is its own step sequence — expose
`parallel`, pin `id_slot` per profile, extend the blob name (or prove profile↔slot), *then* raise
`slots.count` — with the acceptance in `SLOTS_VS_PROFILES.md` §4.3.

**D72 (2026-11-16, operator decision) — a stream-key registry, if it is ever built, is keyed by
**profile**.** The open question in the OPEN line below has been "slot, profile or
`X-Conversation-Id`"; the answer is the profile (`p0`, `p1`, …): it is the identity the KV blobs are
already persisted under, it is what the routes already address (`/slot-n/…`), and it is the only one of
the three that does not invent a fourth notion of "who owns the slot". `X-Conversation-Id` stays what it
is today — a *resume hint* the client attaches, never a server-side owner. The registry itself is still
**not built** (nothing changes today; this only fixes the shape so a future implementation cannot pick a
third answer).

**D73 (2026-11-16, operator decision: "its own verified pass") — the catalogue folds to aliases, and the
fold is proved rather than reviewed.** 99 files became **51**: 48 files whose *entire* difference was
`request-defaults` are now alias entries of 26 agents, with `fold_alias_configs.py` (project root) doing
the work and refusing anything it cannot prove. The rule is the loader's own
(`staticmodelconfig::AgentAlias`: an alias may carry `request-defaults` and nothing else), plus the
asymmetry of `RequestDefaults::merge_over`: an alias's keys win, but a key the **keeper** sets and the
alias does not would be inherited — something a standalone file never did. So a group folds exactly when
one of its *file agents* sets a subset of the keys every other name in the group sets (in practice the
bare name without `reasoning`/`reasoning-effort`); such a group has a keeper, and every alias then
reproduces its own effective defaults exactly. 99 files → 51, 0 groups refused under that rule.

Why the "52 files → 27 groups" figure from D66 was optimistic: a first, stricter rule (every name sets
every key the group uses) refused **20 of 26** groups — the bare name of each family sets fewer keys
than its `-thinking`/`-non-thinking`/`-low`/`-medium` siblings. The correct keeper rule folds all of them
without changing a single effective value.

**Two oracles, both green.** (1) `fold_alias_configs.py` builds `name → (process configuration, effective
request-defaults)` from the catalogue before and after (and from an in-memory simulation before it writes
anything) and exits non-zero on any difference: **106 names, 51 files, identical map**. (2) The live
frozen API: a gateway booted on the spare ports with `--no-chatui-model-ensure` (loads no weights) answers
**the same 591 `/v1/models` entries** — ids, `meta`, capabilities — before and after, compared as sets
with only the `created` timestamp excluded; `loaded 51 usable agent configuration(s)` in the log.
Gates after: `cargo test --release --workspace -- --test-threads=1` (152 + 13 + 43 + 24 (+1) + 13) and
`cargo fmt --all --check` clean.

**What the fold changes for a human** (the reason D66 deferred it): a file now owns several names, so
`git log -- staticmodelconfig/static_config_files/<file>.json` no longer tells you who touched one
variant, and a notification/ownership rule keyed on files now points at the keeper. Names, ids, process
groups and request defaults are unchanged — that is what the two oracles prove. Reverting is a
`git revert`; re-running the script on an already folded catalogue is a no-op (0 files to fold, because
aliases are not files).

**D74 (2026-11-16, found by D73's live check) — the 12 gemma agents lose their MTP draft, because on
this build it aborts the process.** Those agents carried `model-draft: …/MTP/gemma-4-*-MTP.gguf`, which
makes llama.cpp create a `LLAMA_CONTEXT_TYPE_MTP` context; `llama_batch_ext_select_n_embd_state` then
requires a state embedding for every batch (`n_embd_out()`), and the server path used here supplies none,
so the first decode dies on `GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding")`
(`src/llama-graph.cpp:232`, build b12315). Measured both ways: with the draft — three spawns, three
asserts, zero answers; without it — one load, 7.37 t/s, `Four` / `4` answers, 0 asserts. All 12 files
had it, so **none of the gemma agents could serve a token**, and nothing noticed because they had never
been exercised since the catalogue re-derivation (`docs/unreviewed-areas.md` §31.1 — "only four agents
were exercised"). Removed rather than worked around: MTP speculation is a speed feature, and a dead agent
is not. Re-add `model-draft` when the backend supports MTP drafts; the field is one line per agent.
Verified: `/v1/models` is still the same 591 entries (the draft is not part of the payload), and the
three names of the folded gemma agent answer.

**D75 (2026-11-16, operator decision: option B) — aliases of one configuration share one process, and the
answer names the model that was asked for.** The process identity is `group_key()` (which by D56 excludes
`--alias`/`--api-key`), so the §9 case table and `wait_until_served` now compare group keys instead of the
whole `LlamaCppRunConfig`. Before that, naming an alias whose *payload-only* defaults differed
(`temperature`, `reasoning-effort`, …) looked like a model switch: save → stop → reload → restore.
Measured 2026-11-16: `qwen3.8-27b-thinking-ud-q4-k-xl` and its `-low-thinking` alias (differing only in
`reasoning-effort`) now answer from **one spawn, zero kills**, and the log says `alias switch without a
restart: '…-low-thinking…' is served by the running process for '…thinking…' (same configuration group)`.

Why it is safe: everything that reaches the argv is in the group key. The fields that differ between such
aliases are payload defaults only — `D56` removed the seven sampling flags from the spawn line, and
`chat_template_kwargs`/`reasoning_effort` were never in it; the gateway injects them per request through
`apply_request_defaults`. `reasoning`/`reasoning_budget` **are** process flags (llama.cpp has no other
way), they **are** in the key, and so `gemma-4-12b-it-thinking` vs `-non-thinking` keeps its two
processes — that reload is correct, not a regression (verified: the spawn lines differ by
`--reasoning on` vs `--reasoning off`, which is in both the argv and the key).

The answer's `model` field: llama.cpp reports its own `--alias` for chat completions
(`oaicompat_model = meta->model_name`), so the gateway rewrites it to the requested alias — **for
non-streaming responses only**. The SSE body stays byte-for-byte upstream's (resumable streams, D42/P4:
`resumable_streams_are_not_byte_perturbed`), so a *streamed* answer still carries the process's first name
in its chunks. That limit is stated in `docs/unreviewed-areas.md` §39; a per-chunk rewrite would trade a
cosmetic field for that invariant.

**D76 (2026-11-17) — the tracked chat model survives a restart (P5.6).** `KvSlotState.chat_model_alias`
(D44) is persisted as `<kv-dir>/chat_model.json` (since B1c: `<cache root>/chat_model.json`, see the
amendment at the end of this entry) — written on every successful chat-route activation,
removed on the forget path (an alias that no longer resolves), restored at startup **only while the
name still resolves** (a file left behind by a renamed/retired agent is ignored and overwritten by the
first activation, never a pin). The name is one the §12 sweep structurally ignores — the sweep matches
only `*.slot` / `*.manifest.json` byte-level, and a test plants `chat_model.json` next to the blobs and
sweeps it away-less. Persistence follows D30: off for the run when the store is off.

**B1c amended its location (2026-11-20).** The store directory is the **engine's** now, and the gateway
must not write into it, so the tracked model lives in the gateway's own state directory:
`<cache root>/chat_model.json` (the `--kv-cache-root` root, one level above `<root>/llama-cpp`). The
sweep can no longer see it at all, which is stronger than the old "the sweep ignores this name" rule.
Measured live: a chat completion recorded
`{"alias":"qwen3.8-27b-swift15-gsq-rco-iq3-cq8-max"}` at `~/.cache/mai-server/chat_model.json` and
nothing in `~/.cache/mai-server/llama-cpp`. Consequence accepted: a deployment upgrading across this
change forgets its tracked model once and falls back to `DEFAULT_LLM`.

**D77 (2026-11-18, operator decision) — `ngram-simple` is enabled on the mlock 104 GiB agent only.**
`qwen3.8-flash-next-ud-q4-k-xl-262k-cq8` carries `spec-type: ngram-simple`; the two cpu-moe siblings do
not, and that asymmetry is measured, not stylistic:

| arm (104 GiB Flash-Next, ctx 262144, production argv) | prose | structured | prefill |
| --- | --- | --- | --- |
| mlock, Vulkan — no spec | 21.87 | 21.85 | 135.5 |
| mlock, Vulkan — `ngram-simple` | 21.84 | **35.49** | 137.3 |
| cpu-moe 16 GiB, ROCm — no spec | 15.90 | 16.68 | 79.0 |
| cpu-moe 16 GiB, ROCm — `ngram-simple` | **13.79** | **13.81** | 77.2 |

On the mlock arm the gain is +62 % on structured text at no cost on prose (acceptance 0.8798). On the
cpu-moe arm the same flag **costs 13–17 % and never drafts** — the log carries no `draft acceptance`
line at all, i.e. speculation did not engage, so the flag was pure overhead. It is lossless either way
(drafted tokens are verified), so leaving it on would have been safe but slower. Consequence for anyone
re-measuring: **Vulkan cannot run the 16 GiB cpu-moe cache at all** (`failed to allocate buffer for MoE
cache`, `Requested buffer size exceeds device buffer size limit`, 4.5 GB) — the cpu-moe agent is a
ROCm-desktop shape (KB §12.2), and that is where it was measured.

**D79 (2026-11-19, operator decision) — `DEFAULT_LLM` replaces `DEFAULT_CHAT_LLM`, and the chat
surface owns its own switches.** "There is a default model" is an API-side concept that stays; "the
default *chat* model" dies with the chat surface. So the constant and its env var are renamed
`DEFAULT_LLM` / `DEFAULT_LLM` (operator's `.env` and README updated — a config-surface change, hence its
own commit), `get_default_languagemodel_alias()` keeps resolving env-else-constant, and the chat route's
fallback chain is unchanged (`/model` command → tracked alias → `DEFAULT_LLM`). The two deployment
switches that existed only for the chat UI — `skip_chatui_model_ensure` and `serve_chatui_pwa_service_worker`
— left the shared `ApplicationConfig` trait for a `ChatUiOptions` value passed into
`application::chat_router(...)`, so nothing chat-specific is visible to the services any more.

**D81 (2026-11-24) — the catalogue gains Inkling 2 Mini, and it is the first profile that needs a newer
engine than the rest.** Unsloth ships the same weights twice: the root `*.gguf` files are their **own**
layout (`general.architecture: inkling2`, `loop.core_start/core_end`, `block_count 48` with only 24
physical blocks and no `blk.N.loop_msg_query`), which mainline llama.cpp cannot load; the
`Mainline_Support/*.gguf_file` files hold the same bytes in the **`inkling2_loop`** layout mainline reads
(`block_count 24`, `loop.start/end/count/gate_rank/varying`, 744 tensors including
`blk.6..17.loop_msg_query` `{2304,4}` and the q/k/v/ffn `ctrl_down|gain|forget` pairs). That layout needs
upstream #32694 *and* #32704 — without the latter the second and third pass through the looped layers
lose the per-expert NVFP4 scales, and unsloth measures perplexity 130 instead of 7.65. The engine is
therefore **`af5c58347f` = build 12679** (`build_vulkan_versioned.sh --no-fetch af5c58347f` →
`build-vulkan-af5c58347f`, recorded in `builds.csv`), adopted by **this profile only**: 122 commits of
Vulkan/OpenCL movement across the other 49 profiles is its own measured pass, not a side effect of
adding one model.

Its numbers are measured, not derived (§42): `memory-gib: 29` is the `MemAvailable` a full start consumes
(116.42 → 87.88 = 28.54 GiB, D67), weights sit in `Vulkan0 model buffer size = 20913.27 MiB` under
`--load-mode mlock` with 49/49 layers offloaded, and the KV is `non-SWA 262144 cells = 4352 MiB` plus
`SWA 1536 cells = 127.50 MiB`. **The SWA cache is 1536 cells at any context** — 40 of the 48 cache slots
are windowed at 1024, so only the 8 full-attention slots pay for context, 2.1 GiB between 131072 and
262144 — and pp/tg measured identical at equal prompt length on both windows (262144: 274.29/218.78/
167.86 pp and 15.23/14.50/13.48 tg at ~12k/24k/49k positions; 131072: 274.13/219.41/169.78 and
15.40/14.92/13.60). So one profile at ctx 262144 with the `-large`/`-moderate` aliases covers both
windows, and the context flag costs memory and headroom, not speed.

Sampling is unsloth's own (`temperature 1.0, top-p 1.0, top-k 0, min-p 0.0`), `vocab-type: 2` (a gpt2
BPE tokenizer with `tokenizer.ggml.pre = inkling2`), vision is on (`mmproj-F16.gguf`,
`projector_type inkling2v`) and the `reasoning-effort` aliases feed the template's own `effort_map`
(none 0.0 / low 0.2 / medium 0.7; unset is 0.9).

**D82 (2026-11-24) — the onboarding procedure becomes a document, the backend choice becomes a
measurement, and a build-adoption pass is queued.** Three things came out of D81 being checked after it
shipped.

*The file was renamed* `Inkling-2-Mini-UD-Q8_K_XL.gguf_file` → `.gguf` (operator: "rename, more
consistent"). The odd suffix was unsloth's listing convention — "so that tools listing this repo do not
mix the two layouts", their README tells you to rename after download — and the loader never reads
extensions, so keeping it bought nothing and cost a path that looks wrong. What identifies the file is
`general.architecture: inkling2_loop` plus its 744 tensors, and that is what a profile must be pointed
at; the load was re-verified after the rename (613 ids, `n_ctx_slot = 65536`, 200, `CLEAN`).

*The backend choice is measured, not inherited.* `build_rocm_versioned.sh --no-fetch af5c58347f` produced
`build-rocm-af5c58347f` (build 12679) so the same model could be benched on both stacks with identical
flags and one variable per run, on the **live desktop** (31 processes on `/dev/dri/renderD128`), at
`-d 24576`: Vulkan `mlock` 199.96 / 200.26 / 191.12 pp and **15.38** tg; ROCm `mlock` 133.12 / 130.16 /
122.19 and 12.16; ROCm `-lm none` 133.84 / 129.93 / 121.76 and 11.69. **Vulkan wins 1.55× prefill and
1.27× decode, so D52 holds for this model.** Two inherited claims shrink: ROCm's historical fast path
(`-lm none`, which beat Vulkan on the 104 GiB MoE) is not faster here, and ROCm does not hang at context
init for a 21 GiB model — D64's hang belonged to `mmap` + GPU experts at 104 GiB, not to the backend.
The device capability lines bound the quants: Vulkan `fp16: dot2 | bf16: 0 | fp4: 0`, ROCm
`gfx1151, VMM: no, Wave Size: 32` — no FP4 and no bf16 cooperative matmul anywhere, so the 40 NVFP4 and
330 BF16 tensors are dequantized on both paths.

*Memory was re-measured where it matters*: live-desktop `MemAvailable` consumption is **26.70 GiB** at the
`-large` alias (ctx 131072) and **30.10 GiB** at `-moderate` (ctx 65536), against 28.54 GiB on a quiet
box. The declaration stays **29** and is read as the upper side of that spread, because the guard is a
refusal threshold. Gateway-side speed with a warm prefix: pp 257.68 / tg 14.11 on an 11 573-token prompt,
then tg 14.81 with 11 057 tokens cached; pp 287.38 / tg 14.89 on a 2 022-token prompt at ctx 65536.
Depth belongs in the number: the same Vulkan run at `-d 8192` is 257.57 pp / 16.21 tg.

The procedure, the harnesses (`tools/probes/gateway-load-probe.sh`, `tools/probes/bench-build.sh`,
`tools/probes/mkpayload.py`) and the learnings are written up in
[`docs/model-onboarding.md`](model-onboarding.md). **Queued, not run (operator 2026-11-24):** the
catalogue-wide build-adoption pass — each of the other 49 profiles' captured argv benched on
`b94959a64d` (12557) against `af5c58347f` (12679), pp/tg at a realistic depth plus the `MemAvailable`
delta, and only then `backend.config.executable` repointed in bulk. dspark drafting for inkling is
dropped as not relevant (same message).

**D83 (2026-11-30) — the latest upstream build (12855, 9a278b02b), adopted for the two named
profiles only.** Built via `build_vulkan_versioned.sh --no-fetch 9a278b02b…` →
`build-vulkan-9a278b02b8` (build 12855). Not a catalogue-wide pass: the other 49 profiles stay on
12557, and the queued operator task (capture argv → bench → `apply_profile_configs.py`) is
unchanged.

*Ternary Bonsai 2.5 27B (first profile of the `qwen35` family)* ships as
`ternary-bonsai-2.5-27b-q2-0-mtp.json` — 7.4 GiB Q2_0-mtp + 0.9 GiB mmproj, `mlock`, ctx 262144,
`spec-type: draft-mtp` / `spec-draft-n-max: 3`, `memory-gib 28` (measured delta 27.75–28.10 GiB,
warm 28.10), multimodal (`loaded multimodal model`), vocab-type 2. Decode via the gateway: 33.08 t/s
first request / 28.57 t/s warm, `draft_n` 110–113, `draft_n_accepted` 89. Reasoning model — thinks by
default; content arrives in `reasoning_content`. The name must not end in `-<digits>` (the alias
parser reads the last `-`-part as the ctx-size suffix; `…-0` parses as a custom 0-token context).
Note the profile name carries no ctx hint: the ctx comes from `runtime.ctx-size` and the alias is
just the process identity. Known: `cache_reuse is not supported by multimodal, it will be disabled`
(same notice as every multimodal profile — the default 256 is silently dropped).

*Kolibri 1.1 is NOT supported by 12855.* The merged `kolibri1.cpp` creates
`blk.N.ffn_gate_inp.weight` for every layer with no dense-prefix handling; the published Q8_0 has
2 dense layers (`blk.0/1.ffn_gate/ffn_up/ffn_down`) + 48 MoE layers. Verified at load:
`check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' not found`, and the gateway answers a load
failure then 4-in-a-row deaths. The Aleph-Alpha card asks for PR #32891 (open, +979/−105,
hirschsn:sh/kolibri-1.1). Building an unmerged PR is not done unattended — this is the open item,
not a config. `docs/unreviewed-areas.md` §43 lists what remains.

*qwen3.8-flash-next-ud-q4-k-xl-262k-cq8 moves to 12855/Vulkan.* Old: ROCm 12557 tg 14.20 t/s
(pp 299.49/297.04/285.35); new: Vulkan 12855 tg **20.93 t/s** (+47 %), pp 343.42/327.39/321.32
(+14–18 %) at `-d 24576`, identical flags (mlock, q8_0/q8_0, fa on, b 2048 ub 512, ngl 99).
`backend.config.executable` repointed; everything else kept (cache-ram 2048,
`per_layer_token_embd=CPU`, `memory-gib 111` — re-measured on the new build: 111.89 GiB consumed,
~10 GiB spare at the deep ctx, the same cold-box envelope as the shipped config).

*qwen3.8-27b-swift15-gsq-rco-iq3-cq8 does NOT move.* tg 13.52 → 13.46 t/s (within noise), pp
239.61 → 239.02 / 232.93 → 231.64 / 225.13 → 224.43 (<1 %). The Vulkan-over-ROCm and build claims
from D82/D52 hold; keeping it on `build-vulkan-b94959a64d` (12557) is the honest call.

**D84 (2026-11-30, operator decision) — the default chat model is `ternary-bonsai-2.5-27b-q2-0-mtp-max`.**
`.env` `DEFAULT_LLM` moved from `qwen3.8-27b-swift15-gsq-rco-iq3-cq8-max` to the D83 profile with the
`-max` suffix (= ctx 262144, the slot's `runtime.ctx-size`; D19 transport). Safe as a *desktop*
default per D54: the declared footprint is 28 GiB — well under half of 124.9 GiB — and the guard
passes at the run.sh reserve of 6 GiB (measured on a spare-port instance: `needs 28 GiB + 6 GiB
reserve; MemAvailable 116.7 GiB - ok`, document route 200 in 3 s, `/props` `model_alias
ternary-bonsai-2.5-27b-q2-0-mtp-max`, `model_ftype Q2_0`, teardown CLEAN, memory returned). Remember
it is a reasoning model: answers arrive in `reasoning_content` (D83), and `cache_reuse` is dropped by
multimodal. The persisted tracked model (`~/.cache/mai-server/chat_model.json`) already carries the
same alias, so the fallback chain (`/model` → tracked → `DEFAULT_LLM`, D44) agrees immediately.

**D85 (2026-11-30, operator decision) — kolibri 1.1 ships, on a build of the unmerged PR #32891.** The
D83 line said "building an unmerged PR is not done unattended"; the operator then asked for exactly
that, so the rule is now narrower and written down: a PR build is allowed **for one named profile**,
when it is recorded, and it must be migrated to mainline the day the support merges.

*Mechanism, none of which disturbs the other 51 profiles.* The PR head
(`hirschsn/llama.cpp` `sh/kolibri-1.1`, `5f4d222898ddb12cf581edf1b7e841d80e0b2e17`) is fetched into
`refs/forks/hirschsn/kolibri-1.1` — a ref only, no branch, `HEAD`/`master` untouched — then built by the
versioned script into `build-vulkan-5f4d222898` and `build-rocm-5f4d222898` (`b12572-5f4d22289`).
Only `kolibri-1.1-q8` points at the Vulkan tree; nothing else in the catalogue changed.

*Backend: Vulkan.* Measured with `tools/probes/bench-build.sh`, same flags
(`-ngl 99 -lm mlock -fa on -b 2048 -ub 512 -ctk/ctv q8_0 -t 16`): depth 0 Vulkan 984.15 pp / **37.28** tg
vs ROCm 900.29 / 29.96; depth 2048 Vulkan 1005.30 / **34.42** vs ROCm 1002.39 / 28.57; depth 8192 Vulkan
667.93 / 31.03. Prefill parity, decode +20 % — and the PR adds no ggml-vulkan code (`GGML_OP_ROUND_NVFP4`
lands in CPU/CUDA/Metal; ROCm compiles ggml-cuda), so the Vulkan tree is the plain upstream Vulkan stack.

*Profile* `kolibri-1.1-q8`: 80 GB Q8_0 (74.6 GiB), `mlock`, ctx 262144, `memory-gib 80` (measured
`Vulkan0 75911.77 MiB + Vulkan_Host 332.03 MiB`, `MemAvailable 116.05 → 36.79`, ≈79.3 GiB), request
defaults from the card (temp 1.0 / top-p 0.99 / top-k 128), `vocab-type 2`, completion only. At ctx 131072
the buffer is identical — sparse attention and K/V sharing keep the cache cheap. Gateway acceptance on
spare ports: `http 200`, 64 completion / 9949 prompt tokens.

*The migration is a standing obligation, not a note.* `data/forks.tsv` (skill) records the marker
`src/models/kolibri1.cpp:n_layer_dense_lead`; `fork-check.sh` runs first in every update cycle and
answers `MAINLINE-READY` (exit 3) when `origin/master` carries the commit or the marker, which blocks
the cycle until the profile is repointed, the row deleted and the fork trees archived. Verified in both
directions on 2026-11-30 (simulated-merged → rc 3 with the migration commands; live → rc 0).

*Build lifecycle.* Versioned trees are now book-kept by `builds-audit.sh` (`data/build-status.tsv`:
IN-USE = referenced by a catalogue executable, a `forks.tsv` commit or a running backend) and
`--archive` **moves** unreferenced trees to `/data0/inference/llama.cpp-archive/` (sibling directory, no
catalogue path reaches it), one row per move in `data/build-archive.tsv`. Nothing is deleted by the
tool — the maintainer removes them later. First run: 3 trees, 1.6 GB (`build-vulkan-dd6b945be2`,
`build-rocm-dd6b945be2`, `build-rocm-af5c58347f`), 0 references, verified by grepping the catalogue for
the archive path.

*Also measured this cycle, not adopted:* `ternary-bonsai-2.5-27b-q2-0-mtp` and `kolibri-1-q8` on
`808d1fed52` (12863) — bonsai 22.07 / 35.30 t/s vs 21.83 / 34.15 (+1.1 %, gate passed) and kolibri-1
1044.29 / 39.83 vs 1044.92 / 39.14 (parity) — both repointed; the six remaining named targets have no
row on 12863 yet (`docs/unreviewed-areas.md` §45).

**D86 (2026-11-30, operator decision) — a profile filters what `/v1/models` advertises; routing is
unchanged.** The list is discovery, not an authorization gate: an unlisted variant is still served
when a client asks for it by id. New optional key `listed-variants` on the profile **and** on each
object-form alias (`{ "name": …, "listed-variants": [...] }`):

* ~~**absent** = every hint up to the configured maximum (today's behaviour)~~ — **superseded the same
  day by D87: absent = nothing**;
* `[]` = nothing for that name (D87 made this the default too, so both spellings agree);
* a non-empty list = exactly those spellings, in file order, advertised as `<name>-<entry>`.

Per name, not inherited — an alias with `[]` is unlisted while the profile keeps its own entries.
Entries are the same vocabulary the request suffix uses (`min`/`tiny`/`small`/`moderate`/`large`/
`max` or a positive number), parsed by `ContextSizeAwareAlias::parse_variant` — exactly the route a
client takes — so an entry that validates also resolves. The id keeps the operator's spelling
(`131072` stays numeric rather than being re-rendered as `large`); bad entries are warned about once
at load and skipped. The filter is `LoadedProfile::advertised_model_ids`, computed once into the
cached `ModelList`; `get_models()` no longer walks a fixed ladder of sizes. Motivation: 625 entries
served for the catalogue on 2026-11-30, which buries every client's model picker. Contract note: the
payload stays additive (§3.1) — nothing is removed, a hidden variant is simply not listed.

**D87 (2026-11-30, operator decision) — the default is *nothing published*: the list opts in.** D86 had
tolerated the flood for whoever did not edit a file; the operator's call is the other way round ("make
empty lists as defaults for now, I will opt-in what I need"). So `listed-variants` is a plain
`Vec<String>` with `#[serde(default)]` on both the profile and the object-form alias: **an absent key and
`[]` are the same thing**, and a profile that lists nothing publishes nothing. Consequences, all
deliberate:

* `/v1/models` now answers an **empty list** (and `?names-only=true` an empty string) until a file opts
  in — that is the point: the operator curates, the catalogue does not speak for them.
* **Serving is unaffected.** The alias is resolved from the catalogue, never from this list, so chat,
  slots, `/model`, KV save/restore and the chat-UI ensure all keep working with an empty list.
* The fixed ladder of context sizes is gone from `advertised_model_ids`; publishing the old six entries
  for a name is now an explicit `["min", "tiny", "small", "moderate", "large", "max"]`.
* A legacy flat file (converted in memory) also publishes nothing.

**D88 (2026-11-30, operator decision) — kolibri-1 is deprecated and gone; kolibri-1.1 gains a `-cq8`
sibling.** The operator's words: "let's remove kolibri-1 (NOT 1.1) completely, it is now deprecated".
Both `kolibri-1` profiles are deleted from the catalogue (`kolibri-1-q8` on `build-vulkan-808d1fed52`,
`kolibri-1-q8-cq8` on `build-vulkan-b94959a64d`), which leaves 51 profiles: **48 Vulkan / 3 ROCm**, 43
on the shared `b94959a64d` stamp, and `808d1fed52` referenced only by `ternary-bonsai-2.5-27b-q2-0-mtp`
(the book-keeping in README and the skill's `inventory.sh` output follow the catalogue, not the other
way round). `kolibri-1-q8` appears in D60/D66 rows and in the R5 evidence — those stay as history.

*New* `kolibri-1.1-q8-cq8` follows the catalogue's `-cq8` convention exactly (a sibling file, not an
alias): same GGUF, same `build-vulkan-5f4d222898`, same `mlock` and ctx 262144 and request defaults,
plus `cache-type-k/v: q8_0` and `memory-gib 78`. Measured 2026-11-30 on the production argv (captured
in `archive/evidence/argv_kolibri-1.1-q8.txt`), spare backend port, the model's page cache dropped
first, one arithmetic difference between the arms:

| arm | `MemAvailable` | KV allocated | model buffers |
| --- | --- | --- | --- |
| f16 (as shipped in `kolibri-1.1-q8`) | 117.03 → 38.18 GiB, **delta 78.85** | 100.00 MiB (1280 SWA cells, 40 layers) + 2048.00 MiB (262144 cells, 4 layers) | `Vulkan0 75911.77 MiB` + `Vulkan_Host 332.03 MiB` |
| `q8_0` KV (new `-cq8`) | 116.86 → 39.53 GiB, **delta 77.33** | 53.12 MiB + 1088.00 MiB | same weights, plus `init_rotation` ≈3.4 MiB |

So the q8_0 KV cache is worth **~1.0 GiB** here, not the ~11 GiB it is worth on `kolibri-1`: this
architecture is SWA+sparse (`llama_kv_cache_iswa`, 40 of 51 layers in a 1280-cell window, 4 dense
layers sharing K/V), which is why D85 saw "identical buffer at ctx 131072". `memory-gib 78` is the
measured delta rounded up, the same convention as `kolibri-1.1-q8`'s 80 against its 78.85. Load took
34 s, `offloaded 51/51`, `Vulkan0` (device buffer, robust) — and the build logs
`cache_reuse is not supported by this context, it will be disabled`, so `--cache-reuse 256` is
inert on this architecture (kept in the argv because it is the shared default).

**D89 (2026-12-04) — two Inkling-2-Mini profiles ship, both on the `build-vulkan-ee4671584c` build, listed as `max` only.**

* `inkling-2-mini-gsq-rco-iq3-cq8` — ISTA-DASLab's IQ3_S GGUF (10.63 GiB, 26.07 B) + its mmproj + its DSpark draft
  (`dspark-Inkling-2-Mini-BF16.gguf`, block_size 8, no confidence head), `spec-type: draft-dspark`,
  `spec-draft-n-max: 7` (block_size 8, `sample_from_anchor: false` → n_draft_max = block_size − 1 = 7).
- `inkling-2-mini-uncensored-ad-q4-k-cq8` — AtomicChat's Uncensored AD Q4_K (15.38 GiB) + its mmproj, no draft.

Both: `ctx-size: 262144` (the `-max` suffix), `load-mode: mlock` (shard set fits pinned), `memory-gib` = the measured
MemAvailable consumed (22 and 24), `q8_0` KV, `vocab-type: 2`, `completion` + `multimodal`, `listed-variants: ["max"]`
(the sibling `inkling-2-mini-ud-q8-k-xl-cq8` shape). Both serve through the gateway (http 200, non-zero completion);
the dspark profile shows `draft_n 81 / accepted 49` and `33–39 t/s` against the 0-token baseline.

**Backend choice: Vulkan.** The one ROCm tree that existed (`build-rocm-5f4d222898`, b12572) cannot load
`inkling2_loop` ("unknown model architecture"); the versioned build for the target sha was run and
`build-rocm-ee4671584c` (b12949) measures **Vulkan wins both models**: gsq-rco pp512 441.16 vs 273.85 (1.62×),
tg128 31.07 vs 23.50 (1.32×); uncensored-ad pp512 423.90 vs 274.70 (1.54×), tg128 27.32 vs 19.99 (1.37×) at
depth 24576. `mlock` everywhere (both shard sets fit pinned; mmap+GPU-experts is not a candidate here).

**D90 (2026-12-07) — `qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8` joins the catalogue on `build-vulkan-59b716523f`.**
AtomicChat's `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (38.58 GB, 1 shard, `qwen4exp`, 41 layers,
`n_ctx_train` 1048576, 56.4 B params) with unsloth's `Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf` projector
(902.8 MB). Shape follows the `-cq8` convention exactly (the `inkling-2-mini-uncensored-ad-q4-k-cq8`
sibling): `ctx-size: 262144` (the `-max` suffix), `load-mode: mlock`, `q8_0` KV, `vocab-type: 2`,
`completion` + `multimodal`, `listed-variants: ["max"]`, request defaults `temp 1.0 / top-k 20 /
top-p 0.95 / min-p 0.0` (the GGUF's own `general.sampling.*` and the unsloth Qwen4 recommendation).

**The build is pinned to `59b716523f` (b12973) because it is the only tree that carries the `qwen4`
architecture.** Verified by string-scanning each pinned `libllama.so`: `build-vulkan-59b716523f` lists
`qwen4` *and* `qwen4exp`; `build-vulkan-ee4671584c`, `build-vulkan-5f4d222898` and
`build-vulkan-08dc1cea9e` list only `qwen4exp` (no plain `qwen4`). The model's `general.architecture`
is `qwen4exp`, so any of those four would load it — but `59b716523f` is the tree the rest of the
current catalogue already pins (flint, inkling-ud, byteshaped, gsq-rco, swift15, flash-next,
ternary-bonsai), so pinning here adds no new build identity. The `qwen4` model class was added by
PR #33626 (`74e7f4465 model: qwen4`), which `git merge-base --is-ancestor` confirms is in
`59b716523f` but **not** in `ee4671584c` — so this profile would *not* load on the Inkling build.

**`memory-gib: 52` is an estimate, not a measurement.** The 38.58 GB Q4_K_M weights plus the ~0.9 GB
projector, q8_0 KV at ctx 262144 on a `qwen4exp` hybrid (the DSA/indexer + SSM layers do not all pay
dense KV), and compute/graph buffers. The real number is the `MemAvailable` delta of a gateway load at
ctx 262144 on this box, which has **not** been run (see `unreviewed-areas.md` §47). Until then the
declaration is the conservative placeholder; the memory guard will refuse a start that does not fit,
which is the safe failure. `mlock` is correct here: the shard set (38.58 GB) fits pinned, so there is
no `mmap`+GPU-experts refusal to worry about.

**No speculative draft.** The repo ships `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) and an
`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (21.8 GB), but neither is wired: the AtomicChat model
bundles its own `nextn` MTP tensors inside `blk.40` (verified — `llama-gguf` lists
`blk.40.nextn.{eh_proj,enorm,hc_head_*,hnorm}` and the loader logs them as *unused* because no draft
is loaded), and a separate draft file would need `spec-type: draft-mtp` + `model-draft` measured
against this build. Left out deliberately; a future step can add it as a sibling or an alias.

**The mmproj loads and the model answers.** Verified on the spare port 11997 with
`build-vulkan-59b716523f/bin/llama-server --model …AD-Q4_K_M.gguf --mmproj …mmproj-BF16.gguf --jinja
--ctx-size 4096 -ngl 99`: `loaded multimodal model`, `modalities {vision:true, video:true}`,
`chat_template_caps` advertises `supports_tools`, `supports_reasoning_effort`,
`supports_preserve_reasoning`, and a 1-token generation completed (42.4 t/s prompt eval). The loader
logs 30 `unused tensor` warnings, all `blk.40.*` — the `nextn`/`hc_`/`indexer` tensors of the final
block that the `qwen4exp` path does not consume without a draft; they are inert, not errors.

**D91 (2026-12-07, operator decision) — the default chat model is `qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8-max`.**
`.env` `DEFAULT_LLM` moved from `ternary-bonsai-2.5-27b-q2-0-mtp-max` (D84) to the D90 profile with the
`-max` suffix (= ctx 262144, the slot's `runtime.ctx-size`; D19 transport). Safe as a *desktop*
default per the standing rule (never a model whose footprint exceeds ~half of RAM): the declared
`memory-gib` is 52, well under ~62 GiB, and the run.sh reserve of 6 GiB passes at the box's usual
~117 GiB `MemAvailable`. The operator measured it live and called it "super fast". The persisted
tracked model (`~/.cache/mai-server/chat_model.json`) already carries the same alias from that live
use, so the fallback chain (`/model` → tracked → `DEFAULT_LLM`, D44/D76) agrees immediately and the
next restart resumes on it without a switch. Remember it is multimodal (`completion` + `multimodal`,
vision + video via the BF16 projector) and ships **without** a speculative draft (D90). The hardcoded
`DEFAULT_LLM` const in `gw-server/src/lib.rs:40` stays as the historical no-`.env` fallback (D84 did
not touch it either); `.env` is the deployment default and is gitignored — production runs from a
different checkout (`/data0/dev/rust/mai-server`), so applying this there is the operator's restart call.

**D92 (2026-12-07) — build 12973 (`59b716523f`) adopted for seven profiles; the active catalogue is now 17 profiles, all Vulkan.** The working tree carried an uncommitted build-adoption pass since 2026-12-04 that repins `backend.config.executable` onto `build-vulkan-59b716523f` (12973) for seven profiles — six from `ee4671584c` (12949) (flint-q8-cq8, inkling-2-mini-ud-q8-k-xl-cq8, qwen3.8-27b-byteshaped-cq8, qwen3.8-27b-swift15-gsq-rco-iq3-cq8, qwen3.8-flash-next-ud-q4-k-xl-262k-cq8, ternary-bonsai-2.5-27b-q2-0-mtp) and one (`qwen3.8-27b-gsq-rco-iq3-cq8`) from `b94959a64d` (12557). Each was A/B-benched 12949-vs-12973 at ctx 262144, depth 24576 (`.pi/skills/update-llama-cpp/data/bench-log.csv`, 2026-12-04): flint decode ~+8 %, the other six within noise, draft acceptance unchanged, plus one gateway-acceptance row (flint, `http 200`). This is a **partial** execution of the queued catalogue-wide build-adoption pass (D82, operator-queued) — the `08dc1cea9e` (12921) group and the profiles staying on 12949 / the PR build were not re-benched onto 12973. README's build-stamp paragraph was stale (it still cited `af5c58347f`/`808d1fed52`/`9a278b02b8` — builds gone from disk — and a "48 Vulkan / 3 ROCm" count); it is rewritten here to the verified distribution: **17 active profiles, all Vulkan** — 8 on 12973, 5 on `08dc1cea9e` (12921), 3 on `ee4671584c` (12949), 1 on `5f4d222898` (12572, PR #32891, kolibri-1.1-q8-cq8 per D85) — plus 38 tracked-but-archived profiles. A build pin changes no `memory-gib` or KV behaviour. *(Partly superseded the same day by D94: three of the seven were reverted.)*

**D93 (2026-12-07) — build 13078 (`d0be57c5e3`) adopted for the seven A/B-tested profiles; the update cycle ran end to end.** Upstream tip moved `59b716523f` (12973) → `d0be57c5e3` (13078), 105 commits; both trees built via the skill (`build.sh d0be57c5e3 both`, self-containment verified). Load gate passed on the Vulkan tree for all seven targets (Vulkan0 buffers, 0 errors; flash-next-262k only at a reduced ctx 65536 / need 108 GiB, because the ladder refuses 111+10 at 120 GiB free). Build-vs-build A/B at depth 24576, **all seven regression gates passed** (`bench-log.csv`): swift15 21.19→22.26 (+5.0 %), flash-next 22.80→23.12 (+1.4 %), gsq-rco 19.42→19.49, inkling-2-mini 18.45→18.54, flint 55.51→55.16 (−0.6 %), ternary-bonsai 21.52→21.46 (−0.3 %), byteshaped 21.83→21.13 (−3.2 %) — none over the 5 % gate. Gateway acceptance on the new pin: `qwen3.8-27b-gsq-rco-iq3-cq8` http 200, completion 64. `kolibri-1.1-q8-cq8` **stays fork-pinned** on `5f4d222898` (fork-check: mainline still lacks `n_layer_dense_lead`; PR #32891 unmerged) — the dry-run `--all` would have repointed it, so adoption was scoped to explicit profiles. The other nine profiles keep their pins: no captured argv, so no load gate this cycle (same discipline as D92's partial pass; they were reverted from the adopt backup after an over-broad first run). First gateway start after this deletes saved KV blobs (build identity changed). Seven unreferenced build trees await the next `builds-audit.sh --archive`.

**D94 (2026-12-07, adoption rule superseded 2026-12-17 by D97) — operator rule: a profile is adopted onto a new build ONLY if it measured better on it; the three regressions in D93 are reverted.** D93 applied the skill's gate (adopt unless decode-prose dropped > 5 %), which let through three profiles that measured *worse* on 13078: flint-q8-cq8 (55.51 → 55.16, −0.6 %), ternary-bonsai-2.5-27b-q2-0-mtp (21.52 → 21.46, −0.3 %) and qwen3.8-27b-byteshaped-cq8 (21.83 → 21.13, −3.2 %). Their `backend.config.executable` is reverted to `build-vulkan-59b716523f` (12973); the four that improved stay on `build-vulkan-d0be57c5e3` (13078): swift15 (+5.0 %), flash-next-262k (+1.4 %), gsq-rco (+0.4 %), inkling-2-mini-ud-q8-k-xl (+0.5 %). **The adoption rule for every future cycle: improved → adopt; flat or worse → keep the old pin and report it.** A within-noise flat result is not an improvement. The catalogue is now 4 on 13078, 4 on 12973, 5 on 12921, 3 on 12949, 1 on the kolibri PR build (12572).

**D95 (2026-12-15) — build 13326 (`0da2b846c5`) adopted for four profiles, flash-next-262k onto it on a cleared load gate, kolibri-1.1 moved to the rebased PR head (`d7461c9a3e`, 13178); the 12-09 uncommitted adoption pass is reverted per D94.** A/B on an idle box (121 GiB free, depth 24576, ctx 262144, decoded prose old→new vs the HEAD pin) decided every profile: **adopted** — gsq-rco 19.53→21.76 (+11.4 %, draft acceptance 0.711→0.861), swift15 21.39→23.56 (+10.1 %), byteshaped 21.37→23.87 (+11.7 %), ternary-bonsai 22.05→35.43 (+60.7 %, acceptance unchanged 0.974); **not adopted (reverted, D94)** — flint 55.07→54.16 (−1.7 %; the 04:04 adoption of this cycle rested on a contended old arm, 32.58, and is undone), inkling-2-mini-ud-q8 18.95→18.66 (−1.5 %). The 12-09 session's uncommitted repins onto `d264076740` (b13119) were flat-or-worse in its own ledger and are reverted too; only the new `qwen4-35b-a3b-gsq-rco-iq3-xxs-cq8` keeps `d264076740` (load gate 42/42 layers, gateway 200; on 13326 it measured 51.56→51.83, +0.5 % flat → kept). **flash-next-262k**: load gate at full ctx 262144 on 13326 with the ladder override `--need-gib 108` (declared 111, 119.6 GiB free): mlock, 49/49 layers, Vulkan0 78056 MiB + CPU 27465.95 MiB + Vulkan_Host 644 MiB, zero errors, MemAvailable floor 10.43 GiB (≈109.2 GiB consumed, the 111 declaration stands); A/B vs `d0be57c5e3` 22.99→23.02 decode (flat, tie), structured 22.70→22.86 (+0.7 %), prefill 134.1→159.3 (+18.8 %) — adopted onto 13326 on the operator's explicit "include that 262k qwen3.8 flash next" (the decode is a tie, not a regression; the prefill gain is measured). **kolibri-1.1**: mainline still lacks `n_layer_dense_lead` (`fork-check`: NOT there), so it stays FORK-PINNED, but PR #32891 was rebased onto the Bienenelfe rename (`a9760f820`): head `d7461c9a3e` (b13178) built (`build-vulkan-d7461c9a3e`), load gate clean (51/51 layers, Vulkan0 75912 MiB, 78 GiB declaration stands), A/B 35.65→35.47 (−0.5 % flat, gate passed), gateway 200; the profile is repointed from the pre-rename `5f4d222898` to `d7461c9a3e` (same PR, current head — not a mainline move). Gateway acceptance on the new pins: byteshaped 200, bonsai 200, kolibri 200 (`gsq-rco`/`flint` also 200 earlier). `builds-audit.sh --archive` moved 10 unreferenced trees to `llama.cpp-archive/` (vulkan 4f9c6e7bfd, 5f4d222898, b94959a64d, fc235780d0; rocm 0da2b846c5, 59b716523f, 5f4d222898, d0be57c5e3, ee4671584c, fc235780d0). Catalogue: **18 active profiles**, all Vulkan — 5 on 13326, 5 on 12921, 3 on 12949, 2 on 12973, 1 on 13078, 1 on 13119, 1 on the fork build 13178. First gateway start after this deletes saved KV blobs (build identity changed).

**D96 (2026-12-15, second cycle of the day) — build 13356 (`ca09e073df`) adopted for two profiles (gsq-rco +2.9 %, the new xxs +1.7 %); everything else measured flat-or-worse and keeps its pin.** Tip moved `0da2b846c5` (13326) → `ca09e073df` (13356), 30 commits; Vulkan tree built (ROCm intentionally not built — D52, no profile uses it, and `builds-audit` keeps the incomplete rocm tree out of the ledger). Diff-screen: the loader/quant risk lines are all the new **Vulkan FP8 coopmat** support (device-capability probes — gfx1151 is RDNA3.5 with no FP8 cooperative matrices, so the path is inert here) plus one GGML_ASSERT refactor; `70c67e1cf` (gguf always writes all tensor dims) is a writer-side change. Idle-box A/B at ctx 262144, depth 24576, decode prose old → new vs the **current** pin: **adopted** — gsq-rco (on 13326) 21.76→22.40 (+2.9 %, draft acceptance unchanged), qwen4-35b-a3b-gsq-rco-iq3-xxs-cq8 (on 13119) 51.62→52.51 (+1.7 %); **kept** — swift15 23.56→23.59 (+0.1 % flat), flash-next-262k 22.99→23.04 (+0.2 % flat, prefill 158.5→159.7), bonsai 35.43→35.45 (flat), byteshaped 23.87→23.62 (−1.1 %), flint 55.43→54.79 (−1.2 %), inkling-ud 18.61→18.66 (+0.3 % flat) — all per D94. **flash-next-262k load gate on 13356** at full ctx 262144 (ladder override `--need-gib 104`, operator: "YOU HAVE ENOUGH FREE RESOURCES"): 49/49 layers, Vulkan0 78056 MiB, floor 11.54 GiB (≈109.5 consumed, the 111 declaration stands), 0 errors — and its scratch→MoE-cache commit (`f8b2ea0be`) shows nothing measurable on this profile at these depths. **kolibri-1.1**: PR #32891 head unchanged (`d7461c9a3e`, fetched and verified this cycle), mainline still lacks the marker — FORK-PINNED, no action. Gateway acceptance on both adopted pins: http 200, completion 64. `builds-audit.sh --archive` moved `build-vulkan-d264076740` (now unreferenced) to the archive. Catalogue: **18 active, all Vulkan** — 5 on 12921, 4 on 13326, 3 on 12949, 2 on 13356, 2 on 12973, 1 on 13078, 1 on the fork build 13178. First gateway start deletes saved KV blobs (gsq-rco's build identity changed).

**D97 (2026-12-17) — build 13407 (`26c4f74c72`) adopted for three profiles (flint, swift15, inkling-2-mini-ud-q8); the operator replaces D94's rule: prefer the new build unless it measured worse (flat/tie or better → adopt; keep the old pin ONLY if the new build measured worse).** Tip moved `ca09e073df` (13356) → `26c4f74c72` (13407), 51 commits; Vulkan tree built (ROCm not built, D52; no profile uses it). Diff-screen: 9 Vulkan commits (generated epilogue fusion, Intel xe_fa quantized-K/V prefill kernel, IQ1/IQ2 integer-dot matmul, small-K K-quant mat-vec, Honeykrisp scalar-flash-attn shared-memory K/V staging), loader/quant risk lines are the new Vulkan FP8 coopmat support (device-capability-probed, inert on gfx1151 RDNA3.5) and `load_tensors: disable mmap prefetch on oversized models` (`cb892788b`); 5 slot/cache commits including the new server disk cache (`571cefad8`). Idle-box load gate on the 7 loadable targets (all Vulkan, `Vulkan0` device buffer, 0 errors): gsq-rco 11159.69 MiB, swift15 11159.69, byteshaped 11822.35, inkling-ud 20913.27, ternary-bonsai 7194.03, flint 40024.66, flash-next-262k 78056.40 MiB (full ctx 262144, ladder override `--need-gib 108` per D95/D96, MemAvailable floor 9.92 GiB, 111 declaration stands). A/B at ctx 262144, depth 24576, decode prose / structured / prefill old → new vs the current pin: **adopted** — flint (on 12973) 54.95 → 54.72 (−0.4 %, structured +0.6 %, prefill 291.6 → 366.7 +25.7 %; not worse), swift15 (on 13326) 24.41 → 24.51 (+0.4 %, structured 23.45 → 24.19 +3.2 %, acceptance 0.54185 → 0.60377), inkling-2-mini-ud-q8 (on 13078) 19.07 → 19.12 (+0.3 %, structured 18.64 → 19.03 +2.1 %, prefill 137.1 → 143.9 +5.0 %); **kept (new build worse)** — gsq-rco (on 13356) 22.45 → 21.32 (−5.0 %, structured 31.93 → 27.83 −12.8 %, acceptance 0.86145 → 0.72727), byteshaped (on 13326) 24.40 → 22.13 (−9.3 %, structured 23.29 → 20.34 −12.7 %, acceptance 0.57798 → 0.46586), ternary-bonsai (on 13326) 36.11 → 34.52 (−4.4 %, structured 55.13 → 51.50 −6.6 %, acceptance unchanged 0.97368), both gates passed but new worse. flash-next-262k: load gate clean on 13407 but **no A/B this cycle** (operator stopped the session after the load gate); it keeps `0da2b846c5` (13326). **kolibri-1.1**: `fork-check` still says mainline lacks `n_layer_dense_lead` in `src/models/bienenelfe1.cpp` — FORK-PINNED at `d7461c9a3e`, no action. `builds-audit.sh`: `build-vulkan-d0be57c5e3` (13078, now unreferenced) is the only candidate, kept this cycle as the rollback target for inkling-2-mini-ud-q8; not archived. Rule updated in `.pi/skills/update-llama-cpp/SKILL.md` step 6. Catalogue: **18 active, all Vulkan** — 5 on 12921, 3 on 13326, 3 on 13407, 3 on 12949, 2 on 13356, 1 on 12973, 1 on the fork build 13178. First gateway start after this deletes saved KV blobs on the three repointed profiles (flint, swift15, inkling-ud).

**D98 (2026-12-18) — build 13449 (`0e66caddc7`) adopted for two profiles (inkling-2-mini-ud-q8, flash-next-262k); the other five loadable targets measured worse and keep their pins.** Tip moved `26c4f74c72` (13407) → `0e66caddc7` (13449), 42 commits; Vulkan tree built (ROCm not built, D52, no profile uses it). Diff-screen: backend churn is CUDA-only plus a shaderc build-flag change on Vulkan; loader touches qwen3/qwen35moe/qwen4exp and new model classes (NemoChonk, Aion, EXAONE4), quant changes in `llama-quant.cpp`/`quantize.cpp` (tools side, no runtime tensor layout); risk lines are the ongoing FP8 coopmat work (inert on gfx1151 RDNA3.5). Load gate on the 7 loadable targets: all Vulkan, `Vulkan0` device buffer, 0 errors — gsq-rco 11159.69 MiB, swift15 11159.69, byteshaped 11822.35, inkling-ud 20913.27, ternary-bonsai 7194.03, flint 40024.66, flash-next-262k 78056.40 MiB (full ctx 262144, ladder override `--need-gib 108` per D95-D97, MemAvailable floor 11.75 GiB, 111 declaration stands). A/B at ctx 262144, depth 24576, decode prose / structured / prefill old → new vs the current pin: **adopted** — inkling-2-mini-ud-q8 (on 13407) 19.16 → 19.12 (−0.2 %, structured 18.92 → 19.06, prefill 141.9 → 143.2; flat/tie), flash-next-262k (on 13326) 23.03 → 23.66 (+2.7 %, structured 22.66 → 23.41 +3.3 %, prefill 159.3 → 161.3; ngram-simple arm 22.78 → 23.66 decode, 22.68 → 24.53 structured); **kept (new build worse)** — flint (on 13407) 54.93 → 54.20 (−1.3 %, structured 53.68 → 52.65 −1.9 %, prefill 359.4 → 359.0), swift15 (on 13407) 23.34 → 23.17 (−0.7 %, structured 23.24 → 23.23, second run 23.46 → 23.31), gsq-rco (on 13356) 21.67 → 20.42 (−5.8 %, structured 30.73 → 26.60, acceptance 0.86145 → 0.72727), byteshaped (on 13326) 23.80 → 21.40 (−10.1 %, structured 22.69 → 19.63, acceptance 0.57798 → 0.46586), ternary-bonsai (on 13326) 35.37 → 33.90 (−4.2 %, structured 54.45 → 51.66, acceptance unchanged 0.97368; gate passed but new worse per D97). All gate arms passed where run, but the three draft regressions keep their old pins per D97. **kolibri-1.1**: `fork-check` still says mainline lacks `n_layer_dense_lead` in `src/models/bienenelfe1.cpp` — FORK-PINNED at `d7461c9a3e`, no action. Gateway acceptance on both adopted pins: http 200, completion 64 (`inkling-2-mini-ud-q8` prompt 11619, `flash-next-262k` prompt 9612). `builds-audit.sh --archive` moved `build-vulkan-d0be57c5e3` (13078, the D97 rollback target for inkling) to the archive; every remaining tree is IN-USE. Catalogue: **18 active, all Vulkan** — 5 on 12921, 3 on 12949, 2 on 13326, 2 on 13356, 2 on 13407, 2 on 13449, 1 on 12973, 1 on the fork build 13178. First gateway start after this deletes saved KV blobs on the two repointed profiles (inkling-2-mini-ud-q8, flash-next-262k).

**D99 (2026-12-21) — build 13562 (`d0a75b311e`) adopted for four profiles (flint, swift15, inkling-2-mini-ud-q8, flash-next-262k); three measured worse and keep their pins; ROCm 10.2 notes.** Tip moved `0e66caddc7` (13449) → `d0a75b311e` (13562); Vulkan and ROCm trees built (`build-rocm-d0a75b311e` exists for the ROCm 10.2 re-measure and no profile names it). Load gate on the 7 loadable targets: clean, Vulkan0 device buffer, 0 errors — gsq-rco 11159.69 MiB, swift15 11159.69, byteshaped 11822.35, inkling-ud 20913.28, ternary-bonsai 7194.03, flint 40024.66, flash-next-262k 27465.95 + 78056.40 MiB (full ctx 262144, ladder override `--need-gib 108`). A/B at ctx 262144, depth 24576, decode prose / structured / prefill old → new: **adopted per D97** — inkling-2-mini-ud-q8 (on 13449) 18.83/19.08/145.3 → 19.80/19.40/144.9 (+5.2 % prose, +1.7 % structured); flint (on 13407) 54.12/52.36/364.9 → 54.46/52.78/353.4 (+0.6 % / +0.8 %, prefill −3.2 %); swift15 (on 13407) 23.81/23.59/137.9 → 23.84/23.52/135.3 (flat/tie); flash-next-262k (on 13449) 23.19/23.05/160.4 → 23.62/23.54/158.6 (+1.9 % / +2.1 %). **Kept (new build worse)** — gsq-rco (on 13356) 21.47/31.17/137.8 → 20.69/27.25/134.3 (acceptance 0.86145 → 0.72727); byteshaped (on 13326) 23.89/22.97/142.9 → 21.94/20.08/138.8 (acceptance 0.57798 → 0.46586); ternary-bonsai (on 13326) 35.12/54.41/143.7 → 33.78/50.96/143.8 (acceptance unchanged 0.97368). Gateway acceptance on all four adopted pins: http 200. **kolibri-1.1**: `fork-check` still says mainline lacks `n_layer_dense_lead` in `src/models/bienenelfe1.cpp` — FORK-PINNED at `d7461c9a3e`, no action. **ROCm 10.2 note:** the box now runs ROCm 10.2.0 with native gfx1151 support; `HSA_OVERRIDE_GFX_VERSION` is no longer set by `tools/llama-build/build_rocm_versioned.sh` or the inference checkout, and ROCm 7.2.4 failure shapes/numbers are marked provisional in the skill until re-measured on a fresh ROCm tree. Catalogue: **18 active, all Vulkan, 7 builds** — 5 on 12921, 3 on 12949, 2 on 13326, 2 on 13356, 4 on 13562, 1 on 12973, 1 on the fork build 13178. First gateway start after this deletes saved KV blobs on the four repointed profiles (flint, swift15, inkling-2-mini-ud-q8, flash-next-262k).

**D100 (2026-12-22) — build 13604 (`eab7ba7ffc`) adopted for four profiles (flint, swift15, inkling-2-mini-ud-q8, flash-next-262k); three measured worse and keep their pins; three leftover build trees archived.** Tip moved `d0a75b311e` (13562) → `eab7ba7ffc` (13604); Vulkan built (`build-vulkan-eab7ba7ffc`; diff-screen: 42 commits, Vulkan multi_add fusion / flash-attn prefill shader and loader updates for deepseek32, dflash2, dots3note, glm-dsa, hy-v4, minimax-01, mistral-large4, nemochonk, qwen4exp). Load gate on the 7 loadable targets: clean, Vulkan0 device buffer, 0 errors — gsq-rco 11159.69 MiB, swift15 11159.69, byteshaped 11822.35, inkling-ud 20913.27, ternary-bonsai 7194.03, flint 40024.66, flash-next-262k 27465.95 + 78056.40 MiB (`--need-gib 108`). A/B at ctx 262144, depth 24576, decode prose / structured / prefill old → new: **adopted per D97** — flint 54.20/50.62/342.9 → 54.16/51.93/343.1 (prose flat −0.1 %, structured +2.6 %); inkling-2-mini-ud-q8 20.10/19.28/146.0 → 19.92/19.72/146.3 (−0.9 % prose, +2.3 % structured), re-run 19.60/19.38/141.8 → 19.87/19.42/143.0 (+1.4 %) = flat/tie; swift15 23.18/22.89/135.9 → 23.00/22.73/135.3 (−0.8 %), re-run 23.05/22.75/135.5 → 23.03/22.81/136.2 (−0.1 %) = flat/tie; flash-next-262k 23.77/23.38/153.0 → 23.98/23.59/157.3 (+0.9 % / +0.9 %). **Kept (new build worse)** — gsq-rco (on 13356) 21.57/30.37/139.9 → 20.27/26.26/136.5 (−6.0 %, gate FAILED worse than −5 %), byteshaped (on 13326) 23.42/22.49/140.6 → 21.60/19.76/141.1 (−7.8 %), ternary-bonsai (on 13326) 35.03/54.20/145.4 → 34.00/52.23/146.0 (−2.9 %). Gateway acceptance on all four adopted pins: http 200. **kolibri-1.1**: `fork-check` still says mainline lacks `n_layer_dense_lead` in `src/models/bienenelfe1.cpp` — FORK-PINNED at `d7461c9a3e`, no action. **NemoChonk-Nano-95B** profiles added 2026-12-21 stay on `d0a75b311e` (not targets; not measured this cycle). Archived 3 unreferenced trees (`build-vulkan-0e66caddc7`, `build-vulkan-26c4f74c72`, `build-rocm-d0a75b311e` moved to `/data0/inference/llama.cpp-archive/`); 8 builds all IN-USE, 0 candidates. Catalogue: **21 active, all Vulkan, 8 builds** — 5 on 12921, 3 on 12949, 2 on 13326, 2 on 13356, 3 on 13562 (NemoChonk), 4 on 13604, 1 on 12973, 1 on the fork build 13178. First gateway start after this deletes saved KV blobs on the four repointed profiles (flint, swift15, inkling-2-mini-ud-q8, flash-next-262k).

**D101 (2026-12-22) — build 13604 (`eab7ba7ffc`) adopted for the 13 active profiles missed by D100's table (3 NemoChonk-Nano-95B, bge-m3, qwen3-embedding-8B, 2 Inkling-2-Mini variants, 4 qwen3.8-27B variants, 2 qwen4-35B variants); skill scope now every non-archived catalogue profile; 4 old trees held as rollback candidates.** Operator called the omission an error (m00301): D100 checked only `targets.tsv`'s named targets and skipped the newly added NemoChonk profiles (and the other active CANDIDATE profiles). Skill corrected: `SKILL.md` description/scope paragraph now requires every non-archived `static_config_files/*.json` in scope each cycle and mandates a final markdown table covering all 21 active profiles; `scripts/self-check.sh` iterates all active inventory profiles for speed history; `data/targets.tsv` and `scripts/lib.sh` `TARGETS_DEFAULT` now list all 21 active profiles.

Load gates on 13604 clean (0 error lines; bge-m3 is embedding-only and logs the expected chat-logits 500 on a completion probe): NemoChonk q4-262k Vulkan0 50075.49 + draft 2532.64 MiB, q4-1m identical, q8-1m 53782.37 MiB; bge-m3 Vulkan0 577.23 MiB and `/v1/embeddings` 200 (1024-dim vector) on both direct server and gateway; qwen3-embedding-8B Vulkan0 14434.06 MiB; Inkling gsq-rco Vulkan0 10001.15 + draft 703.25 MiB; Inkling uncensored-ad Vulkan0 15279.27 MiB; qwen3.8-27b-ud-q4-k-xl 16148.81 MiB, -cq8 16148.81 MiB, -q8 28701.92 MiB, uncensored-q4-k-p 16400.57 MiB; qwen4-35b gsq-rco CPU 20752.42 + Vulkan0 13373.37 MiB; qwen4-35b uncensored CPU 13428.04 + Vulkan0 21963.00 MiB.

A/B old pin → 13604 with `--gate` (decode prose/structured/prefill, old→new): NemoChonk q4-262k (d0a75) 34.27/32.88/205.0 → 34.77/33.47/207.9 (+1.4 %, adopt); q4-1m (d0a75) 34.13/32.85/204.8 → 34.03/33.38/204.2 (−0.3 %, re-run 34.65 → 34.83 +0.5 %, adopt); q8-1m (d0a75) 18.98/18.75/132.6 → 18.98/18.92/131.2 (0.0 %, adopt); qwen3-embedding-8B (08dc) 12.26/12.22/313.0 → 12.41/12.34/313.8 (+1.2 %, adopt); inkling-2-mini-gsq-rco (ee467) 63.22/65.25/201.4 → 69.20/71.73/214.4 (+9.5 %, adopt); inkling-2-mini-uncensored-ad (ee467) 30.02/29.01/185.6 → 33.44/32.07/233.8 (+11.4 %, adopt); qwen3.8-27b-ud-q4-k-xl (08dc) 20.95/19.77/163.5 → 22.61/22.13/162.2 (+7.9 %, adopt); qwen3.8-27b-ud-q4-k-xl-cq8 (ee467) 21.10/20.13/157.9 → 22.49/22.82/189.3 (+6.6 %, adopt); qwen3.8-27b-ud-q8-k-xl (08dc) 10.92/11.32/126.9 → 13.89/18.86/138.7 (+27.2 %, adopt); qwen3.8-27b-uncensored-q4-k-p-cq8 (08dc) 19.03/17.79/159.1 → 20.81/22.73/162.2 (+9.4 %, adopt); qwen4-35b-a3b-gsq-rco-iq3-xxs-cq8 (ca09) 50.69/48.36/287.6 → 53.43/50.73/294.3 (+5.4 %, adopt); qwen4-35b-a3b-uncensored-ad-q4-k-m-cq8 (59b7) 43.10/43.33/280.9 → 46.61/45.43/324.0 (+8.2 %, adopt). bge-m3 has no chat logits and was adopted on the load + embedding checks. Gateway acceptance (`gateway-check.sh`) HTTP 200 + 64 completion tokens for 12 of the 13; bge-m3 verified via gateway `/api/v1/embeddings` 200/1024 dims.

17 profiles now pin 13604; 0da2b846c5 (2: byteshaped, ternary), ca09e073df (1: gsq-rco) and fork d7461c9a3e (1: kolibri) stay.

**D102 (2026-12-23) — Muse Glimmer 1.5 30B onboarding: six profiles (Q4_K_XL 262k/1M and Q8_0 1M, each with an uncensored LoRA variant) plus `lora-path` support end-to-end.** `MuseParams.lora_path` is rendered as `--lora` (or `--lora-scaled path:scale` when `lora-scale` is set) by `inference-backends`, part of the process group key and of the KV-cache config key/manifest (`kv_cache_config_key` appends `\0 lora_path` plus `\0scale=N` when scale differs from 1.0, so base-model keys and existing caches are unchanged; manifest records `lora_path`/`lora_scale`). **Correction (same day):** the AtomicChat card applies the adapter at strength **1.1**; at llama.cpp default 1.0 it loads (`/lora-adapters` showed scale 1.0) but measured base-like refusals on the probe prompts, while `--lora-scaled …:1.1` complied. The three uncensored profiles now ship `lora-scale: 1.1`; D102 initially omitted it. Q4 variants wire the `dflash` draft (`spec-type: draft-dflash2`, `spec-draft-n-max: 15`); uncensored variants load `/model_data/huggingface/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf`; all use mmproj BF16, mlock, q8_0 KV, cache-ram 2048, build 13604 (`eab7ba7ffc`). `memory-gib` measured as the MemAvailable a gateway load consumes (`gateway-load-probe.sh`, spare ports, all CLEAN): q4-262k 24 (23.67 GiB), q4-1m 31 (30.68 GiB), q8-1m 42 (41.05 GiB); uncensored q4-262k 23.62 GiB (LoRA `--lora` confirmed in argv, 24 declared). Aliases `-low-` and `-xhigh-` match Muse's template effort values low/xhigh. Skill updated: `inventory.sh` records lora/draft paths and flags missing files, `pf` has `draft`/`lora` fields, `TARGETS_DEFAULT`/`targets.tsv` list the six new profiles, SKILL.md notes llama-bench lacks `--lora`/`--mmproj`/draft (use `ab.sh`/`probe-load.sh`/`gateway-check.sh`), profile-file-check description names LoRA adapters. `08dc1cea9e`, `59b716523f`, `d0a75b311e`, `ee4671584c` are unreferenced ARCHIVE-CANDIDATEs (18-20d / 1d) kept as one-cycle rollback and not archived; README build stamp updated to 21 active / four builds.

**D104 (2026-12-23) — `embeddinggemma2` is the default embeddings model.** `gw-server` `DEFAULT_EMBEDDINGS` changed from `bge-m3` to `embeddinggemma2` (model-less `/api/v1/embeddings` and `--eager-embeddings`), README env table updated. `bge-m3` remains in the catalogue; `DEFAULT_EMBEDDINGS` env still overrides.

**D103 (2026-12-23) — EmbeddingGemma 2 onboarding: `embeddinggemma2` embedding profile.** Adds `staticmodelconfig/static_config_files/embeddinggemma2.json` for `/model_data/huggingface/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` with its `mmproj-BF16.gguf` (text, image, video and audio share the 768-d embedding space), build 13604 (`eab7ba7ffc`), `embeddings: true`, `ctx-size: 8192` (model card: 8K / Unsloth guide: increase ctx, batch and ubatch together up to 8192 and each input must fit one physical batch, so `batch-size: 8192`, `ubatch-size: 8192`), `load-mode: mlock`, `vocab-type: 2` (BPE, `tokenizer.ggml.model = gemma4`), and `memory-gib: 4` (measured MemAvailable consumed by a spare-port gateway load: 3.70 GiB). GGUF metadata `gemma-embedding2.pooling_type = 1` is mean pooling, matching the Unsloth `--pooling mean` guide; no flag override is needed. **Naming:** `embeddinggemma-2` cannot be a profile name — `ContextSizeAwareAlias` splits the trailing `-2` as a custom context-size hint and looks up alias `embeddinggemma`; the profile uses `embeddinggemma2` (the Unsloth guide's alias). Task instruction prefixes (query/document) remain client-side, not server config. Verified live through a spare-port gateway (all CLEAN): `/api/v1/embeddings` HTTP 200, 768 finite L2-normalized dimensions for both text and multimodal `input` with an image data URL; log confirms `--embeddings`, `loaded multimodal model ... mmproj-BF16.gguf`, `n_ctx_slot = 8192`; profile-file-check 96/96 OK and inventory discovers 28 active profiles implicitly.

**D105 (2026-12-23) — `listed-variants: ["bare"]` opts the unsuffixed name into `/v1/models`; the three embedding profiles opt in.** The embedding models were invisible in `/api/v1/models` because D87 advertises nothing unless a profile lists it, and `listed-variants` only made `"<name>-<entry>"` ids. `LoadedProfile::advertised_model_ids` now accepts the special entry `"bare"` (exported as `BARE_LISTED_VARIANT`), which advertises the unsuffixed name itself (e.g. `embeddinggemma2`) and may be combined with normal context-size entries; validation in `warn_about_invalid_listed_variants` treats it as valid. `embeddinggemma2`, `bge-m3` and `qwen3-embedding-8B` now set `listed-variants: ["bare"]`, so `/api/v1/models` publishes them with `capabilities: ["embeddings"]` under the ids clients send to `/api/v1/embeddings` (the two legacy embedding files also lost their stale `capabilities: ["completion"]` override so capabilities are derived from `runtime.embeddings`). D87's opt-in rule is unchanged for everything else. Verified: `staticmodelconfig` tests (including the new bare-entry test) and a spare-port gateway listing all 28 profiles / 24 published ids including the three embedding models.

**D106 (2026-12-24) — non-streaming JSON keepalive is opt-in via `--nonstream-json-keepalive`.** A non-streaming client (litellm/httpx against `/slot-n/api/v1/chat/completions`) was disconnected at ~30 s during model activation/prefill/generation; the gateway has no request timeout (only the hyper client's 3 s `pool_idle_timeout` for idle pooled sockets), llama-server's `--timeout` is 60000 seconds and its 30 s `sse_ping_interval` only applies to streaming, so the disconnect came from the network/client path (the gateway's cancellation log follows the dropped upstream request). Since the cognee client cannot emit streaming, `ApplicationConfig::nonstream_json_keepalive_interval` (default `None`) lets the gateway opt in to a `200 OK` `application/json` chunked response committed before activation, emitting one JSON whitespace byte every 10 s (`NONSTREAM_JSON_KEEPALIVE_INTERVAL`) and then the final body (or an in-band JSON error if activation/forwarding failed). Streaming requests keep their existing SSE keepalive and are never wrapped; the background task is aborted when the response body is dropped. Both `run.sh` and `run_local.sh` pass the flag; default remains off so D68 `503` semantics are unchanged. Verified with unit tests in `application::completions` and integration tests in `chat_ui_integration` (early whitespace heartbeats + final body, streaming bypass, in-band 503 error); full release suite green with `TMPDIR=/var/tmp` (because `/tmp` is tmpfs on this box and the pre-existing slotcache report test expects a non-ephemeral filesystem). **Live-verified 2026-12-24** by the unchanged client-side agent (litellm/httpx, `timeout=600`, `num_retries=4`, prompted-JSON fallback): non-streaming `POST /slot-2/api/v1/chat/completions` returned 200 for add and for a ~8.5-minute `cognify` (`extract_graph_and_summarize` completed, memory fully built) and recall returned one correct graph result; the ~30.5 s `ServerDisconnectedError` aborts are gone, and the client accepts the in-band JSON error shape after the early 200.

## 3. Target architecture (one paragraph)

An **agent** owns the whole fixed configuration. Agents whose `identity` (model path, mmproj,
draft) and `runtime` (ctx, KV types, ngl, spec, overrides, slots) hash identically form a
**group** = one `llama-server`. Inside a group each agent gets a **slot** (`--parallel S`,
`id_slot` injected per request). Only one group is live; switching groups saves dirty slots to
disk, kills, loads, and restores the target agent's KV. Agents are reached through the
additional `/agent/{agent}/v1/…` routes; **every existing route keeps its current behaviour**.

### 3.1 API compatibility contract

> **Amended 2026-11-09 by D43-D50** (the chat-route contract). **The routing half is live** — P5.1a
> (the 307, 2026-11-09) and **P5.1b** (2026-11-12: `/{profile}/chat…` deleted, `/default/…` and
> `/api/v2/…` `404`, the three `404` classes logged distinctly) — the **model half is pending** (P5.2,
> with P5.3-P5.5 behind it). Rows marked **live P5.1b** are behaviour; rows marked **P5** are still the
> *decided target*, not today's behaviour; everything else is as shipped. Steps:
> the archived P5 plan, design `docs/kv-cache-profiles.md` §21. Note that
> the P5 rows **deliberately break OpenAI conformance on the bare host**: `model` is ignored there
> (D44) and a client that needs model control addresses a slot route.

| surface | status |
| --- | --- |
| `/chat/v1/chat/completions`, `/chat/v1/models`, `/chat/v1/{*path}` | **unchanged** (bound to the `default` profile) |
| `/api/v1/chat/completions`, `/api/v1/embeddings`, `/api/v1/{*path}` | **unchanged** (bound to the `default` profile) |
| `/{profile}/api/v1/{*path}` | **new**: same routers, profile-scoped (3 profiles to start, list in `docs/kv-cache-profiles.md` §5). Its `/{profile}/chat/{*path}` sibling was removed by P5.1b — see the row below |
| `/model <name>` and `/stop` prompt commands | **live P5.4** on the chat route (D48/D50): `/stop` saves then stops both backends; a command-only message answers locally; bare `/model` reports `chat model · serving · profile · kv` without loading anything. On an API route neither is scanned |
| **P5** `/chat…` + `/api/v1/…` (bare host) | **the CHAT route**: model = `/model` prefix else the tracked `chat_model_alias`; payload `model` **ignored**, then rewritten to the resolved alias; the only route that may change the chat model and the only one that scans `/model` (D44) |
| **P5** `/slot-n/api/v1/{*path}` | **the API routes**: model = payload `model`, else the tracked chat alias (`info`-logged); unresolvable → `503`, never a fallback; `/model` never scanned; never writes the chat entry (D45). `GET /slot-n/api/v1/models` stays open (no apikey) |
| **live P5.1b** `/default/…` | **`404`, no redirect** — `default` is an internal profile (`p0`), not a URL segment: `Profile::has_url_segment()` is false for entry 0, while `from_url_segment("default")` still resolves it (D43) |
| **live P5.1b** `/{profile}/chat`, `/{profile}/chat/`, `/{profile}/chat/{*path}` | **removed** — one UI document, on the chat route (D43). The D49 redirect that served this shape went with the route |
| **live P5.1b** `/api/v2/{*path}` (and any other `vN`), `/{profile}/api/vN/…` | **`404` by absence**: the explicit `/api/v2` route is deleted, the root `fallback` answers and logs it; unknown suffixes *under* `v1` keep forwarding (D46) |
| **live P5.1b** the three `404` classes | the client always gets the same bare `404`, **nothing echoed** (D13); the log tells them apart: (1) no route claims the path — `unmatched GET /api/v2/models -> 404`; (2) a first segment that is a profile name but does not route (unknown, disabled per D28, or `default`) — `profile segment 'default' does not route … -> 404`; (3) an unexpected path under a live `v1` root, forwarded, with the profile in the line — `unexpected POST-request to /slot-1/api/v1/tokenize` (D46) |
| **live P5.5** `GET/PUT/DELETE /admin/llamacpp/{llm,embedding}` | **deleted** (D47, 2026-11-16) — router, example and the `http/curl.sh` helper that used it; the bare host answers its ordinary `404` (D46). Read side `/model`, write side `/model <alias>` |
| ctx-suffixed aliases (`-min … -max`, `-<digits>`) | **still accepted and still select the process ctx**, bounded by the agent's configured maximum |
| `/v1/models` payload | **unchanged shape and content** |
| `/api/{n_parallel}/…` | **removed** (never used; it mutated `--parallel`, i.e. it restarted the model) |
| `/agent/{agent}/…` | **removed** (superseded by the profile paths) |
| at most one language-model process | unchanged invariant, one slot (`--parallel 1`, `id_slot = 0`) |
| **P5** `GET /api/v1/models`, `/v1/models` | payload shape and content unchanged; **not** filtered to the chat model |
| **P5** "the running process never selects the model" | new invariant replacing the old `get_running_languagemodel_alias()` fallback in the request path (D44/D45) |

Consequences of the P5 rows for clients (state them where a client will read them — README):
the bare host answers with *the chat's* model regardless of what the request names, and a machine
client that wants a specific model must use `/slot-n/api/v1/…`.

Consequences for the implementation:

* `ContextSizeAwareAlias` stays; P1.5's clean-up applies to the new agent files only.
* Agents resolve through the **same** `LlamaCppController` as the legacy surface, so an agent
  request stops the currently running language model exactly like a model switch does today.
* Agent names are *additional* names. They may also be used as `model` on the legacy routes
  (harmless superset), but `/v1/models` keeps listing exactly what it lists today.
* Start with three agents; the count is configuration, never code.

---

## 4. Phases

### P0 — runtime settings that matter now (G3 + G4, tiny, no schema change)

- [x] **P0.1 — `--load-mode mmap`** everywhere instead of `mlock`, and instead of `auto` (which
      resolves to non-mmap on an iGPU). Model pages become file-backed and reclaimable.
      90 configs rewritten, code default for the 39 that set nothing.
      *Accept (pending one restart):* `VmLck` ≈ 0 for the model, `MemAvailable` +~20 GiB.
- [x] **P0.2 — `--fit off` written explicitly** when `-ngl` is set. *Accept:* arg dump shows the
      intent; no behaviour change.
- [x] **P0.3 — threads from physical cores** (16 here, was 8/32; `LLAMACPP_THREADS`,
      `LLAMACPP_THREADS_BATCH` override) and `--cache-ram` always emitted, default 4096 MiB
      (upstream default was a hidden 8192).
- [x] **P0.4 — backend parity in `environment_args()`.** Vulkan: dead `GGML_VK_NODES_PER_SUBMIT`
      removed, `GGML_VK_VISIBLE_DEVICES` + `RADV_PERFTEST` kept. ROCm: `HIP_LAUNCH_BLOCKING`
      removed, `HSA_OVERRIDE_GFX_VERSION` removed (no-op), `GGML_HIP_ENABLE_UNIFIED_MEMORY`
      removed. *Deviation from the earlier wording:* the unified-memory flag was **dropped**, not
      renamed — ggml_cuda already derives `is_uma` from `prop.integrated` on this APU, so setting
      `GGML_CUDA_ENABLE_UNIFIED_MEMORY` would be a no-op; it stays in the P3.5 matrix together
      with `GGML_CUDA_NO_PINNED` / `GGML_CUDA_REGISTER_HOST`.

P0 requires one restart, at the operator's convenience. It is not a window: no measurement needed.

### P0 — measured (free machine, Qwen3.8-Flash-Next IQ4_XS, ctx 262144, q8 KV, Vulkan)

| run | load-mode | threads/batch | load | VmLck | MemAvailable | GTT | PP @9.5k | decode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audit log (old flags) | mlock | 8 / 32 | 57 s | 26.8 GiB | 11.7 GiB * | 67.8 GiB | 209–215 t/s @8–10k | 20–22 t/s |
| control | mlock | 16 / 16 | 74 s | 26.8 GiB | 24.9 GiB | 67 GiB | 369.3 t/s | 22.1 t/s |
| **P0 config** | **mmap** | **16 / 16** | **66 s** | **0** | **54.8 GiB** | 67 GiB | **370.9 t/s** | 21.3 t/s |

\* measured with the desktop (firefox, rust-analyzer ×3, VS Code) loaded.

What the control run settles:

* **Load mode changes memory only.** mmap vs mlock with everything else identical: PP 370.9 vs
  369.3 t/s, decode 21.3 vs 22.1 t/s — i.e. noise. Memory: `VmLck` 26.8 GiB → **0**, `VmRSS`
  27.1 GiB → 2.8 GiB, `MemAvailable` 24.9 → **54.8 GiB** (+30 GiB) while the same 93.7 GB model is
  resident. Load time also improved (66 s vs 74 s), not worsened as assumed.
* **GTT is identical (67 GiB) in every run** — mmap does not reduce offload, it removes the
  *pinned second copy* of the host-side tensors.
* **The prefill gain comes from the thread setting**, not from load mode: threads/batch 8/32 →
  16/16 coincides with 209–215 → 369–371 t/s. The old baseline was measured with the desktop
  loaded, so P3.2 still splits 8/8 from 16/16 and 16/16 from 16/4 — but `--threads-batch 32` on
  16 physical cores is now the prime suspect (SMT oversubscription of the CPU-side `ple` gather
  and SSM ops of this hybrid model).
* Decode is unaffected by all of it: 20–22 t/s everywhere.
* After `SIGTERM`, GTT returns to 0 GiB and `MemAvailable` to 119 GiB — no GTT leak, and the
  model pages stay reclaimable in page cache instead of being pinned.

### P1 — agent/group/slot (G1 + G2, the structural change)

- [x] **P1.1 — schema + migration.** Config split into `model` / `runtime` / `request-defaults`
      (+ optional `capabilities` / `vocab-type` overrides). **No stored model metadata**: `n_params`,
      `size`, `n_embd`, `n_ctx_train`, `n_vocab` are derived from the GGUF header at load.
      All 95 remaining files were migrated in place in `static_config_files/` (not a new `agents/`
      directory); the legacy flat reader stays, so nothing breaks for other checkouts.
      `capabilities` and `vocab-type` are carried as overrides so the `/v1/models` payload is
      unchanged; the five stored metadata fields were dropped. Structural round-trip over the real
      files: 95/95 identical (excluding those five). The metadata-updating example that used to
      stamp one model's numbers onto all configs is deleted — `examples/inspect_gguf` replaces it.
      Still open: `host-policy.json` (host knobs live in `main.rs` for now).
- [x] **P1.2 — process identity = group key.** `LlamaCppConfigArgs::group_key()` is the canonical
      form of `identity + runtime`; `PartialEq` is defined as equality of that key, so the
      `managed-process` state machine only restarts when something construction-time changed.
      Excluded: `alias`, `api_key` and the per-request values of P1.4. Backend is not in the key
      (one backend per gateway run, selected by `--rocm`/`--vulkan`). Unloadable agents are
      already rejected in the P1.1 loader, so there is no advertise/spawn loop.
      *Accept:* two configs that differ only in alias/sampling compare equal (unit-tested).
- [x] **P1.3a — additive agent routes.** `POST /agent/{agent}/v1/chat/completions` and
      `/agent/{agent}/v1/{*path}` are live. The handler pins the agent's model, strips a `/model …`
      command from the prompt (it must not reach the model), applies the agent's
      `request-defaults`, and answers **404** for an unknown agent without touching any process.
      Resolution goes through the same LLM controller as the legacy routes, so an agent request
      stops the running model exactly like a model switch and there is never a second LLM.
      *Verified:* 25 integration tests pass — the 23 pre-existing ones unchanged (frozen surface)
      plus two new ones (agent pins + injects; unknown agent → 404, no capture, no ensure).
      Any name the loader knows already works as an agent today (`agent == alias` for legacy files).
- [x] **P1.3b — agent directory + discovery.** A dedicated `agents/` directory (three files to
      start, count is config) loaded *in addition* to `static_config_files/`, so the agent
      definitions never change `/v1/models`; plus `GET /agents` for discovery. Legacy configs stay
      resolvable as agents by their alias.
      **Done 2026-11-13 (mechanism; directory empty by design):** `staticmodelconfig/agents/` is loaded
      alongside the catalogue (`MAISERVER_AGENTS_DIR` overrides; absent = catalogue only), a name may
      exist only once across both directories (pure rule + 4 tests; collisions refused, not shadowed),
      and `GET /agents` was deliberately **not** added — after P5.3 several names for one model are an
      alias, and a file belongs in `agents/` only when the variant differs in something a process is
      built from (D53). Remaining value: operator-owned names surviving catalogue regeneration.
- [x] **P1.4 — sampling/template out of the process identity.** `apply_request_defaults()` fills
      `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`, `seed`,
      `chat_template_kwargs` and `reasoning_effort` into the payload only where the client sent
      nothing. `reasoning` / `reasoning_budget` stay process flags (llama.cpp accepts them only as
      CLI options) and therefore stay in the group key.
      *Accept:* unit tests for "client wins", "invalid kwargs ignored", and
      "sampling does not change the group key".
- [x] **P1.5 — drop dead knobs from the *new* agent schema and from arg emission** (`jinja`,
      `no-context-shift`, `cache-reuse` for multimodal). `ContextSizeAwareAlias` and the legacy
      JSON files keep working — they are part of the frozen surface (D17).
      **Done 2026-11-13 as *defaults*, not deletions** (capability is kept; the file stops stating
      what never varies): `jinja`=true, `flash-attn`=on, `n-gpu-layers`=99, `batch-size`=2048,
      `ubatch-size`=512, `cache-reuse`=256 now live in `RuntimeParams`' serde defaults, and the six
      fields were removed from **90 of 97** config files (any file that carried a non-default value
      kept it — the script printed those rather than rewriting them). Verified through to the spawned
      argv: `--n-gpu-layers 99 --flash-attn on --batch-size 2048 --ubatch-size 512 --cache-reuse 256
      --jinja --fit off` are still emitted.
      *Evidence, 2026-11-13 (102 shipped configs, counted):* **constant → schema/host default**
      (safe to drop per-agent): `jinja` 95×true, `flash-attn` 95×on, `n-gpu-layers` 95×99,
      `batch-size` 94×2048, `ubatch-size` 94×512, `cache-reuse` 90×256. **Not dead, keep:**
      `cache-type-k/v` (present = the `cq8` variant, absent = f16 — deliberately a different
      process), `ctx-size` (89×262144 but varies for a reason), `load-mode` (68×mlock vs 9×mmap —
      mlock was the ROCm workaround for big models, see `inference-backends/.../llamacppconfig.rs`;
      on Vulkan `mmap` is measured identical in speed and reclaimable, so the 68 want migrating
      *if and only if* the gateway runs Vulkan), `spec-draft-n-max` (2/3/4 — model-family dependent;
      measured optimum 2 for the dense 27B), `no-context-shift` 25×true.
      `cache-reuse` + multimodal is confirmed **inert** (llama.cpp drops prompt-cache reuse when a
      projector is loaded), and on this box it silently stops working for the 90+ multimodal agents.

No window needed: buildable and unit-testable behind a dual-read loader (old + new JSON).

### P2 — group switching with KV persistence (G1)  **— COMPLETE; the status block at the top is authoritative**

This checklist went stale while the phase was built (2026-11-13: all five items are in the tree and
covered by the gates in the status block). Boxes below are ticked for the acceptance criteria only.

- [x] **P2.1 — slot table + `activate(agent)`**: free slot → restore-if-blob; all busy → save LRU,
      restore target; pinned agents (`default`) are never victims.
- [x] **P2.2 — `Saving → Stopping → Starting → Restoring`** in `managed-process` (today:
      `cancel_sender → kill()`). Crash skips the save — a no-op, never an error.
- [x] **P2.3 — manifest** per blob (`llama-build`, model path+size+mtime, `n-ctx-slot`, kv types,
      flash-attn, `n-tokens`, agent, `backend` as *advisory*) + refuse on mismatch + sweep on
      startup. `allow-cross-backend` starts **false** (per-backend blobs) and flips to true only
      after P3.5 proves a Vulkan↔ROCm restore.
- [x] **P2.4 — GC**: `max-total-gib`, LRU by mtime, `--slot-save-path` = the store directory.
- [x] **P2.5 — `kvslotclient`** (`GET /slots`, `POST /slots/{id_slot}?action=save|restore`).

**One correction recorded here rather than in the status block:** "slot" means two different things.
The gateway's *profile* table (`p0…pN`, `--kv-cache-profiles`) is a set of **persisted KV identities**;
there is exactly **one** live `llama.cpp` slot (`id_slot = 0`, `--parallel` hardcoded 1) and the
profiles are multiplexed onto it by save/restore. The `slots.count` block in
`docs/preview-v2/host-policy.json` describes a *different, unimplemented* feature (N live containers).
Full analysis and the prerequisites: `agentic-state/SLOTS_VS_PROFILES.md`.

### P3 — one measurement window (~1–2 h, exclusive GPU)

- [x] **P3.1** `GGML_VK_PERF_LOGGER=1` on a 12 k prefill → where the time actually goes
      (`matmul_id_*_iq4_xs_*_cm1` exists; dense `matmul_iq4_xs_*` has no coopmat variant).
      **Ran 2026-11-13 on UD-Q4_K_XL, Vulkan, 262144 ctx, 2048/512:** 15 853 prompt tokens in
      53.4 s = **296.9 t/s** prefill (a *large* prompt, not the 744-token sample in the earlier
      table). The logger attributes only **4.82 s of the 53.4 s (9 %)**, and **no matmul op appears at
      all** — so the per-op table does not cover the expert GEMMs on this build. Within the logged
      9 %: `MUL` 20.5 %, **`DSV4_HC_PRE` 16.3 %**, **`GATED_DELTA_NET` 14.9 %**, **`GET_ROWS` 12.6 %**
      (the PLE table lookups), **`LIGHTNING_INDEXER` 7.5 %**, `CONCAT` 7.1 %, `GLU` 5.3 %, `CONT` 3.6 %.
      Reading: the *instrumented* prefill time is dominated by the `qwen4exp`-specific hyper-connection /
      linear-attention / indexer machinery and by data movement (get_rows of the 26.8 GiB table,
      concat/cont copies), not by classic GEMM — consistent with the 26.8 GiB `CPU_Mapped` block being
      touched once per prefill. **Re-scoped:** the remaining 91 % needs either a GPU-side profiler or an
      A/B (P3.2's batch/ubatch arms), so P3.2 subsumes the rest of this question.
- [x] **P3.2** batch/ubatch `2048/512` vs `1024/256` vs `512/128`; threads `8/8` vs `16/16`.
      **Ran 2026-11-13 on UD-Q4_K_XL (Vulkan, 262144 ctx, threads 16/16), one load per arm,
      ~12k-token prefill + 2×160 decode:**
      | arm | load | prefill (12k) | decode |
      |---|---|---|---|
      | **2048/512** | 91 s | **309.2 t/s** | 21.46 t/s |
      | 1024/256 | 78 s | 246.7 t/s | 21.49 t/s |
      | 512/128 | 81 s | 181.3 t/s | 21.22 t/s |
      **Verdict: the current assumption holds — 2048/512 stays.** The open question "does 512/128
      beat 2048/512?" is answered *no*: 41 % less prefill throughput for no decode change (decode is
      weight-traffic bound, so batch/ubatch cannot move it — §3 of the KB says exactly that). Only
      reason to shrink: a KV/VRAM squeeze, never throughput. Threads 8/8 vs 16/16 was dropped from the
      arm list: with the experts on the GPU the thread count only affects the CPU-side pieces (PLE
      gather, tokenisation), so it cannot show up in these two numbers.
- [x] **P3.3** `ngram-simple` for the MoE agents on a real agentic prompt set; keep `draft-mtp`
      for `swift15` only if it beats greedy.
      **DONE 2026-11-13 — see `agentic-state/P3.3-NGRAM-FINDINGS.md`:** complementary, the
      prompt decides — `ngram-simple` 3.3x on structured text and nothing on prose *and needs
      no draft model*; `draft-mtp` +80 % on prose.
      **The cold-box arm is DONE 2026-11-18** — the 104 GiB reference model itself
      (`qwen3.8-flash-next-ud-q4-k-xl-262k-cq8`, mlock, ctx 262144, q8_0 KV, `per_layer_token_embd=CPU`,
      Vulkan, argv captured from a real gateway spawn), 200 tokens, median of 2, temperature 0:

      | arm | prose | structured | prefill | acceptance |
      | --- | --- | --- | --- | --- |
      | no speculation | 21.87 | 21.85 | 135.5 | — |
      | `--spec-type ngram-simple` | 21.84 | **35.49** | 137.3 | 0.8798 (161 accepted) |

      **+62 % on structured/repetitive traffic, −0.1 % (noise) on prose, prefill unchanged** — the same
      shape as the 27B and gemma proxies, now on the agent the operator actually serves. It is lossless
      (drafted tokens are verified), and the model has no loadable MTP head, so `ngram-simple` is the
      only speculative lever for it. **Shipped 2026-11-18 as D77 on this agent only** — on the cpu-moe
      sibling the same flag measured *worse* (15.90/16.68 → 13.79/13.81, no drafts at all), so it stays
      off there. Evidence: `archive/evidence/p33.csv` rows `coldbox-*` and `cpumoe-rocm-*`, argv in
      `archive/evidence/p33_coldbox_argv.txt`.
- [x] **P3.4** `--cache-ram` 8192 vs 4096/2048 and on/off `--no-cache-idle-slots`; A/B with and
      without `--mmproj` (mmproj silently disables `cache-reuse`).
      **DONE 2026-11-13 — measurements and the reasoning: `agentic-state/P3.4-CACHE-RAM-FINDINGS.md`.**
      9 arms, dense 27B (`mlock`, ctx 262144, q8_0 KV, MTP `n_max=2`, `--parallel 1`), the sequence
      P1 → P2 (a different prompt) → P1:
      * `--cache-ram ≥ 2048` restores **345 of 349** prompt tokens from the RAM prompt cache
        (**1.1 % re-prefilled**); `--cache-ram 0` restores **0 (100 % re-prefilled)**. 8192 / 4096 / 2048
        are indistinguishable at this prompt size (all 345) — the size buys head-room for more/longer
        states, not speed. Keep **4096** machine-wide (the code default) and let the 104 GiB agent
        lower it to 2048 as the KB recommends.
      * `--no-cache-idle-slots` changes **nothing** with one slot (345 again): upstream saves/restores
        the state of *idle* slots, and with `--parallel 1` the slot is never idle. It is an S>1 flag and
        stays parked with `slots.count`.
      * the **`--mmproj` half is a non-question**: `--cache-reuse` is disabled on *every* shipped agent
        twice over — "not supported by multimodal" with a projector, and "not supported by this
        context" without one (`llama_memory_can_shift()` false; upstream `server-context.cpp:1409-1429`).
        It is not silent: both are `W` lines in the log at default verbosity. The gateway keeps emitting
        `--cache-reuse 256` as harmless explicitness; the only mechanism that saves work on a prefix is
        `--cache-ram`.
      * prefill is unaffected (309 / 308 / 307 / 297 t/s cold, `-cram 0` the slowest, i.e. noise).
      * R5 / §8-5 (blob growth via SWA checkpoints) is **not** answered here: the 27B has no SWA
        (`n_swa == 0`, no `swa` line in the load log), so it needs a kolibri-class window:
        `--slot-save-path` + `POST /slots/0?action=save`, then the same with `--ctx-checkpoints 0`.
- [ ] ~~**P3.5 — backend matrix + KV portability.**~~ **RECOMMEND RETIRING (2026-11-13).** Both halves
      are already decided or unreachable: the backend matrix is settled (D52 — Vulkan for serving,
      ROCm cannot finish `MODE=gpu` at any ctx, and its `MODE=pinned` row is already in the KB §12.2),
      and the cross-backend restore it wants to test is what `allow-cross-backend: false` exists to
      forbid — the manifest records the backend, so a Vulkan blob is refused under ROCm by design. What
      the item would still prove (a Vulkan↔ROCm restore either works or corrupts) cannot be *used* unless
      the operator wants a two-backend deployment, which D52 rules out. Keep `allow-cross-backend: false`
      permanently, and keep the decided line in §3.1 (`R8`). Retiring it removes the last "needs an
      exclusive GPU window" item from P3.

---

## 5. Sequencing

```
P0 (restart) ──► P1 (build+test offline) ──► P2 (test in window) ──► P3 (window)
```

P0 is 4 small edits and buys the memory headroom everything else depends on. P1 is pure gateway
work (integration tests stub `start_llamacpp_process`, never bind 11440/11441). P2's end-to-end
save/restore test shares the window with P3.

---

## 6. Rollout

1. **One checkout at a time.** `gw-server/src/main.rs:271` bakes the config directory in at compile
   time (`env!("CARGO_MANIFEST_DIR")`), production runs `/data0/dev/rust/mai-server/…`. Schema
   changes ship **binary + configs from the same tree**.
2. P0 first (no schema change) → verify on spare ports (`LLAMACPP_LLM_PORT=11450`, `--no-https`,
   `skip_default_embedding_startup`).
3. P1 with dual-read loader so agents convert one at a time.
4. P2 behind `persistence.enabled = false` until the manifest tests pass.
5. Rollback = previous binary + previous config dir; blobs are disposable.

---

## 7. Risk register

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | Silent KV corruption on restore (no upstream validation) | manifest, fail closed, bump `cache-format` on any param change |
| R2 | Save/kill race loses an agent's context | awaited save with timeout; crash → skip |
| R3 | Group explosion (ctx treated as agent-level) → reload per switch | D2 |
| R4 | Reload thrash between two big groups | one group per model; slots within the group |
| R5 | Blob growth on SWA models via checkpoints | **CLOSED 2026-11-18 — keep the default.** Measured on `kolibri-1-q8` (the SWA subject: 50 layers, window 513, every 5th layer full) at two contexts, on the production argv: 7 171 tok → 260.4 MiB blob with checkpoints / 180.2 MiB with `--ctx-checkpoints 0`; 35 141 tok → 807.1 / 727.0 MiB. The checkpoint overhead is a **fixed 80.17 MiB (2 checkpoints)** at both sizes, not a growth term; the marginal rate is 20 496 B/token, exactly the 10 full-attention layers (10 × 4 kv heads × 128 × 2 × 2 B), and the fixed 42.1 MB SWA window region follows from 40 × 513 × 2048 B. Extrapolated to ctx 262 144: 5.04 GiB (0 checkpoints) vs 5.12 GiB (default) — **+1.6 %**, so `--ctx-checkpoints 0` is not worth a behaviour change. Saves took 76–206 ms. Evidence: `archive/evidence/r5-kolibri.txt` |
| R6 | `S > 1` on the 90 GB class does not fit | `S = 1` there; sizing in the design doc |
| R7 | Schema ships without configs | rollout rule 1 |
| R8 | Cross-backend KV restore corrupts state | `allow-cross-backend: false` until P3.5 verifies; manifest records the backend |
| R9 | The two build dirs drift to different commits | rebuild both from one commit; the manifest's `llama-build` refuses mixed blobs |

---

## 8. Open questions (measurement only)

1. Where does prefill time go? (P3.1)
2. Does `512/128` beat `2048/512` on this box, contrary to the current assumption? (P3.2)
3. ~~Is the 26.8 GiB pinned block exactly the `ple` table (→ `-ot 'ple.*=CPU'` reproducible)? (P3.1)~~
   **Answered 2026-11-13:** yes, and it is host-side *by default* — with `load-mode: mmap` the buffer
   sizes are byte-identical with and without `--override-tensor per_layer_token_embd=CPU`
   (`CPU_Mapped 27465.95` / `Vulkan0 78056.39`), and decode is unchanged (21.13 vs 21.15 t/s). The
   override is now wired for explicitness, not because it changes placement.
4. ~~Does `ngram-simple` accept well on the real agentic prompt mix? (P3.3)~~ **Answered 2026-11-18:**
   acceptance 0.8798 on the structured prompt, +62 % decode, prose unchanged — see P3.3 above.
5. ~~Real blob size per agent on `kolibri` (SWA + checkpoints)? (P3.4)~~ **Answered 2026-11-18** — R5:
   the blob is the KV to the byte, checkpoints add a fixed 80.17 MiB (+1.6 % at full ctx), so the
   shipped default stays.
6. Which of the 27 model files are worth keeping? (3 in daily use)

---

## 9. Out of scope

**Dropped on purpose** (raised in the audit, deliberately not planned):

* API key / argv / log redaction — single-operator machine (D13)
* memory guard before spawn — the `mlock` fix addresses the real risk
* rewriting the metadata updater — superseded: P1.1 stores no metadata at all
* fail-fast + "don't advertise unloadable" as separate items — folded into P1.2
* `--metrics`, load-time dashboards — nice, not a point of interest
* retiring the ROCm branch or its HIP env cleanup — **reverses D8: both backends stay** (the
  HIP env fix moved into P0.4 because it affects a path you use)

**Myths to avoid**: more slots for concurrency · `--models-dir` router mode · assuming one
backend is always better ·
`--cpu-moe` as a memory saver on UMA · `q8_0` KV as a memory strategy for hybrid models ·
`HSA_OVERRIDE_GFX_VERSION` as a fix · bigger `-b/-ub` assumed free.
