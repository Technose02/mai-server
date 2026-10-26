# AGENTS.md — how to work in this repo

Read this before touching anything. It exists because an agent twice OOM-killed the production
`llama-server` from this tree, and because the work is done in small verifiable steps against a
design doc, not ad hoc.

Authoritative documents, in reading order:

| file | content |
| --- | --- |
| `agentic-state/PROGRESS.md` | task list, exact current step, resume recipe |
| `docs/kv-cache-profiles.md` | KV-cache profile design (§4 routing, §5 profiles, §10-13 flags/policy, §17 phases) |
| `docs/PLAN.md` | decisions D1-D27, §3.1 API contract, measured results |
| `docs/llamacpp-runtime-audit.md` | why the runtime looks the way it does (evidence) |
| `docs/unreviewed-areas.md` | what is **not** verified |
| `README.md` | operator-facing surface, flags, behaviour |

`agentic-state/` is gitignored working state: it is written for the *next* session, which has no
memory of this one. Never commit it, never delete it.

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
and compare with `available`.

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

Optional hardening: `printf -- -900 > /proc/$!/oom_score_adj` in `run_*.sh`, so a process that
overreaches kills itself instead of the model.

## 2. Step discipline

* One step per commit, message prefix `P2 step N: …`, every commit green (see the script).
* Small commits. Report **what** changed, **why**, and **how it was verified** — then stop.
* Docs change in the same commit as the behaviour they describe (PLAN status block, README
  surface/flags, `unreviewed-areas.md` for new findings).
* **Never `cargo fmt --all`** (it reformats unrelated files). Format only the files you touched.
  Measured 2026-10-26 with `rustfmt 1.9.0-stable` / `rustc 1.98.0`: **the tree is rustfmt-clean**
  (0 diffs over all 113 tracked `.rs` files, `--edition 2024`), so the old note about
  `openairouter.rs` "carrying 12 pre-existing diffs" no longer applies — that count was measured
  under an older rustfmt. The rule stays for the reason behind it rather than the dirt: there is
  **no `rust-toolchain.toml`**, so any `rustup update` can make a current rustfmt disagree with
  the whole tree again, and a repo-wide reformat is an operator decision, never an agent's.
* Never `git add -A`: `latest_checkpoint.jsonl` in the root is an untracked harness dump and
  `agentic-state/` is gitignored on purpose. Both have been in `.gitignore` since 2026-10-26 —
  the rule is what keeps a *tracked* accident out of the index.
* No timeouts, guards or refactors the operator did not ask for. No scope creep. Decisions already
  in `docs/PLAN.md` (D1-D27) are not reopened without asking.
* Verify before asserting: read the installed source / `--help` / `/proc` / sysfs / the live logs /
  the upstream llama.cpp tree (`/data0/inference/llama.cpp`, build 11829 = commit 184f65360). Not
  blog posts, not comments, not memory. If a previous claim of yours turns out wrong, say so plainly
  with the evidence — that has happened here more than once.

## 3. Facts that must not be re-learned

* Exactly one `llama-server` (`--parallel 1`, `id_slot 0`); a model switch is stop + start.
* **No wall-clock timeouts** on load/save/restore (D20). The wait ends on success, an unresolvable
  name, or 4 consecutive backend deaths.
* `mlock` is the default: `mmap` hangs on the ROCm path for the 93.7 GB model (>120 s, memory *not*
  exhausted) while it works on Vulkan. `mmap` stays opt-in per agent.
* The ctx suffix in the alias **is** the transport for the context size (`…-max` = 262144),
  bounded by the agent's `ctx-size` (D19). Keep it.
* Sampling / `chat_template_kwargs` / `reasoning_effort` are per-request payload defaults, never
  process identity. `reasoning` / `reasoning_budget` stay process flags (llama.cpp has no other way).
* Orphaned children re-parent to `systemd --user`, **not** pid 1; they are reaped at startup by
  binary + port, and a busy port is reported explicitly.
* The chat UI is llama.cpp's own bundle proxied under `/chat`, document-relative — a
  `/{profile}/chat/` prefix needs no UI change.
* The KV-cache directory is claimed with `flock(<dir>/.lock)` at startup and held for the life of the
  process. A second gateway that points at the same directory starts anyway and runs **without**
  persistence (D30) — that is what makes a probe instance safe; the hazard is only ever the backend
  *ports*. The default location is `<dir of the executable>/persisted_kv_caches`, i.e. per checkout
  and per profile (`target/debug` vs `target/release`).
* Flags are a hand-rolled `args.next()` loop in `gw-server/src/main.rs` (no clap). Defaults come
  from `Default::default()` impls that read env and log the fallback; CLI wins over env.
* Production runs from a **different checkout** (`/data0/dev/rust/mai-server`). Nothing here
  affects it until the operator restarts from the right tree. The operator starts/stops services.

## 4. Verification

No hand-over script and no session-end ceremony: verify in the session that made the change, with
plain cargo:

```bash
cargo check --workspace --lib --bins --tests -j 1     # 30 examples excluded
cargo test  -q --workspace --lib                      # 76 passed + 1 ignored
cargo test  -q -p gw-server --bin gw-server           # 11  (--lib does NOT run bin tests)
cargo test  -q -p gw-server --test chat_ui_integration # 31  (mocks only, ~20 s)
```

Commit only after those are green, and report what was verified. A step that needs a **second live
gateway** (the startup log, port behaviour, a real request) is fine whenever the ladder allows it:
spare backend ports (rule A of § 1), and `--no-default-embedding-startup` / `--no-chatui-model-ensure`
unless the step is about loading a model on purpose.

## 5. Current open decisions

* KV persistence is inert until **phase 3**: 2.1 parses/logs flags and gates the `/{profile}/…`
  routes on the enabled subset, 2.2 creates + locks the cache directory and reports the filesystem
  under it (and refuses a second writer), 2.3 sweeps the directory before the first spawn, 2.4 passes
  the canonical directory to the spawned LLM backend as `--slot-save-path` (reaping runs above the
  sweep, D33), and 2.5 builds the slot client against the verified wire (D35) — but nothing is
  saved or restored until 3.x, and nothing triggers a save. Decision
  taken in 2.1: a **defined but disabled profile is a 404 at route
  time**, not routed-and-then-not-persisted (one gate for URL surface and persistence set). Decision
  taken in 2.2: an **unusable cache directory disables persistence for that run instead of stopping
  the gateway** (D30).
* Resumable-stream isolation is **open, not to be fixed casually**: there is no gateway-side stream
  registry; the identity is built client-side and lives in llama.cpp's `g_stream_sessions`; the UI's
  replay offset is per conversation id in `localStorage`. Evidence: `unreviewed-areas.md` §16b.
  Ask before touching it.
* **Before 3.2, two decisions (ask, do not assume):** (1) nothing serializes the §9 activation
  (`save → stop → start → restore`) across concurrent requests, while a differing start cancels the
  running process — proposed: one activation lock for the single LLM slot, held across
  `wait_until_served` (`unreviewed-areas.md` §20g); (2) the config key hashes the **configured**
  `model_path` while design §6/§8 say **canonical** — file name and manifest must hash the same
  string or sweep rule 4 deletes every cache (`unreviewed-areas.md` §20f).
* The KV **plumbing** (phase 2) is complete: flags, directory + lock + report, sweep,
  `--slot-save-path` in the LLM spawn (D33 reap order), and the slot client (D35 wire). What stops
  the "reload costs minutes" pain is **phase 3** — the save/restore orchestration, dirty flags,
  budget eviction and the `/stop` save (design §9, §13, §14). It is the next work, not an open
  question.
