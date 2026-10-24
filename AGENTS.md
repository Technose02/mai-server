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

## 1. One real backend at a time

Ryzen AI MAX+ 395 / Radeon 8060S, 124.9 GiB unified memory, **no separate VRAM** (GTT is the pool,
~115 GiB). The resident language model (93.7 GiB weights, mlock'ed, ~110 GiB GPU-side) leaves about
17 GiB `available`. That is the whole constraint: **a second inference process does not fit**, and
when the pool runs out the kernel takes the largest victim — the model, at `oom_score_adj=100`.

Two rules, and both are about **processes**, not about builds:

1. **Never start a second gateway or `llama-server` while one serves a model.** The gateway *reaps*
   orphans by binary + backend port, so with the default 11440/11441 a second instance **kills the
   live model**. Probing the live surface needs spare ports (`--llamacpp-llm-port 11999
   --llamacpp-embeddings-port 11998`), `--no-default-embedding-startup` and
   `--no-chatui-model-ensure`.
2. **Never exec a real inference backend next to a resident model**: the 24 `sd-cli` examples
   (`cargo run -p inference-backends --example …`) and the `#[ignore]`d `run_krea2_job_works`
   (`cargo test -p inference-backends --lib -- --ignored`). sd-cli loads krea-2 *on top of* the LLM
   in the same pool — that is what OOM-killed the machine twice (`Out of memory: Killed process …
   (llama-server)`, sd-cli in the dump), not compiling.

Compiling and testing are **not** the problem — the workspace is mock-based
(`chat_ui_integration.rs` included: "mocks (zero RAM, no llama-server processes)"),
`cargo check --workspace --all-targets` is seconds when warm, and the gate set in § 4 runs with the
93.7 GB model resident. So the rules are **conditional on the headroom you measure**, not on fear:

```bash
free -g | awk 'NR==2{a=$7} NR==3{printf "available %d GiB, swap used %d/%d GiB\n", a, $3-$4, $2}'
```

| available | do freely | needs care | never |
| --- | --- | --- | --- |
| **≥ 40 GiB** (no large model loaded) | everything: `--all-targets`, examples, `-- --ignored`, a second gateway on spare ports | a big sd-cli model — it wants tens of GiB for itself | a second gateway on the **default** ports (reaper, rule 1) |
| **12-40 GiB** | `cargo check --workspace --all-targets`, every mock test, the § 4 gates | `cargo run --release` (link peak), `cargo bench` | any second inference process: sd-cli example, `-- --ignored`, another gateway |
| **< 12 GiB** or swap ≥ 90 % | check / test the crates you touched, `-j 4` | the integration test (link peak + 20 s) | the above, and any probe — finish the edit and tell the operator instead |

The ladder rests on two measured facts: the gate set costs ~1-2 GiB peak with the model resident, and
**sd-cli + krea-2 was fatal at 17 GiB available** — "exec a real backend" therefore only ever happens
in the top row, which in practice means *after the LLM has been stopped*.

Optional hardening: `printf -- -900 > /proc/$!/oom_score_adj` in `run_*.sh`, so an accidental second
backend kills itself instead of the model.

## 2. Step discipline

* One step per commit, message prefix `P2 step N: …`, every commit green (see the script).
* Small commits. Report **what** changed, **why**, and **how it was verified** — then stop.
* Docs change in the same commit as the behaviour they describe (PLAN status block, README
  surface/flags, `unreviewed-areas.md` for new findings).
* **Never `cargo fmt --all`** (it reformats unrelated files). Format only the files you touched.
  `openairouter.rs` carries 12 pre-existing rustfmt diffs and `chat_ui_integration.rs` 1 — leave them.
* Never `git add -A`: `latest_checkpoint.jsonl` in the root is an untracked harness dump and
  `agentic-state/` is gitignored on purpose.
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
* Flags are a hand-rolled `args.next()` loop in `gw-server/src/main.rs` (no clap). Defaults come
  from `Default::default()` impls that read env and log the fallback; CLI wins over env.
* Production runs from a **different checkout** (`/data0/dev/rust/mai-server`). Nothing here
  affects it until the operator restarts from the right tree. The operator starts/stops services.

## 4. Verification

No hand-over script and no session-end ceremony: verify in the session that made the change, with
plain cargo:

```bash
cargo check --workspace --lib --bins --tests -j 1     # 30 examples excluded
cargo test  -q --workspace --lib                      # 39 passed + 1 ignored
cargo test  -q -p gw-server --bin gw-server           # 7   (--lib does NOT run bin tests)
cargo test  -q -p gw-server --test chat_ui_integration # 31  (mocks only, ~20 s)
```

Commit only after those are green, and report what was verified. Something that needs a second live
gateway (the startup log, port behaviour, a real request) is a step of its own, with rule 1 of § 1
applied: spare ports, `--no-default-embedding-startup`, `--no-chatui-model-ensure`.

## 5. Current open decisions

* KV persistence is inert until 2.2-2.4: 2.1 parses/logs flags and gates the `/{profile}/…` routes
  on the enabled subset. Decision taken in 2.1: a **defined but disabled profile is a 404 at route
  time**, not routed-and-then-not-persisted (one gate for URL surface and persistence set).
* Resumable-stream isolation is **open, not to be fixed casually**: there is no gateway-side stream
  registry; the identity is built client-side and lives in llama.cpp's `g_stream_sessions`; the UI's
  replay offset is per conversation id in `localStorage`. Evidence: `unreviewed-areas.md` §16b.
  Ask before touching it.
* Manual KV save/restore (2.4 `--slot-save-path` + 2.5 slot client) is the shortest route to
  stopping the "reload costs minutes" pain — worth prioritising over the rest of phase 2.
