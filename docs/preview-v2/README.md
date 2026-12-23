# `static_config_files/` — shape after the refactor (preview only)

**Updated 2026-11-13 (evening)** — the three files in this directory were re-applied after an
over-broad `git checkout` during a cleanup lost the operator's edits. What was re-applied is what
the docs themselves demanded, verified against the code, not a guess at the lost text:

* `spec-type` is **one string** (`--spec-type` takes one value; the CLI comma-joins several
  types). `["ngram-simple"]` never deserialised into `Option<String>`, so the example could not
  load at all.
* `kv: {persist, slots}` is **not** a field of `AgentConfiguration`; it is silently ignored (no
  `deny_unknown_fields`). The real knobs are host-level (`--kv-cache-*`) and `slots` is not
  implemented. Both files now carry a `_kv_comment` saying so instead of a block that pretends.
* `load-mode` in `host-policy.json` is **`mlock`**, not `mmap`/`auto` (P0/D55) — `auto` resolves to
  read-into-buffers on an iGPU and `mmap` is the userptr path that froze the box twice.
* `batch-size`/`ubatch-size` are **2048/512** (P3.2 measured), `cache-ram-mib` is the machine
  default **4096** (not 8192), and `memory-guard.reserve-gib` is **24** (8 measured too small).
* The IQ4_XS example points at shard `…-00004.gguf` (four shards), matching the real config, and
  declares **no** `memory-gib`: that model is ~87 GiB resident and `mmap`-only, and an under-stated
  guard is worse than an absent one (the shipped `qwen3.8-flash-next-*iq4-xs*` agents omit it too).

**Status: implemented.** The real `staticmodelconfig/static_config_files/*.json` now use this
shape (migrated in P1.1c, 95 files). This directory is kept as the design reference only; it is
not loaded by anything. Differences to the shipped schema: the real files use `model.model-path`
/ `model.mmproj-path` (not `path`/`mmproj`).

**Updated 2026-11-13** — since this preview was written, P2 and P3 landed: the persistence knobs are
real (`--kv-cache-persistence-location`, `--kv-cache-max-gb`, `--kv-cache-max-age-days`,
`--kv-cache-min-tokens`, `--kv-cache-profiles`, `--slot-save-path`), and a profile switch saves,
stops, reloads and restores. Still **not** implemented: the `aliases` mechanism (P5.3 — until then a
thinking/non-thinking variant is still its own file, though variants differing only in
`request-defaults` already share one process through the group key) and the `slots` block (there is
exactly one live slot today; see `agentic-state/SLOTS_VS_PROFILES.md`).

## The one rule

| Section | Changes require… | Examples |
| --- | --- | --- |
| `identity` | a process restart | `model-path`, `mmproj-path`, `model-draft`, `lora-path` |
| `runtime` | a process restart | `ctx-size`, `n-gpu-layers`, `cache-type-*`, `spec-type`, `tensor-overrides` |
| `request-defaults` | **nothing** — injected into the request body | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `chat_template_kwargs`, `reasoning_effort` |
| `aliases` | **nothing** — alias → extra `request-defaults` | thinking / non-thinking names the UI already sends |
| metadata | never stored — read from the GGUF header at startup | `n_params`, `size`, `n_embd`, `n_ctx_train`, `capabilities` |

So an alias may only override `request-defaults`. If two aliases differ in `runtime`, they are
two models and will always cost a reload — which is the reason to delete those variants rather
than model them.

## Before / after

> **Nothing in the existing API changes.** The table below is about *config files* on disk and
> about what a client can additionally use. `/chat/v1/…`, `/api/{n_parallel}/…`, `/model`,
> `/stop`, the ctx-suffixed aliases and the `/v1/models` payload stay exactly as they are;
> agent routes (`/agent/{agent}/v1/…`, `GET /agents`) are added beside them.

| | today | after |
| --- | --- | --- |
| files loaded for agents | — | the operator's agent files (3 to start, count is config) |
| files in `static_config_files/` | 129 (34 deprecated) | 95 — the 34 configs pointing at removed model/mmproj files are deleted |
| `/v1/models` payload | ~500 ids from 129 configs × up to 6 ctx aliases | **unchanged** |
| ids that cannot start | 34 configs | 0 (unloadable configs are filtered at load) |
| thinking ↔ non-thinking (legacy alias) | full reload (~57 s) | 0 s, same PID — sampling/template now travels in the request body |
| sampling change (legacy alias) | full reload | 0 s, same PID |
| `max` ↔ `small` context (legacy alias) | full reload | full reload — unchanged, and intended: the suffix *is* how a context size is requested, bounded by `runtime.ctx-size` |
| agent switch | — | stop + start, exactly like a model switch; at most one LLM process |
| declared `size`/`n_params` | wrong by 3×–7× | derived from the GGUF, cannot drift |

## Focus models: what happens to the names the UI already sends

Legacy aliases keep resolving to **their own existing configuration**, unchanged. An agent file
is a *new* name (or an explicit alias list) on top; it never redirects an old name to different
construction parameters.

| old alias (used by the UI) | behaviour after the change | reload on switch? |
| --- | --- | --- |
| `qwen3.8-flash-next-thinking-iq4-xs-cq8-max` | unchanged | — |
| `qwen3.8-flash-next-no-thinking-iq4-xs-cq8-max` | unchanged result; now served by the same process as the line above (only `request-defaults` differ) | **no** |
| `qwen3.8-flash-next-thinking-iq4-xs-max` | unchanged result; same process again | **no** |
| `qwen3.8-flash-next-thinking-iq4-xs` (no `cq8`) | unchanged — different `cache-type-k/v`, so its own configuration and its own process | yes, as today |
| `qwen3.8-27b-thinking-swift15-gsq-rco-iq3{,-cq8}{,-max}` | unchanged | unchanged |
| *new* `/agent/coder/v1/…` | new name for a fixed agent configuration | stop+start, like any model switch |
| `kolibri-1-q8`, `kolibri-1-q8-cq8`, `…-small` | unchanged | unchanged |

What disappears is only the *need* to create a new config file per thinking/sampling variant —
not the old names themselves. No new `*-min/…/-max` variants are created either: the existing
ones stay accepted (the UI uses them) and still select their own process context, bounded by the
agent's configured `runtime.ctx-size`; agent names are added beside them.

## Migration without a big-bang rewrite

1. Add a `schema-version` field (or `#[serde(untagged)]` dual-read): old flat files keep working,
   new files are converted lazily, one model at a time.
2. Convert the three models in daily use first (files above), leave the rest untouched.
3. Only after the new loader is proven: delete or `archive/` the unused 100+ files.
4. Do **not** mechanically convert 129 files — 27 real model files exist, 3 are in use.

## Rollout footgun

`gw-server/src/main.rs:271` resolves the config directory at **compile time**
(`env!("CARGO_MANIFEST_DIR")`), and production currently runs the binary from
`/data0/dev/rust/mai-server/target/release/gw-server`, not from this tree. A schema change
therefore ships as *binary + configs together*, from the same checkout, or the running gateway
will read the wrong directory. Decide this before the first config edit reaches `mai-server/`.