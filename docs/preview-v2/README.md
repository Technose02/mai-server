# `static_config_files/` — shape after the refactor (preview only)

Preview files for `docs/llamacpp-runtime-audit.md` §7. **Not loaded by anything** — the loader
only reads `staticmodelconfig/static_config_files/`, so this directory is inert.

## The one rule

| Section | Changes require… | Examples |
| --- | --- | --- |
| `identity` | a process restart | `model-path`, `mmproj-path`, `model-draft` |
| `runtime` | a process restart | `ctx-size`, `n-gpu-layers`, `cache-type-*`, `spec-type`, `tensor-overrides` |
| `request-defaults` | **nothing** — injected into the request body | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `chat_template_kwargs`, `reasoning_effort` |
| `aliases` | **nothing** — alias → extra `request-defaults` | thinking / non-thinking names the UI already sends |
| metadata | never stored — read from the GGUF header at startup | `n_params`, `size`, `n_embd`, `n_ctx_train`, `capabilities` |

So an alias may only override `request-defaults`. If two aliases differ in `runtime`, they are
two models and will always cost a reload — which is the reason to delete those variants rather
than model them.

## Before / after

| | today | after |
| --- | --- | --- |
| files in `static_config_files/` | 129 | 27 model files + 1 `host-policy.json` |
| `/v1/models` ids | ~500 (129 × up to 6 ctx aliases) | 27 + aliases as *names*, not as processes |
| ids that cannot start | 34 configs | 0 (filtered at load) |
| thinking ↔ non-thinking | full reload (~57 s) | 0 s, same PID |
| `max` ↔ `small` context | full reload | 0 s (single 262144 ctx per model) |
| sampling change | full reload | 0 s |
| declared `size`/`n_params` | wrong by 3×–7× | derived from the GGUF, cannot drift |

## Focus models: what maps to what

| old alias (used by the UI) | new | reload on switch? |
| --- | --- | --- |
| `qwen3.8-flash-next-thinking-iq4-xs-cq8-max` | `qwen3.8-flash-next` | — |
| `qwen3.8-flash-next-no-thinking-iq4-xs-cq8-max` | same file, `enable_thinking:false` | no |
| `qwen3.8-flash-next-thinking-iq4-xs-max` | same file | no |
| `qwen3.8-flash-next-thinking-iq4-xs` (no `cq8`) | **dropped** — differs in `cache-type-k/v`, i.e. a 93 GB reload to save ~1.7 GiB of KV | — |
| `qwen3.8-27b-thinking-swift15-gsq-rco-iq3{,-cq8}{,-max}` | `qwen3.8-27b-swift15` | — |
| `kolibri-1-q8`, `kolibri-1-q8-cq8`, `…-small` | `kolibri-1` | — |

The `*-min/-tiny/-small/-moderate/-large` multiplication disappears entirely: it existed only to
let a client pick a context size, and every variant was a separate process with a separate load.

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