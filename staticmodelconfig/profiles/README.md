# `profiles/` — the operator's short list

Optional. Loaded **in addition to** `static_config_files/` (the catalogue of every model this box can
serve), and a name may appear only once across both — a silent shadow would make "which configuration
serves this alias" unanswerable.

## When a file belongs here

* You want a few names **you** own, which survive regenerating the 97-file catalogue.
* The variants differ in something a **process** is built from (`ctx-size`, `cache-type-*`,
  `n-gpu-layers`, `spec-*`, `moe-*`, `cpu-moe`, `memory-gib`, the model itself).

## When it belongs in the catalogue as an *alias* instead (P5.3)

If the only difference is `request-defaults` (temperature, top-p/top-k/min-p, penalties,
`reasoning-effort`, `chat_template_kwargs`), it is **not** a second agent: it is an alias of an
existing one, shares its process and its KV identity, and costs no reload.

```jsonc
// in a catalogue file — two names, one process
"aliases": [
  "qwen3.8-27b-low-thinking-ud-q4-k-xl",
  { "name": "qwen3.8-27b-medium-thinking-ud-q4-k-xl",
    "request-defaults": { "reasoning-effort": "medium" } }
]
```

Empty by design: nothing here would currently be better as a *separate agent* than as an alias, and an
example file that duplicates a catalogue entry is noise, not documentation. Add one when you actually
need it; `MAISERVER_AGENTS_DIR` points the gateway somewhere else (path is compile-time otherwise,
`CARGO_MANIFEST_DIR/../staticmodelconfig/agents`).
