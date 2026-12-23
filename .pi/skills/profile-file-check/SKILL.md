---
name: profile-file-check
description: Fast existence/readability check over every file the active model profiles reference - models, mmproj, drafts, LoRA adapters, the llama-server binaries, and any other path in a profile. Use when asked to check that a profile's referenced files exist and can be opened, before starting the gateway or after a catalogue change. Read-only; never spawns a process; never touches the model files beyond a 4-byte probe.
compatibility: Linux box; python3 stdlib only; the mai-server-vibe catalogue in staticmodelconfig/static_config_files/.
---

# Profile file check

One command: `scripts/file-check.py` — checks that every file an active profile references
exists, is a regular file, and opens read-only (probe reads 4 bytes, never the whole GGUF).

**Active profiles only** — every `*.json` in `staticmodelconfig/static_config_files/` (direct
children, not `archived/`). The loader ignores `archived/`; so does this check. A profile
fails if any of its referenced files fails; the exit code is non-zero if anything failed.

## Usage

```bash
python3 .pi/skills/profile-file-check/scripts/file-check.py [repo-root]
```

`[repo-root]` defaults to the repo root (four levels up from the script). Output is a per-file
table — `[OK] field path` with size, or `[FAIL] field path` with the reason — then a summary
line: `summary: N profiles, M referenced path(s), X OK, Y FAIL`. Exit code 1 if any FAIL.

## What is checked

- The `model.lora-path` adapter and `model.model-draft` model are path strings like any other
  `.gguf` and are checked by the same rule.
- Every string value in the JSON that looks like a path (leading `/`, `~`, `./`/`../`, any
  path separator, or a known file suffix: `.gguf`, `.bin`, `.json`, `.jsonl`, `.txt`, `.csv`,
  `.md`, `.safetensors`, `.yaml`, `.yml`, `.toml`, `.ini`, `.jinja`, `.py`, `.sh`, `.vocab`,
  `.tokenizer`, `.xml`, `.model`, `.dict`).
- Fields named `executable` (i.e. `backend.config.executable`) additionally require the exec
  bit — that is the binary the gateway spawns.
- A model file whose name matches `*-000NN-of-NNNNN.gguf` is a numbered shard: every sibling
  shard (same prefix, all `of-N` indexes) is checked too, and reported as `model.shard`.
- Absolute paths are used as-is; relative paths are resolved against the profile's directory.
- Non-path strings (enum values like `draft-mtp`, `mlock`, `llama-cpp`) are skipped.

## What is not covered

- The files referenced by a profile's *runtime* values (e.g. nothing else today).
- Anything in `archived/` — that is the off-catalogue shelf, intentionally out of scope.
- Whether the referenced files are *correct* for the model (a real GGUF header check is
  `probe-load.sh` in the update-llama-cpp skill, which spawns a backend — this check spawns
  nothing).

## Why a 4-byte probe and not a full read

A 40 GB GGUF must not be streamed just to prove it opens. `open()` + 4 bytes proves existence,
permission and filesystem health; the size printed is `stat`, never a read. That is the whole
point of the check being cheap enough to run after every catalogue edit.
