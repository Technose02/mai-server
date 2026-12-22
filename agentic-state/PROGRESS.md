# PROGRESS — a pointer

The live handoff is **`agentic-state/HANDOFF-NEXT-SESSION.md`** (rewritten 2026-11-20), and
**`agentic-state/SESSION-PROMPT.md`** is the ready-to-paste first message for the next session.

| | |
|---|---|
| branch / tip | `vibed`, tip = D101 commit (2026-12-22 cycle: build 13604 `eab7ba7ffc` adopted for flint, swift15, inkling-2-mini-ud-q8, flash-next-262k; then D101 adopted the 13 missed active profiles — 3 NemoChonk, bge-m3, qwen3-embedding-8B, 2 Inkling-2-Mini, 4 qwen3.8-27B, 2 qwen4-35B; 4 old trees kept as rollback candidates; skill scope now all 21 active profiles) ← D100 (13604 adopted for four) ← D99 (13562 adopted for same four; ROCm 10.2 notes) ← D98 (13449 adopted for inkling-ud + flash-next) ← D97 (13407 adopted for flint, swift15, inkling-ud; prefer new unless worse) |
| gates | **91 + 16 + 43 + 85 (+1 ignored) + 21**, `cargo fmt --all --check` empty (TMPDIR on disk: /tmp is tmpfs and trips the ephemeral-filesystem warning test) |
| done | vocabulary rename, A0 (ten slots), A1 (required `backend`), A2a/A2b/A2c (per-profile executable → identity → build set), A5 (SD executable), D80, engine upgrade to llama.cpp `b94959a64` (adopted in all 49 profiles), A3 + B1a/B1b/B1c (`SlotCacheOutPort`), **D81: `inkling-2-mini-ud-q8-k-xl-cq8` added**, **D82: onboarding doc + measured backend choice**, **D83/D84: ternary-bonsai-2.5-27b-q2-0-mtp is the default chat model**, **D85: kolibri 1.1 ships on a build of PR #32891 (`build-vulkan-5f4d222898`, `b12572-5f4d22289`), with `data/forks.tsv` + `fork-check.sh` and `builds-audit.sh` book-keeping**, **D86/D87: `listed-variants` decides what `/v1/models` advertises — discovery only, and the default is *nothing* (a file opts in)** |
| next | **2026-12-22 cycle: done, see docs/PLAN.md D100/D101 and README build-stamp paragraph (21 active, all Vulkan, 4 builds; tip 13604 `eab7ba7ffc`; 17 profiles on 13604).** All active profiles (including NemoChonk and all previously CANDIDATE profiles) are now checked on 13604; the skill requires every non-archived catalogue profile each cycle. Next cycle: archive the 4 rollback candidate trees (`08dc1cea9e`, `59b716523f`, `d0a75b311e`, `ee4671584c`), re-check the 4 kept-pin profiles (kolibri fork until PR #32891 merges), and keep `targets.tsv` at all 21 active profiles. **Queued (operator 2026-11-24): the catalogue-wide build-adoption pass** — procedure in `docs/model-onboarding.md` §6, work item in `HANDOFF-NEXT-SESSION.md` §1. **Operator is opting in to `listed-variants` himself** (D87, 2026-11-30): the default is *nothing published*, so `/v1/models` is an empty list until a file lists names. Nothing is queued for the slot here — but expect the list to stay empty until the operator edits `staticmodelconfig/static_config_files/*.json` |

## Kolibri 1.1 — SHIPPED 2026-11-30 (D85)

`kolibri-1.1-q8` serves on `build-vulkan-5f4d222898` (PR #32891 head, `b12572-5f4d22289`), the
75 GB Q8_0 at `mlock`, ctx 262144, `memory-gib 80`; measured 984 pp / 37.3 tg (Vulkan). Verified
live 2026-11-30: the gateway loaded it and answered a completion. The earlier "cannot be loaded"
section is obsolete — the merged `kolibri1.cpp` creates `ffn_gate_inp` for every layer while the GGUF
has 2 dense leading layers, which is exactly what the PR fixes. `fork-check.sh` must answer
`MAINLINE-READY` the day the support merges, at which point the profile is repointed and the row in
`data/forks.tsv` deleted (D85). Details: `docs/PLAN.md` D85, `docs/unreviewed-areas.md` §43.
