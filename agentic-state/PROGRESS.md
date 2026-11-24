# PROGRESS — a pointer

The live handoff is **`agentic-state/HANDOFF-NEXT-SESSION.md`** (rewritten 2026-11-20), and
**`agentic-state/SESSION-PROMPT.md`** is the ready-to-paste first message for the next session.

| | |
|---|---|
| branch / tip | `vibed`, tip = the commit carrying this file |
| gates | **89 + 16 + 43 + 83 (+1 ignored) + 13**, `cargo fmt --all --check` empty |
| done | vocabulary rename, A0 (ten slots), A1 (required `backend`), A2a/A2b/A2c (per-profile executable → identity → build set), A5 (SD executable), D80, engine upgrade to llama.cpp `b94959a64` (adopted in all 49 profiles), A3 + B1a/B1b/B1c (`SlotCacheOutPort`), **D81: `inkling-2-mini-ud-q8-k-xl-cq8` added — 50 profiles, first one on build 12679**, **D82: file renamed to `.gguf`, backend choice measured (Vulkan 1.55× pp / 1.27× tg over ROCm on the same model), `memory-gib` re-measured on the live desktop (26.70/30.10 GiB), `docs/model-onboarding.md` + three tracked probe harnesses** |
| next | C1 (`EngineLaunch`) → B2/B3 → C2 → C3. **Queued (operator 2026-11-24): the catalogue-wide build-adoption pass** — each profile's captured argv benched on 12557 vs 12679 per backend, pp/tg + `MemAvailable` delta, then repoint `backend.config.executable` in bulk (procedure in `docs/model-onboarding.md` §6, work item in `HANDOFF-NEXT-SESSION.md` §1) |
