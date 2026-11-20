# PROGRESS — a pointer

The live handoff is **`agentic-state/HANDOFF-NEXT-SESSION.md`** (rewritten 2026-11-20), and
**`agentic-state/SESSION-PROMPT.md`** is the ready-to-paste first message for the next session.

| | |
|---|---|
| branch / tip | `chat-model-tracking`, tip = the commit carrying this file |
| gates | **163 + 13 + 43 + 26 (+1 ignored) + 13**, `cargo fmt --all --check` empty |
| done | vocabulary rename, A0 (ten slots), A1 (required `backend`), A2a/A2b/A2c (per-profile executable → identity → build set), A5 (SD executable), D80, engine upgrade to llama.cpp `b94959a64` (adopted in all 49 profiles) |
| next | A3 (`cache_root`) → B1 (`SlotCacheOutPort`, store into the engine) → C1 (`EngineLaunch`) → B2/B3 → C2 → C3 |
