//! HTTP surface and model-servicing policy for the gateway.
//!
//! # Layering
//!
//! * [`application`] — routers, request extraction, payload normalisation, DTOs.
//! * [`domain`] — ports (traits) and services (policy): who gets started, when, and how long the
//!   gateway waits for it.
//! * [`infrastructure`] — adapters: the llama.cpp controller, the HTTP client that forwards
//!   requests, the static configuration loader.
//!
//! # Two rules that shape everything
//!
//! 1. **The chat UI's API is frozen.** `/chat/v1/…`, `/api/{n_parallel}/…`, the `/model` and
//!    `/stop` prompt commands, the context-suffixed aliases and the `/v1/models` payload must
//!    keep working. Agent routes are additive. See `docs/PLAN.md` §3.1.
//! 2. **At most one language model is resident.** Every route that serves a model goes through
//!    the same [`domain::ports::ModelsServiceInPort`], so an agent request, a `/model` command
//!    and a chat-UI document load all stop and start the *same* process.

pub mod application;
pub mod domain;
pub mod infrastructure;

pub mod model;

// OVERRIDES FOR ENV-VARS
const DEFAULT_CHAT_LLM_ENV: &str = "DEFAULT_CHAT_LLM";
/// Fallback when `DEFAULT_CHAT_LLM` is unset: the 104 GiB MoE on Vulkan (21.15 t/s decode at 262144 ctx,
/// measured 2026-11-13). Keep this and `.env` in step -- a bare `cargo run` must not serve a different
/// model than the operator scripts do.
const DEFAULT_CHAT_LLM: &str = "qwen3.8-flash-next-thinking-ud-q4-k-xl-cq8";

pub const LLAMACPP_EXECDIR_LLM_ENV: &str = "LLAMACPP_EXECDIR_LLM";
pub const LLAMACPP_EXECDIR_LLM: &str = "/data0/inference/llama.cpp"; // "/data0/inference/llama-cpp-kolibri-1/llama.cpp"

pub const LLAMACPP_EXECDIR_EMBEDDINGS_ENV: &str = "LLAMACPP_EXECDIR_EMBEDDINGS";
pub const LLAMACPP_EXECDIR_EMBEDDINGS: &str = "/data0/inference/llama.cpp";
