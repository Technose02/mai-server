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
pub const DEFAULT_LLM_ENV: &str = "DEFAULT_LLM";
/// The **default language model** — the alias a model-less request resolves to, on the API routes
/// long-term and on the chat route (which tracks its own alias and falls back to this one).
///
/// It is no longer called `DEFAULT_CHAT_LLM`: the chat surface is on its way out (see
/// `application/chat_router.rs`) while "there is a default model" is a concept the API keeps.
///
/// **Never point this at a model whose footprint exceeds ~half of RAM.** Measured 2026-11-13: with the
/// 104 GiB MoE as the default, opening the chat page started an 82 GiB device allocation; with the
/// embeddings backend and the desktop on the same iGPU the Vulkan device was lost
/// (`amdgpu_vm_validate() failed`, `vk::Queue::submit: ErrorDeviceLost`) and the machine froze.
/// The 27B (18 GiB, 18.2 t/s with its MTP head) leaves the desktop room. The big profiles stay
/// available by name for a deliberate switch on a cold box. Keep this and `.env` in step.
pub const DEFAULT_LLM: &str = "qwen3.8-27b-swift15-gsq-rco-iq3-cq8-max";

/// The **default embeddings model** — the alias a `/api/v1/embeddings` request without one resolves
/// to, and what `--eager-embeddings` starts at boot. Symmetric with [`DEFAULT_LLM`] so the deployment
/// has one place per role instead of a literal buried in the service.
pub const DEFAULT_EMBEDDINGS_ENV: &str = "DEFAULT_EMBEDDINGS";
pub const DEFAULT_EMBEDDINGS: &str = "embeddinggemma2";

pub const LLAMACPP_EXECDIR_LLM_ENV: &str = "LLAMACPP_EXECDIR_LLM";
pub const LLAMACPP_EXECDIR_LLM: &str = "/data0/inference/llama.cpp"; // "/data0/inference/llama-cpp-kolibri-1/llama.cpp"

pub const LLAMACPP_EXECDIR_EMBEDDINGS_ENV: &str = "LLAMACPP_EXECDIR_EMBEDDINGS";
pub const LLAMACPP_EXECDIR_EMBEDDINGS: &str = "/data0/inference/llama.cpp";
