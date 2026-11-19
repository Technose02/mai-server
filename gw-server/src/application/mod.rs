use crate::model::{ApplicationConfig, SecurityConfig};
use axum::routing::Router;
use std::sync::Arc;

pub mod middleware;
pub mod model;
// the shared plumbing every completion request uses (neutral: neither chat nor api semantics)
mod completions;
// the chat surface - deliberately llama.cpp-shaped and slated for removal (see the file's header)
pub mod chat_router;
// the api surface - this is what survives the chat surface's removal
mod openairouter;

mod stablediffusionrouter;

pub fn open_ai_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
) -> Router {
    openairouter::create_router(config, security_config)
}

/// The chat surface: the `/chat` UI proxy, the tracked chat model route, `/model` and `/stop`.
/// Separate on purpose - it is on its way out, so `main.rs` merges it explicitly.
pub fn chat_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
    options: chat_router::ChatUiOptions,
) -> Router {
    chat_router::create_router(config, security_config, options)
}

pub fn stable_diffusion_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
) -> Router {
    stablediffusionrouter::create_router(config, security_config)
}
