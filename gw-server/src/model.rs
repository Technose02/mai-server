use crate::domain::ports::{
    ModelManagerServiceInPort, ModelsServiceInPort, OpenAiRequestForwardPServiceInPort,
    StableDiffusionServiceInPort,
};
use std::{borrow::Cow, sync::Arc, time::Duration};

/// Idle interval for the JSON whitespace keepalive on non-streaming completions
/// (`--nonstream-json-keepalive`). Chosen to sit well below common 30 s proxy/NAT idle
/// timeouts while adding only a handful of bytes to a long response.
pub const NONSTREAM_JSON_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

pub trait SecurityConfig: Send + Sync + 'static {
    fn get_apikey(&self) -> Option<Cow<'_, str>>;
}

pub trait ApplicationConfig: Send + Sync + 'static {
    fn openai_chat_completions_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort>;
    fn openai_embeddings_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort>;
    fn languagemodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort>;
    fn embeddingmodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort>;
    fn models_service(&self) -> Arc<dyn ModelsServiceInPort>;
    fn stable_diffusion_service(&self) -> Arc<dyn StableDiffusionServiceInPort>;

    /// When `Some(interval)` (the `--nonstream-json-keepalive` deployment switch), a
    /// non-streaming JSON chat completion gets an early `200 OK` `application/json` response
    /// with one JSON whitespace byte every `interval` while activation/forwarding is still
    /// running. `None` (the default) preserves the historical status semantics, including
    /// `503` on activation failure.
    fn nonstream_json_keepalive_interval(&self) -> Option<Duration> {
        None
    }
}
