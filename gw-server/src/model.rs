use crate::domain::ports::{
    ModelManagerServiceInPort, ModelsServiceInPort, OpenAiRequestForwardPServiceInPort,
    StableDiffusionServiceInPort,
};
use std::{borrow::Cow, sync::Arc};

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

    /// How many entries of the profile table are enabled (`--kv-cache-profiles`, **the first N
    /// table entries** — entry 0 is the chat profile and is not a URL, so the default of 3 routes
    /// `slot-1` and `slot-2`; see `Profile::has_url_segment`). Gates the `/{profile}/api/v1/…` routes:
    /// a defined but disabled profile is a `404`, so the URL surface and the set of profiles KV
    /// persistence may write are always the same set (docs/kv-cache-profiles.md §4-5). Values
    /// below 1 / above the table size are clamped by `Profile::enabled`.
    fn kv_cache_profile_count(&self) -> usize {
        crate::domain::profile::DEFAULT_ENABLED_PROFILES
    }
}
