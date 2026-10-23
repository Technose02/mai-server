//! Ports: the interfaces between the application layer and the adapters.
//!
//! [`ModelsServiceInPort`] is where model life-cycle policy lives conceptually: routers ask
//! "make sure this is served" and never start a process themselves. That is what guarantees the
//! single-language-model invariant across the frozen API and the agent surface.
//!
//! [`ModelLoaderOutPort`] hides whether configurations come from disk, a database or a test
//! double.

use crate::application::model::StableDiffusionPromptDto;
use crate::domain::profile::Profile;
use async_trait::async_trait;
use axum::{
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use inference_backends::{
    LlamaCppConfigArgs, LlamaCppProcessState, LlamaCppRequestDefaults, LlamaCppRunConfig,
    stablediffusioncpp::{StableDiffusionEvent, StableDiffusionJob},
};
use serde_json::Value;
use staticmodelconfig::{LoadedAgent, ModelList};
use std::sync::Arc;
use tokio::sync::mpsc::Receiver;

/// IN-PORTS

#[async_trait]
pub trait OpenAiRequestForwardPServiceInPort: Send + Sync + 'static {
    /// forwards an already-normalized chat-completions payload (raw json) to the
    /// backend. The payload is passed through as-is so upstream-only fields
    /// (`samplers`, `dry_*`, `backend_sampling`, `custom`, ...) survive; the
    /// original request headers are carried over so features keyed on them
    /// (`X-Conversation-Id` resumable streams) keep working.
    async fn process_chat_completions_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode>;

    async fn process_embedding_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode>;

    async fn forward_api_request(&self, request: Request) -> Result<Response, StatusCode>;

    async fn forward_ui_request(&self, request: Request) -> Result<Response, StatusCode>;
}

#[async_trait]
pub trait ModelManagerServiceInPort: Send + Sync + 'static {
    async fn get_llamacpp_state(&self) -> LlamaCppProcessState;
    async fn stop_llamacpp_process(&self);
    async fn start_llamacpp_process(
        &self,
        llamacpp_run_config: LlamaCppRunConfig,
    ) -> LlamaCppProcessState;
}

#[async_trait]
pub trait ModelsServiceInPort: Send + Sync + 'static {
    async fn ensure_any_languagemodel_is_served(
        &self,
        profile: Profile,
        default_model_alias: &str,
    ) -> Result<(), ()>;
    async fn ensure_requested_languagemodel_is_served(
        &self,
        profile: Profile,
        requested_model_variant: &str,
    ) -> Result<(), ()>;
    async fn ensure_requested_embeddingmodel_is_served(&self, requested_model_variant: &str)
    -> Result<(), ()>;

    /// returns the ModelList to return on the models-endpoint
    fn get_models(&self) -> Arc<ModelList>;

    /// returns a comma separated list of the aliases of the models available
    fn get_model_names(&self) -> String;

    fn get_default_languagemodel_alias(&self) -> String;

    fn get_default_embeddingmodel_alias(&self) -> String;

    async fn get_running_languagemodel_alias(&self) -> Option<String>;

    /// Defaults that belong to the requested agent and are applied to the request payload
    /// instead of restarting the process.
    async fn get_request_defaults(&self, requested_model: &str)
    -> Option<LlamaCppRequestDefaults>;

    fn set_parallel_backend_requests(&self, parallel_backend_requests: u8);
}

#[async_trait]
pub trait StableDiffusionServiceInPort: Send + Sync + 'static {
    async fn process_prompt(
        &self,
        sd_config: &str,
        prompt_dto: StableDiffusionPromptDto,
    ) -> Result<Response, StatusCode>;

    async fn list_apis(&self) -> Result<Value, StatusCode>;

    async fn abort_all(&self);
}

/// OUT-PORTS

#[async_trait]
pub trait OpenAiClientOutPort: Send + Sync + 'static {
    async fn post_chat_completions_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode>;

    async fn post_embedding_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode>;

    async fn forward_api_request(&self, request: Request) -> Result<Response, StatusCode>;

    async fn forward_ui_request(&self, request: Request) -> Result<Response, StatusCode>;
}

#[async_trait]
pub trait LlamaCppControllerOutPort: Send + Sync + 'static {
    async fn get_llamacpp_state(&self) -> LlamaCppProcessState;
    async fn start_llamacpp_process(
        &self,
        llamacpp_config: LlamaCppRunConfig,
    ) -> LlamaCppProcessState;
    async fn stop_llamacpp_process(&self);
}

#[async_trait]
pub trait ModelLoaderOutPort: Send + Sync + 'static {
    fn get_loaded_agents(&self) -> Vec<LoadedAgent>;
    async fn get_model_configuration(&self, alias: &str) -> Result<Arc<LlamaCppConfigArgs>, ()>;
}

#[async_trait]
pub trait StableDiffusionConfigRunnerOutPort: Send + Sync + 'static {
    async fn abort_all(&self);
    async fn run_job(
        &self,
        job: StableDiffusionJob,
    ) -> Result<Receiver<StableDiffusionEvent>, StatusCode>;
}
