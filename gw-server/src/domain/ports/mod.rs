//! Ports: the interfaces between the application layer and the adapters.
//!
//! [`ModelsServiceInPort`] is where model life-cycle policy lives conceptually: routers ask
//! "make sure this is served" and never start a process themselves. That is what guarantees the
//! single-language-model invariant across the frozen API and the profile surface.
//!
//! [`ModelLoaderOutPort`] hides whether configurations come from disk, a database or a test
//! double.

use crate::application::model::StableDiffusionPromptDto;
use crate::domain::slot::Slot;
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
use staticmodelconfig::{LoadedProfile, ModelList};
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
        profile: Slot,
        default_model_alias: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError>;
    async fn ensure_requested_languagemodel_is_served(
        &self,
        profile: Slot,
        requested_model_variant: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError>;
    /// **CHAT ROUTE** (the bare host: `/chat/…`, `/api/v1/…`). Resolve the chat model — the
    /// `/model <alias>` prefix, else the tracked `chat_model_alias`, else `DEFAULT_LLM` — make
    /// it served on the default profile, **record** it, and return the alias actually served so the
    /// router can rewrite `payload["model"]` (D44). A failed activation records nothing.
    async fn ensure_chat_model_is_served(
        &self,
        command_alias: Option<String>,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<String, ActivationError>;

    /// **API ROUTE** (`/slot-n/api/v1/…`). Serve `alias` on `profile`. Never touches the tracked
    /// chat alias (D45) — an API request must not change what the chat converses with.
    async fn ensure_api_model_is_served(
        &self,
        profile: Slot,
        alias: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError>;

    /// The alias the chat route converses with: the tracked one, or `DEFAULT_LLM` when
    /// nothing has been tracked yet — and also when the tracked alias no longer resolves (agent
    /// file removed/renamed), which is dropped with a warning so it cannot pin every model-less
    /// chat request to `503`.
    async fn current_chat_model(&self) -> String;

    /// Is KV save/restore live in this process? `false` when the store directory is unusable or held
    /// by another instance (D30), or when persistence was turned off — the `/model` readout reports it
    /// (P5.4, D50), so the operator can tell a restart-forgot-my-context from a persistence problem.
    fn is_kv_persistence_enabled(&self) -> bool;

    /// **P6.1 / D51 — hand the whole pool to a render.** Takes the one activation lock (the returned
    /// [`PoolBorrow`] must be held until the render's response body ends), saves the running profile's
    /// KV, stops **both** backends and clears the KV claims. Nothing is restored here: the render returns
    /// while the job is still streaming (§29b), so the *next* chat request reloads and restores the blob
    /// through the §9 case table — the lazy half, and the only one that cannot race the pool.
    async fn borrow_pool_for_render(&self) -> Result<PoolBorrow, ActivationError>;

    async fn ensure_requested_embeddingmodel_is_served(
        &self,
        requested_model_variant: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError>;

    /// Saves the running slot's context before the backends are stopped (design §14, 3.5):
    /// the `/stop` short-circuit calls this *before* stopping both managers, so a manual
    /// stop does not silently drop the current context. Best-effort — a failed save logs
    /// and the stop proceeds.
    async fn save_current_before_stop(&self);

    /// returns the ModelList to return on the models-endpoint
    fn get_models(&self) -> Arc<ModelList>;

    /// returns a comma separated list of the aliases of the models available
    fn get_model_names(&self) -> String;

    fn get_default_languagemodel_alias(&self) -> String;

    fn get_default_embeddingmodel_alias(&self) -> String;

    async fn get_running_languagemodel_alias(&self) -> Option<String>;

    /// Defaults that belong to the requested agent and are applied to the request payload
    /// instead of restarting the process.
    async fn get_request_defaults(&self, requested_model: &str) -> Option<LlamaCppRequestDefaults>;
}

#[async_trait]
pub trait StableDiffusionServiceInPort: Send + Sync + 'static {
    /// Renders one prompt and streams the result. `borrow` is the pool claim from
    /// [`ModelsServiceInPort::borrow_pool_for_render`]: the render **owns** the LLM slot until its
    /// `sd-cli` child exits (B3/D78), so it is moved into a task that awaits the job's idle signal
    /// rather than into the response body — a client that drops its body must not free the pool while
    /// the renderer is still running (§35.1).
    async fn process_prompt(
        &self,
        sd_config: &str,
        prompt_dto: StableDiffusionPromptDto,
        borrow: PoolBorrow,
    ) -> Result<Response, StatusCode>;

    async fn list_apis(&self) -> Result<Value, StatusCode>;

    async fn abort_all(&self);
}

/// The HTTP layer's signal that a client's request was cancelled - the connection was
/// dropped or the request torn down. A long model-activation wait ends with it (D40).
/// Deliberately **not** a deadline: loading a 90 GB model takes as long as it takes (D20).
pub trait RequestCancel: Send + Sync + 'static {
    fn is_cancelled(&self) -> bool;
}

/// A [`RequestCancel`] that never fires - for callers that are not tied to an HTTP request
/// (the gateway's own startup sequence, D40).
#[derive(Debug, Clone, Copy, Default)]
pub struct NeverCancelled;

impl RequestCancel for NeverCancelled {
    fn is_cancelled(&self) -> bool {
        false
    }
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

/// Why an activation attempt failed.
///
/// A **refusal** is the important distinction (D68): the backend looked at the configuration and
/// declined to start it at all — the memory guard said no, the shape is the one that loses the
/// device, the declaration does not fit the weights, the port is taken. Nothing was spawned, so
/// retrying cannot help, and the reason is the answer the operator needs. Everything else is a
/// crash, a name that does not resolve, a re-target or a cancellation — the generic `503`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActivationError {
    /// The backend refused this configuration and said why (the text is meant for the client).
    Refused(String),
    /// Anything else — keep the generic answer.
    Failed,
}

/// The render's claim on the single LLM slot (**P6.1 / D51**).
///
/// Holding the D40 activation lock is not enough on its own: `process_prompt` returns while the job is
/// still streaming through the response body (§29b), so a guard taken in the handler would be released
/// before the render even starts. **Since B3/D78 the borrow is released when the `sd-cli` child exits**
/// — `DefaultStableDiffusionService` hands it to a task that awaits
/// [`StableDiffusionConfigRunnerOutPort::await_job_idle`], not to the response body: a body that a
/// client drops must not free the pool while the renderer still holds it.
pub struct PoolBorrow(#[allow(dead_code)] tokio::sync::OwnedMutexGuard<()>);

impl PoolBorrow {
    /// Build a claim from a taken activation-lock guard (the real service and the test mocks).
    pub fn new(guard: tokio::sync::OwnedMutexGuard<()>) -> Self {
        Self(guard)
    }
}

#[async_trait]
pub trait LlamaCppControllerOutPort: Send + Sync + 'static {
    async fn get_llamacpp_state(&self) -> LlamaCppProcessState;
    async fn start_llamacpp_process(
        &self,
        llamacpp_config: LlamaCppRunConfig,
    ) -> LlamaCppProcessState;
    async fn stop_llamacpp_process(&self);
    /// The last deliberate refusal `(config, reason, retryable)`, or `None` (D68). A refusal is not a
    /// crash: a structural one stops the waiter on the first attempt, a transient one (a memory
    /// shortfall right after a stop) is retried, and its reason is what the client gets if it persists.
    async fn read_refusal(&self) -> Option<(LlamaCppRunConfig, String, bool)>;
}

#[async_trait]
pub trait ModelLoaderOutPort: Send + Sync + 'static {
    fn get_loaded_profiles(&self) -> Vec<LoadedProfile>;
    async fn get_model_configuration(&self, alias: &str) -> Result<Arc<LlamaCppConfigArgs>, ()>;
}

/// What an engine can do about slot persistence (design note §5).
///
/// An engine that supports nothing is a first-class citizen: chat works, persistence is simply
/// absent. The gateway never guesses — it asks, and then either uses the cache or does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotCacheCapability {
    /// no persistence at all: nothing is saved, nothing is restored, no file is touched
    None,
    /// a blob can be written but never loaded back
    SaveOnly,
    /// both directions — llama.cpp today
    SaveRestore,
}

/// What the engine reports about the one llama.cpp slot, for the KV-loss diagnostic
/// (`KV-LOSS-FINDINGS` C1b): the prompt tokens the slot currently holds and whether it is busy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotObservation {
    pub n_prompt_tokens: u64,
    pub is_processing: bool,
}

/// The **slot-cache port** (design note §5, step B1).
///
/// The gateway says *"persist slot-n now"* and *"bring slot-n back"*, and the engine decides
/// everything else: which file, what it is called, whether the state on disk may be restored at
/// all, how much disk it may use. Nothing here names a file, an extension or a cache key — that is
/// the whole point of the port (before B1 the gateway owned `pN__<key>.slot` and the manifest).
///
/// `None` from `save`/`restore` means *nothing happened*: nothing worth saving, a header that
/// cannot be trusted, a failed write. The engine has already logged the reason, because the engine
/// owns the decision.
#[async_trait]
pub trait SlotCacheOutPort: Send + Sync + 'static {
    fn capability(&self) -> SlotCacheCapability;

    /// Persist `slot`'s context. `Some(n_tokens)` = the blob on disk now holds that many tokens
    /// (either it was just written, or it already did — "a clean slot is never written").
    async fn save(&self, slot: Slot) -> Option<u64>;

    /// Restore `slot`'s context. `Some(n_tokens)` = that many tokens were loaded back; `None` =
    /// nothing restored (no blob for this configuration, a header that does not match it, a failed
    /// load) and the slot is empty.
    async fn restore(&self, slot: Slot) -> Option<u64>;

    /// How much disk this engine's cache occupies, `None` when it has no store at all.
    fn usage(&self) -> Option<u64>;

    /// The engine's view of the one slot, for the divergence/busy warnings. `None` when the engine
    /// cannot be asked (no client, backend down) — the diagnostics then simply do not fire.
    async fn slot_state(&self, slot: Slot) -> Option<SlotObservation>;
}

#[async_trait]
pub trait StableDiffusionConfigRunnerOutPort: Send + Sync + 'static {
    async fn abort_all(&self);
    async fn run_job(
        &self,
        job: StableDiffusionJob,
    ) -> Result<Receiver<StableDiffusionEvent>, StatusCode>;

    /// **B3 (D78):** resolves when the `sd-cli` child of the current (or last) job is **gone** — not
    /// when its event channel closed. Returns immediately when no job is running.
    ///
    /// This is the signal B1 lacks: a client that drops its SSE body closes the event channel while
    /// `sd-cli` keeps rendering (measured 2026-11-18, `docs/unreviewed-areas.md` §35.1), so a borrow
    /// released on body-drop lets a chat request load a model next to a live renderer — which then
    /// dies. Holding the borrow until *this* resolves turns that into "the chat waits".
    async fn await_job_idle(&self);
}
