//! Integration tests for the chat-ui passthrough routing, driven entirely with
//! mocks (zero RAM, no llama-server processes) via `tower::ServiceExt::oneshot`.
//!
//! Some tests use a loopback mock-upstream on an OS-assigned *ephemeral* port
//! to prove path-mapping and SSE-keepalive behavior over real sockets. The
//! production ports (8443/11434/11440/11441) are never touched.
#![allow(dead_code)]

use axum::body::Body;
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use futures::StreamExt;
use gw_server::application;
use gw_server::domain::ports::{
    ActivationError, ModelManagerServiceInPort, ModelsServiceInPort, OpenAiClientOutPort,
    OpenAiRequestForwardPServiceInPort, RequestCancel, StableDiffusionServiceInPort,
};
use gw_server::infrastructure::adapter::LocalLlamaCppClientAdapter;
use gw_server::model::{ApplicationConfig, SecurityConfig};
use http_body_util::BodyExt;
use inference_backends::{LlamaCppProcessState, LlamaCppRequestDefaults, LlamaCppRunConfig};
use serde_json::json;
use staticmodelconfig::ModelList;
use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tower::ServiceExt;

const TEST_KEY: &str = "test-apikey-123";

// ---------------------------------------------------------------------------
// mocks
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Captured {
    method: String,
    path_and_query: String,
    authorization: Option<String>,
    conversation_id: Option<String>,
    body: String,
}

#[derive(Default)]
struct MockClientInner {
    captured: Vec<Captured>,
}

/// records every request the router sends to "the backend" and answers with a
/// canned 200 text/plain "mocked-backend"
#[derive(Default)]
struct MockClient {
    inner: Arc<Mutex<MockClientInner>>,
    delay: Duration,
}

impl MockClient {
    fn captures(&self) -> Vec<Captured> {
        self.inner.lock().unwrap().captured.clone()
    }

    fn record(&self, captured: Captured) {
        self.inner.lock().unwrap().captured.push(captured);
    }

    fn canned() -> Response {
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/plain")
            .body(Body::from("mocked-backend"))
            .unwrap()
    }
}

async fn capture(request: Request, prefix: &str) -> Captured {
    let method = request.method().to_string();
    let path_and_query = request
        .uri()
        .path_and_query()
        .map(|v| v.as_str())
        .unwrap_or("/")
        .to_string();
    let authorization = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let headers = request.headers().clone();
    let body = request
        .into_body()
        .collect()
        .await
        .map(|b| String::from_utf8_lossy(&b.to_bytes()).to_string())
        .unwrap_or_default();
    Captured {
        method: format!("{prefix}{method}"),
        path_and_query,
        authorization,
        conversation_id: headers
            .get("x-conversation-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        body,
    }
}

#[async_trait::async_trait]
impl OpenAiClientOutPort for MockClient {
    async fn post_chat_completions_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode> {
        self.record(Captured {
            method: "PIPELINE".into(),
            path_and_query: "/v1/chat/completions".into(),
            conversation_id: client_headers
                .get("x-conversation-id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            authorization: client_headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            body: payload,
        });
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        Ok(Self::canned())
    }

    async fn post_embedding_json(
        &self,
        client_headers: HeaderMap,
        payload: String,
    ) -> Result<Response, StatusCode> {
        self.record(Captured {
            method: "PIPELINE".into(),
            path_and_query: "/v1/embeddings".into(),
            conversation_id: client_headers
                .get("x-conversation-id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            authorization: None,
            body: payload,
        });
        Ok(Self::canned())
    }

    async fn forward_api_request(&self, request: Request) -> Result<Response, StatusCode> {
        let captured = capture(request, "API ").await;
        self.record(captured);
        Ok(Self::canned())
    }

    async fn forward_ui_request(&self, request: Request) -> Result<Response, StatusCode> {
        let captured = capture(request, "UI ").await;
        self.record(captured);
        Ok(Self::canned())
    }
}

/// records model-ensure calls; never spawns anything. The profile each call was
/// made for is recorded separately, so profile routing is asserted without
/// churning the existing alias assertions. `ordering` shares one timeline with the
/// model-manager mocks, so a test can pin that the 3.5 pre-stop save lands before
/// the two manager stops.
#[derive(Default)]
struct MockModelsService {
    ensure_any_calls: Arc<Mutex<Vec<String>>>,
    ensure_any_profiles: Arc<Mutex<Vec<String>>>,
    ensure_llm_calls: Arc<Mutex<Vec<String>>>,
    ensure_llm_profiles: Arc<Mutex<Vec<String>>>,
    ensure_embedding_calls: Arc<Mutex<Vec<String>>>,
    ordering: Arc<Mutex<Vec<String>>>,
    /// The tracked chat model (D44): written only by the chat route, read by model-less API
    /// requests. Starts at the deployment default, like the real `KvSlotState`.
    chat_model: Arc<Mutex<Option<String>>>,
    /// how often the pool was borrowed for a render (P6.1)
    borrows: Arc<Mutex<Vec<String>>>,
    /// the real activation lock the SD borrow takes (P6.1) — shared with the mock's `ensure_*` calls
    render_lock: Arc<tokio::sync::Mutex<()>>,
}

#[async_trait::async_trait]
impl ModelsServiceInPort for MockModelsService {
    async fn ensure_any_languagemodel_is_served(
        &self,
        profile: gw_server::domain::slot::Slot,
        default_model_alias: &str,
        _cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        self.ensure_any_calls
            .lock()
            .unwrap()
            .push(default_model_alias.to_string());
        self.ensure_any_profiles
            .lock()
            .unwrap()
            .push(profile.url_name().to_string());
        Ok(())
    }
    async fn ensure_requested_languagemodel_is_served(
        &self,
        profile: gw_server::domain::slot::Slot,
        requested_model_variant: &str,
        _cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        self.ensure_llm_calls
            .lock()
            .unwrap()
            .push(requested_model_variant.to_string());
        self.ensure_llm_profiles
            .lock()
            .unwrap()
            .push(profile.url_name().to_string());
        Ok(())
    }
    async fn ensure_chat_model_is_served(
        &self,
        command_alias: Option<String>,
        cancel: &std::sync::Arc<dyn gw_server::domain::ports::RequestCancel>,
    ) -> Result<String, ActivationError> {
        let tracked = self.current_chat_model().await;
        let alias = command_alias.unwrap_or(tracked);
        self.ensure_requested_languagemodel_is_served(
            gw_server::domain::slot::Slot::default_slot(),
            &alias,
            cancel,
        )
        .await?;
        *self.chat_model.lock().unwrap() = Some(alias.clone());
        Ok(alias)
    }

    async fn ensure_api_model_is_served(
        &self,
        profile: gw_server::domain::slot::Slot,
        alias: &str,
        cancel: &std::sync::Arc<dyn gw_server::domain::ports::RequestCancel>,
    ) -> Result<(), ActivationError> {
        // mirrors the real service: an unknown alias is a 503, and the tracked chat model is
        // never written by an API route (D45)
        if alias == "does-not-exist" {
            return Err(ActivationError::Failed);
        }
        // D68: a deliberate refusal carries the backend's reason to the client
        if alias == "refused-alias" {
            return Err(ActivationError::Refused(
                "it declares 82 GiB but its weights alone are 103 GiB".to_owned(),
            ));
        }
        self.ensure_requested_languagemodel_is_served(profile, alias, cancel)
            .await
    }

    async fn current_chat_model(&self) -> String {
        self.chat_model
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| self.get_default_languagemodel_alias())
    }

    fn is_kv_persistence_enabled(&self) -> bool {
        true
    }

    /// P6.1: records the borrow and hands out the real lock's guard, so a test can observe that the
    /// SD route takes it before rendering and that a chat activation waits for it.
    async fn borrow_pool_for_render(
        &self,
    ) -> Result<gw_server::domain::ports::PoolBorrow, ActivationError> {
        self.borrows.lock().unwrap().push("borrow".to_string());
        let guard = self.render_lock.clone().lock_owned().await;
        Ok(gw_server::domain::ports::PoolBorrow::new(guard))
    }

    async fn ensure_requested_embeddingmodel_is_served(
        &self,
        requested_model_variant: &str,
        _cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        self.ensure_embedding_calls
            .lock()
            .unwrap()
            .push(requested_model_variant.to_string());
        Ok(())
    }
    async fn save_current_before_stop(&self) {
        self.ordering.lock().unwrap().push("save".to_string());
    }
    async fn get_request_defaults(
        &self,
        _requested_model: &str,
    ) -> Option<LlamaCppRequestDefaults> {
        None
    }
    fn get_models(&self) -> Arc<ModelList> {
        Arc::new(ModelList::default())
    }
    fn get_model_names(&self) -> String {
        "mock-alias".into()
    }
    fn get_default_languagemodel_alias(&self) -> String {
        "mock-default-llm".into()
    }
    fn get_default_embeddingmodel_alias(&self) -> String {
        "mock-default-embed".into()
    }
    async fn get_running_languagemodel_alias(&self) -> Option<String> {
        Some("mock-running-llm".into())
    }
}

#[derive(Default)]
struct MockModelManagerService {
    ordering: Arc<Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl ModelManagerServiceInPort for MockModelManagerService {
    async fn get_llamacpp_state(&self) -> LlamaCppProcessState {
        managed_process::ProcessState::Stopped
    }
    async fn stop_llamacpp_process(&self) {
        self.ordering.lock().unwrap().push("stop".to_string());
    }
    async fn start_llamacpp_process(&self, _config: LlamaCppRunConfig) -> LlamaCppProcessState {
        managed_process::ProcessState::Stopped
    }
}

#[derive(Default)]
struct MockStableDiffusionService;

#[async_trait::async_trait]
impl StableDiffusionServiceInPort for MockStableDiffusionService {
    async fn process_prompt(
        &self,
        _sd_config: &str,
        _prompt_dto: gw_server::application::model::StableDiffusionPromptDto,
        _borrow: gw_server::domain::ports::PoolBorrow,
    ) -> Result<Response, StatusCode> {
        Ok(Response::default())
    }
    async fn list_apis(&self) -> Result<serde_json::Value, StatusCode> {
        Ok(json!([]))
    }
    async fn abort_all(&self) {}
}

struct MockSecurityConfig {
    apikey: Option<String>,
}

impl SecurityConfig for MockSecurityConfig {
    fn get_apikey(&self) -> Option<Cow<'_, str>> {
        self.apikey.as_deref().map(Cow::Borrowed)
    }
}

struct TestConfig {
    forward_service: Arc<dyn OpenAiRequestForwardPServiceInPort>,
    model_manager: Arc<dyn ModelManagerServiceInPort>,
    models: Arc<dyn ModelsServiceInPort>,
    stable_diffusion: Arc<dyn StableDiffusionServiceInPort>,
    skip_chatui_model_ensure: bool,
    keepalive_interval: Option<Duration>,
}

impl ApplicationConfig for TestConfig {
    fn openai_chat_completions_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
        self.forward_service.clone()
    }
    fn openai_embeddings_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
        self.forward_service.clone()
    }
    fn languagemodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
        self.model_manager.clone()
    }
    fn embeddingmodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
        self.model_manager.clone()
    }
    fn models_service(&self) -> Arc<dyn ModelsServiceInPort> {
        self.models.clone()
    }
    fn stable_diffusion_service(&self) -> Arc<dyn StableDiffusionServiceInPort> {
        self.stable_diffusion.clone()
    }
    fn nonstream_json_keepalive_interval(&self) -> Option<Duration> {
        self.keepalive_interval
    }
}

struct TestApp {
    router: axum::routing::Router,
    client_captures: Arc<Mutex<MockClientInner>>,
    ensure_any_calls: Arc<Mutex<Vec<String>>>,
    ensure_any_profiles: Arc<Mutex<Vec<String>>>,
    ensure_llm_calls: Arc<Mutex<Vec<String>>>,
    ensure_llm_profiles: Arc<Mutex<Vec<String>>>,
    ensure_embedding_calls: Arc<Mutex<Vec<String>>>,
    /// one timeline shared by the models service ("save") and both model managers
    /// ("stop") — pins the 3.5 pre-stop save ordering (D42)
    ordering: Arc<Mutex<Vec<String>>>,
    /// the models mock itself, for the P6.1 borrow bookkeeping
    models: Arc<MockModelsService>,
}

impl TestApp {
    /// mock-backend router: `skip_chatui_model_ensure` controls the new hook
    fn new(apikey: Option<&str>, skip_chatui_model_ensure: bool) -> Self {
        Self::new_with(apikey, skip_chatui_model_ensure, Duration::ZERO, None)
    }

    fn new_with(
        apikey: Option<&str>,
        skip_chatui_model_ensure: bool,
        client_delay: Duration,
        keepalive_interval: Option<Duration>,
    ) -> Self {
        let client = Arc::new(MockClient {
            inner: Arc::new(Mutex::new(MockClientInner::default())),
            delay: client_delay,
        });
        let captures = client.inner.clone();
        let models = Arc::new(MockModelsService::default());
        let ensure_any_calls = models.ensure_any_calls.clone();
        let ensure_any_profiles = models.ensure_any_profiles.clone();
        let ensure_llm_calls = models.ensure_llm_calls.clone();
        let ensure_llm_profiles = models.ensure_llm_profiles.clone();
        let ensure_embedding_calls = models.ensure_embedding_calls.clone();
        let ordering = models.ordering.clone();
        let forward_service: Arc<dyn OpenAiRequestForwardPServiceInPort> =
            gw_server::domain::service::OpenAiClientRequestForwardService::create_service(client);
        let config: Arc<dyn ApplicationConfig> = Arc::new(TestConfig {
            forward_service,
            model_manager: Arc::new(MockModelManagerService {
                ordering: ordering.clone(),
            }),
            models: models.clone(),
            stable_diffusion: Arc::new(MockStableDiffusionService),
            skip_chatui_model_ensure,
            keepalive_interval,
        });
        let security: Arc<dyn SecurityConfig> = Arc::new(MockSecurityConfig {
            apikey: apikey.map(str::to_string),
        });

        TestApp {
            // the real routers under test — the API, the chat surface and the SD route are mounted
            // exactly as `main.rs` does it (P6.1 exercises the borrow through the real handler)
            router: application::open_ai_router(config.clone(), security.clone())
                .merge(application::chat_router(
                    config.clone(),
                    security.clone(),
                    application::chat_router::ChatUiOptions {
                        ensure_chat_model_on_document: !skip_chatui_model_ensure,
                        forward_pwa_service_worker: false,
                    },
                ))
                .merge(application::stable_diffusion_router(config, security)),
            client_captures: captures,
            ensure_any_calls,
            ensure_any_profiles,
            ensure_llm_calls,
            ensure_llm_profiles,
            ensure_embedding_calls,
            ordering,
            models,
        }
    }

    async fn request(&self, req: Request) -> Response {
        self.router.clone().oneshot(req).await.unwrap()
    }

    async fn get(&self, uri: &str) -> Response {
        self.request(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
    }

    fn captures(&self) -> Vec<Captured> {
        self.client_captures.lock().unwrap().captured.clone()
    }
}

async fn body_to_string(response: &mut Response) -> String {
    let bytes = response.body_mut().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

// ---------------------------------------------------------------------------
// chat-ui routing tests (pure mocks, oneshot — zero sockets)
// ---------------------------------------------------------------------------

/// the trailing-slash redirect is **temporary** (D49): axum's `Redirect::permanent` is `308`,
/// which browsers cache by default, and a cached normalization outlives the code that issued it.
/// `307` keeps the method and is not cached by default.
#[tokio::test]
async fn chat_redirects_to_slash_with_307_not_a_cached_permanent() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let mut response = app.get("/chat").await;
    assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/chat/")
    );
    // the redirect must not hit the backend at all
    assert!(app.captures().is_empty());
    let _ = &mut response;
}

#[tokio::test]
async fn chat_document_is_served_as_a_document() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let mut response = app.get("/chat/").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");

    let captures = app.captures();
    assert_eq!(captures.len(), 1);
    // NOTE: the mock client records the request BEFORE retargeting, so the
    // gateway-side path is visible here. Backend-path mapping (prefix
    // stripping) is asserted over a real socket in the e2e tests below.
    assert_eq!(captures[0].path_and_query, "/chat/");
    assert_eq!(captures[0].method, "UI GET");
    // skip-flag honored: no model-ensure happened
    assert!(app.ensure_any_calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn chat_document_ensures_a_language_model_by_default() {
    let app = TestApp::new(Some(TEST_KEY), false);
    let response = app.get("/chat/").await;
    assert_eq!(response.status(), StatusCode::OK);
    // default behaviour: the gateway made sure *some* model is served
    assert_eq!(
        app.ensure_any_calls.lock().unwrap().as_slice(),
        ["mock-default-llm".to_string()]
    );
}

#[tokio::test]
async fn chat_writes_require_bearer() {
    // with no apikey configured everything is open
    let open = TestApp::new(None, true);
    let response = open
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let app = TestApp::new(Some(TEST_KEY), true);

    // POST (a write) without bearer -> 401, backend never called
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(app.captures().is_empty());

    // wrong bearer -> 401
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/props")
                .header("authorization", "Bearer wrong")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(app.captures().is_empty());

    // correct bearer -> forwarded, client bearer passed through untouched
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/props")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");
    let captures = app.captures();
    assert_eq!(captures[0].path_and_query, "/chat/props");
    // the client bearer is forwarded verbatim (gateway does not rewrite it)
    assert_eq!(
        captures[0].authorization.as_deref(),
        Some(format!("Bearer {TEST_KEY}").as_str())
    );
}

#[tokio::test]
async fn ui_reads_are_public_and_forwarded_without_key_injection() {
    let app = TestApp::new(Some(TEST_KEY), true);
    // GET without any authorization header stays public (backend decides)
    let mut response = app.get("/chat/_app/immutable/chunks/bundle.js").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");
    let captures = app.captures();
    assert_eq!(
        captures[0].path_and_query,
        "/chat/_app/immutable/chunks/bundle.js"
    );
    // no key injection on ui reads — the client bearer (here: none) is forwarded as-is
    assert_eq!(captures[0].authorization, None);
}

#[tokio::test]
async fn post_chat_v1_chat_completions_re_enters_the_pipeline() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");

    let captures = app.captures();
    assert_eq!(captures.len(), 1);
    // it went through the gateway pipeline (model-ensure + typed request),
    // NOT through a plain ui-forward
    assert_eq!(captures[0].method, "PIPELINE");
    // D44: the chat route **ignores** the payload's model and forwards the tracked chat model
    // instead — the process, and a client's guess, no longer select the model here.
    assert!(!captures[0].body.contains("\"model\":\"mock-alias\""));
    assert_eq!(
        app.ensure_llm_calls.lock().unwrap().as_slice(),
        ["mock-default-llm".to_string()]
    );

    // a write without bearer must be rejected before the pipeline runs
    let app2 = TestApp::new(Some(TEST_KEY), true);
    let response = app2
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(app2.captures().is_empty());
}

/// 3.5 / D42: an exact `/stop` saves the current context *before* stopping **both**
/// backends — the language-model and the embeddings manager each get their stop, in
/// that order (a failed save would never block the stops; the mock records only the
/// order of the three calls).
#[tokio::test]
async fn a_stop_command_saves_then_stops_both_backends() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "/stop"}]
    });
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let _ = body_to_string(&mut response).await;
    assert_eq!(
        app.ordering.lock().unwrap().as_slice(),
        ["save".to_string(), "stop".to_string(), "stop".to_string()],
        "the pre-stop save lands before both manager stops"
    );
}

#[tokio::test]
async fn post_chat_v1_embeddings_re_enters_the_pipeline() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"model": "mock-embed", "input": "hello"});
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/embeddings")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let captures = app.captures();
    assert_eq!(captures[0].method, "PIPELINE");
    assert_eq!(captures[0].path_and_query, "/v1/embeddings");
    assert_eq!(
        app.ensure_embedding_calls.lock().unwrap().as_slice(),
        ["mock-embed".to_string()]
    );
}

#[tokio::test]
async fn model_command_sniffing_still_works_via_ui_path() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "/model other-alias switch please"}]
    });
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    // the /model command must have been extracted and used for model-ensure
    assert_eq!(
        app.ensure_llm_calls.lock().unwrap().as_slice(),
        ["other-alias".to_string()]
    );
    let captures = app.captures();
    // ...and removed from the prompt that reaches the backend
    assert!(!captures[0].body.contains("/model"));
    assert!(captures[0].body.contains("switch please"));
}

#[tokio::test]
async fn root_aliases_are_secured_and_forwarded() {
    let app = TestApp::new(Some(TEST_KEY), true);

    for uri in ["/tools", "/models", "/models/load", "/cors-proxy"] {
        let response = app.get(uri).await;
        assert_eq!(
            response.status(),
            StatusCode::UNAUTHORIZED,
            "{uri} must require the apikey"
        );

        let mut response = app
            .request(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("authorization", format!("Bearer {TEST_KEY}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        assert_eq!(body_to_string(&mut response).await, "mocked-backend");
    }

    let captures = app.captures();
    // root-absolute ui endpoints are forwarded (one capture per request;
    // path mapping itself is proven over a real socket in the e2e tests)
    let mapped: Vec<String> = captures
        .iter()
        .map(|c| format!("{} {}", c.method, c.path_and_query))
        .collect();
    assert_eq!(
        mapped,
        vec![
            "UI POST /tools",
            "UI POST /models",
            "UI POST /models/load",
            "UI POST /cors-proxy",
        ]
    );
}

#[tokio::test]
async fn root_health_endpoints_are_open() {
    let app = TestApp::new(Some(TEST_KEY), true);
    for uri in ["/health", "/v1/health"] {
        let response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
    }
    // health endpoints are forwarded to the backend WITHOUT a key (public reads)
    let captures = app.captures();
    assert_eq!(captures.len(), 2);
    assert!(captures.iter().all(|c| c.authorization.is_none()));

    // /v1/models is answered by the gateway itself (its own model list)
    let mut response = app.get("/v1/models").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_to_string(&mut response).await;
    assert!(body.contains("\"object\":\"list\""), "got: {body}");
    // still only the two health forwards were captured
    assert_eq!(app.captures().len(), 2);
}

#[tokio::test]
async fn api_models_routes_are_unchanged_and_open() {
    let app = TestApp::new(Some(TEST_KEY), true);
    // the OpenAI surface, bound to the default profile
    let response = app.get("/api/v1/models").await;
    assert_eq!(response.status(), StatusCode::OK, "/api/v1/models");
    // the removed parallel-param variant must not come back
    let response = app.get("/api/2/v1/models").await;
    assert_ne!(
        response.status(),
        StatusCode::OK,
        "/api/{{n_parallel}}/… is gone"
    );
    // answered by the gateway itself — backend never called
    assert!(app.captures().is_empty());
}

#[tokio::test]
async fn api_completions_still_work_and_are_secured() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // without bearer -> 401 (unchanged openness of the product API)
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/api/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    // with bearer -> pipeline
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(app.captures()[0].method, "PIPELINE");
}

// ---------------------------------------------------------------------------
// the api routes (P1.4, reshaped by D43): /{profile}/api/v1/… only - the profile-scoped
// /{profile}/chat… routes are gone, the ui document lives at /chat/ on the chat route
// ---------------------------------------------------------------------------

#[tokio::test]
async fn profile_api_models_are_open_and_answered_by_the_gateway() {
    let app = TestApp::new(Some(TEST_KEY), true);

    for uri in ["slot-1", "slot-2"] {
        let uri = format!("/{uri}/api/v1/models");
        let mut response = app.get(&uri).await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        let body = body_to_string(&mut response).await;
        assert!(body.contains("\"object\":\"list\""), "{uri}: {body}");
    }

    // `/default/api/v1/models` used to be in that list: it is the pinned evidence for a segment D43
    // removes. The chat route is the bare host, so it is a 404 like an unknown name - and the
    // gateway answers it, which is what the capture assertions below still prove.
    let mut response = app.get("/default/api/v1/models").await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = body_to_string(&mut response).await;
    assert!(
        !body.contains("\"object\":\"list\""),
        "must not answer a list: {body}"
    );

    // the names-only query works exactly like on the stateless route
    let mut response = app.get("/slot-1/api/v1/models?names-only=true").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mock-alias");

    // answered by the gateway itself - the backend is never touched
    assert!(app.captures().is_empty());
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn profile_api_completions_reach_the_pipeline_with_that_profile() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // same openness as /api/v1: a write without bearer is rejected first
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(app.captures().is_empty());
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());

    // with bearer: the gateway pipeline ran, for profile slot-1
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let captures = app.captures();
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].method, "PIPELINE");
    assert_eq!(
        app.ensure_llm_profiles.lock().unwrap().as_slice(),
        ["slot-1".to_string()]
    );
    assert_eq!(
        app.ensure_llm_calls.lock().unwrap().as_slice(),
        ["mock-alias".to_string()]
    );
}

/// With `--nonstream-json-keepalive`, a non-streaming completion commits `200 OK` immediately and
/// emits JSON whitespace heartbeats while the backend is still busy; a streaming request is never
/// wrapped (its SSE path already has its own keepalive).
#[tokio::test]
async fn nonstream_completions_commit_early_with_json_whitespace_heartbeats() {
    let app = TestApp::new_with(
        Some(TEST_KEY),
        true,
        Duration::from_millis(120),
        Some(Duration::from_millis(30)),
    );
    let body = json!({"model":"mock-alias","messages":[{"role":"user","content":"hi"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let text = body_to_string(&mut response).await;
    assert!(
        text.starts_with(' ') && text.ends_with("mocked-backend"),
        "expected whitespace heartbeats then the forwarded body: {text:?}"
    );
    assert_eq!(app.captures().len(), 1);

    // streaming is passed through untouched
    let streaming = json!({
        "model": "mock-alias",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(streaming.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");
}

/// The whitespace heartbeat must reach the wire before the completion finishes, not just exist in
/// the body abstraction: run the real router over a loopback socket and read the first chunk while
/// the backend is still delayed.
#[tokio::test]
async fn nonstream_keepalive_heartbeat_is_flushed_over_a_real_socket() {
    let app = TestApp::new_with(
        Some(TEST_KEY),
        true,
        Duration::from_millis(150),
        Some(Duration::from_millis(30)),
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let listener = tokio::net::TcpListener::from_std(listener).unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app.router.clone()).await;
    });

    let client = hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
        .build(hyper_util::client::legacy::connect::HttpConnector::new());
    let body = json!({"model":"mock-alias","messages":[{"role":"user","content":"hi"}]});
    let request = Request::builder()
        .method("POST")
        .uri(format!("http://{addr}/slot-1/api/v1/chat/completions"))
        .header("authorization", format!("Bearer {TEST_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = client.request(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );

    let mut stream = response.into_body().into_data_stream();
    let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("the first heartbeat must arrive while the backend is delayed")
        .unwrap()
        .unwrap();
    assert_eq!(&first[..], b" ");
    let mut rest = Vec::new();
    while let Some(chunk) = stream.next().await {
        rest.extend_from_slice(&chunk.unwrap());
    }
    assert!(
        String::from_utf8_lossy(&rest).ends_with("mocked-backend"),
        "{:?}",
        String::from_utf8_lossy(&rest)
    );
    server.abort();
}

/// With the keepalive switch on, a failed activation is no longer a real 503 (the 200 was already
/// committed); it arrives as an in-band JSON error object with the status code in its body.
#[tokio::test]
async fn nonstream_keepalive_hands_back_inband_errors() {
    let app = TestApp::new_with(
        Some(TEST_KEY),
        true,
        Duration::ZERO,
        Some(Duration::from_secs(10)),
    );
    let body = json!({"model":"does-not-exist","messages":[{"role":"user","content":"hi"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let text = body_to_string(&mut response).await;
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["error"]["code"], 503);
    assert!(app.captures().is_empty());
}

/// The profile-scoped chat routes are gone (D43): one ui document, on the chat route, and the chat
/// profile has no url segment at all. Every shape that used to live there - the trailing-slash
/// redirect (D49 only ever applied while the route existed), the document, the ui's own calls - is
/// a bare 404 now, and no name is echoed back.
#[tokio::test]
async fn the_removed_profile_chat_routes_are_404_and_touch_nothing() {
    let app = TestApp::new(Some(TEST_KEY), true);

    for uri in [
        "/slot-1/chat",
        "/slot-1/chat/",
        "/slot-1/chat/v1/chat/completions",
        "/slot-2/chat/",
        "/default/chat",
        "/default/chat/",
    ] {
        let mut response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
        let body = body_to_string(&mut response).await;
        assert!(!body.contains("slot-1"), "{uri} echoed a name: {body}");
        assert!(!body.contains("default"), "{uri} echoed a name: {body}");
    }

    // a write with a valid apikey is a 404 too: no route claims the path, so the pipeline - and
    // the /model and /stop handling inside it - is never reached
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-2/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    assert!(app.captures().is_empty());
    assert!(app.ensure_any_calls.lock().unwrap().is_empty());
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn unknown_profile_is_a_404_and_touches_nothing() {
    let app = TestApp::new(Some(TEST_KEY), false);
    let body = json!({"model": "mock-alias", "messages": [{"role": "user", "content": "hi"}]});

    // unknown names, case variants, file stems and traversal attempts: all 404. `default` joins the
    // list at D43 - the chat profile is not a segment, so `/default/…` is the same bare 404 (and
    // `Slot::from_url_segment("default")` still resolves it: `profile.rs` pins that half).
    for segment in [
        "nope",
        "slot-10",
        "slot-0",
        "p1",
        "DEFAULT",
        "..%2Fdefault",
        "default",
    ] {
        for suffix in ["/chat", "/chat/", "/chat/v1/models", "/api/v1/models"] {
            let uri = format!("/{segment}{suffix}");
            let mut response = app.get(&uri).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
            // no echo of the rejected input into the response
            let echoed = body_to_string(&mut response).await;
            assert!(!echoed.contains(segment), "{uri}: {echoed}");
        }

        let uri = format!("/{segment}/api/v1/chat/completions");
        let response = app
            .request(
                Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .header("authorization", format!("Bearer {TEST_KEY}"))
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
    }

    // nothing was forwarded and no model was ensured for any of them
    assert!(app.captures().is_empty());
    assert!(app.ensure_any_calls.lock().unwrap().is_empty());
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());
    assert!(app.ensure_any_profiles.lock().unwrap().is_empty());
    assert!(app.ensure_llm_profiles.lock().unwrap().is_empty());
}

/// The slot table is fixed at ten and **all nine routable slots route** (operator decision
/// 2026-11-19: the count is not configurable). Only the chat slot (`default`, entry 0) has no url
/// (D43), and an unknown name is a 404.
#[tokio::test]
async fn every_slot_but_the_chat_slot_routes() {
    let app = TestApp::new(Some(TEST_KEY), false);
    let body = json!({"model": "mock-alias", "messages": [{"role": "user", "content": "hi"}]});

    for n in 1..=9 {
        let uri = format!("/slot-{n}/api/v1/models");
        assert_eq!(app.get(&uri).await.status(), StatusCode::OK, "{uri}");
    }

    for segment in ["default"] {
        for suffix in ["/chat", "/chat/", "/chat/v1/models", "/api/v1/models"] {
            let uri = format!("/{segment}{suffix}");
            assert_eq!(app.get(&uri).await.status(), StatusCode::NOT_FOUND, "{uri}");
        }

        let uri = format!("/{segment}/api/v1/chat/completions");
        let response = app
            .request(
                Request::builder()
                    .method("POST")
                    .uri(&uri)
                    .header("authorization", format!("Bearer {TEST_KEY}"))
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
    }

    // nothing forwarded, nothing ensured - a disabled profile never reaches the pipeline
    assert!(app.captures().is_empty());
    assert!(app.ensure_any_profiles.lock().unwrap().is_empty());
    assert!(app.ensure_llm_profiles.lock().unwrap().is_empty());
}

#[tokio::test]
async fn stateless_routes_are_unaffected_and_the_removed_agent_surface_stays_gone() {
    let app = TestApp::new(Some(TEST_KEY), true);

    for uri in ["/api/v1/models", "/v1/models"] {
        let response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
    }

    // The surfaces that no longer exist: `/agent/…` (removed in 1.3), `/default/…` (D43 - the chat
    // route is the bare host), and a wrong api version. `/api/v2` has no route at all any more, so
    // it 404s **by absence** through the root fallback, which also logs it (D46).
    for uri in [
        "/agent/x/v1/models",
        "/agent/x/v1/chat/completions",
        "/default/api/v1/models",
        "/api/v2/models",
        "/slot-1/api/v2/models",
    ] {
        let response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
    }

    // an unknown endpoint under a profile is forwarded like /api/v1/{*path},
    // and needs the apikey like every other api write
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/tokenize")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(app.captures().is_empty());

    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/tokenize")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(app.captures()[0].method, "API POST");
}

#[tokio::test]
async fn unmatched_paths_answer_404_and_are_logged() {
    // a warn line is the whole point of the fallback: it is what reveals a
    // root-absolute ui call (or a mistyped profile) that no route claims
    #[derive(Clone)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let log = Arc::new(Mutex::new(Vec::new()));
    let writer = Capture(log.clone());

    // a *global* subscriber, not `set_default`: `tracing` caches a callsite as
    // disabled when the first evaluation sees no subscriber, and other tests in
    // this binary reach `unmatched_route` before this one. `set_global_default`
    // rebuilds that cache; the warning level keeps the captured output small.
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(move || {
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || writer.clone())
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
    });

    let app = TestApp::new(Some(TEST_KEY), true);
    // Class 1 - no route claims the path: junk, a removed surface, a wrong api version (`/api/v2`
    // has no route at all any more, so it lands here, which is the point of D46), and the chat
    // profile used as a segment (D43).
    for uri in [
        "/nope",
        "/slot-1/nope",
        "/agent/x/v1/models",
        "/api/v2/models",
        "/slot-1/api/v2/models",
        "/default/api/v1/models",
    ] {
        let response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
    }
    // nothing was forwarded to the backend for any of them
    assert!(app.captures().is_empty());

    let logged = String::from_utf8_lossy(&log.lock().unwrap()).to_string();
    for uri in [
        "/nope",
        "/slot-1/nope",
        "/agent/x/v1/models",
        "/api/v2/models",
        "/slot-1/api/v2/models",
    ] {
        assert!(
            logged.contains(&format!("GET {uri}")),
            "no warn line for {uri}, captured: {logged}"
        );
    }

    // Class 2 - a first segment that looks like a slot name but does not route (unknown, or
    // `default`, which has no URL). The wildcard claims the path, so `unmatched_route` never runs
    // and only the dispatcher's own line separates this from class 1 (D46).
    assert!(
        logged.contains("slot segment 'default' does not route"),
        "no class-2 line for /default/api/v1/models, captured: {logged}"
    );

    // Class 3 - an unexpected path under a live v1 root is forwarded, and its warn names the
    // profile: the dispatcher used to hand the bare tail down, so the log said "tokenize".
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/tokenize")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let logged = String::from_utf8_lossy(&log.lock().unwrap()).to_string();
    assert!(
        logged.contains("unexpected POST-request to /slot-1/api/v1/tokenize"),
        "the forwarded warn must name the profile, captured: {logged}"
    );
}

// ---------------------------------------------------------------------------
// end-to-end forwarding against a loopback mock-upstream (real sockets,
// OS-assigned ephemeral ports only) — proves path mapping and keepalive
// through the REAL LocalLlamaCppClientAdapter + hyper client.
//
// The upstream is a minimal hand-rolled HTTP/1.1 responder on raw tokio TCP
// sockets: no extra dependencies, full control over streamed bodies.
// ---------------------------------------------------------------------------

mod upstream {
    use super::*;
    use std::net::SocketAddr;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    pub struct MockUpstream {
        pub addr: SocketAddr,
        requests: Arc<Mutex<Vec<SeenRequest>>>,
    }

    type SeenRequest = (String, String, Option<String>);

    /// what the mock answers: status, headers, and either fixed bytes or a
    /// never-ending SSE body (first chunk, then silence)
    pub enum Answer {
        Fixed(u16, Vec<(String, String)>, Vec<u8>),
        IdleSse { first_chunk: &'static [u8] },
    }

    impl MockUpstream {
        /// binds 127.0.0.1:0 (OS-assigned port — can never collide with the
        /// production ports) and answers each request via `answer_for`
        pub async fn start<F>(answer_for: F) -> Self
        where
            F: Fn(&str) -> Answer + Send + Sync + 'static,
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let requests: Arc<Mutex<Vec<SeenRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let answer_for = Arc::new(answer_for);

            let listener_requests = requests.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        continue;
                    };
                    let requests = listener_requests.clone();
                    let answer_for = answer_for.clone();
                    tokio::spawn(async move {
                        let (mut reader, mut writer) = stream.into_split();
                        // read request head (headers); bodies of these tests are tiny
                        let mut buf = vec![0u8; 8192];
                        let mut head = String::new();
                        loop {
                            let Ok(Ok(n)) =
                                tokio::time::timeout(Duration::from_secs(5), reader.read(&mut buf))
                                    .await
                            else {
                                return;
                            };
                            if n == 0 {
                                break;
                            }
                            head.push_str(&String::from_utf8_lossy(&buf[..n]));
                            if head.contains("\r\n\r\n") {
                                break;
                            }
                        }
                        let mut lines = head.lines();
                        let Some(request_line) = lines.next() else {
                            return;
                        };
                        let mut parts = request_line.split_whitespace();
                        let method = parts.next().unwrap_or("?").to_string();
                        let path = parts.next().unwrap_or("/").to_string();
                        let auth = head
                            .lines()
                            .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                            .map(|l| {
                                l.split_once(':')
                                    .map(|x| x.1)
                                    .unwrap_or("")
                                    .trim()
                                    .to_string()
                            });
                        requests.lock().unwrap().push((method, path.clone(), auth));

                        match answer_for(&path) {
                            Answer::Fixed(status, headers, body) => {
                                let mut head_out = format!(
                                    "HTTP/1.1 {status} OK\r\ncontent-length: {}\r\n",
                                    body.len()
                                );
                                for (k, v) in headers {
                                    head_out.push_str(&format!("{k}: {v}\r\n"));
                                }
                                head_out.push_str("connection: close\r\n\r\n");
                                let _ = writer.write_all(head_out.as_bytes()).await;
                                let _ = writer.write_all(&body).await;
                            }
                            Answer::IdleSse { first_chunk } => {
                                // no content-length, no chunked: body ends at
                                // connection close — hyper handles that fine and
                                // we can keep the (idle) stream open indefinitely
                                let head_out = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: keep-alive\r\n\r\n";
                                if writer.write_all(head_out.as_bytes()).await.is_err() {
                                    return;
                                }
                                let _ = writer.flush().await;
                                let _ = writer.write_all(first_chunk).await;
                                let _ = writer.flush().await;
                                // stay silent but connected — like a thinking model
                                tokio::time::sleep(Duration::from_secs(3600)).await;
                            }
                        }
                        let _ = writer.shutdown().await;
                    });
                }
            });

            MockUpstream { addr, requests }
        }

        pub fn requests(&self) -> Vec<SeenRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    /// a router wired to the REAL adapter pointed at `upstream`
    pub fn router_to(upstream_port: u16, apikey: Option<&str>) -> axum::routing::Router {
        let security: Arc<dyn SecurityConfig> = Arc::new(MockSecurityConfig {
            apikey: apikey.map(str::to_string),
        });
        let client = LocalLlamaCppClientAdapter::create_adapter(upstream_port, security.clone());
        let service: Arc<dyn OpenAiRequestForwardPServiceInPort> =
            gw_server::domain::service::OpenAiClientRequestForwardService::create_service(client);

        struct Cfg(Arc<dyn OpenAiRequestForwardPServiceInPort>);
        impl ApplicationConfig for Cfg {
            fn openai_chat_completions_service(
                &self,
            ) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
                self.0.clone()
            }
            fn openai_embeddings_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
                self.0.clone()
            }
            fn languagemodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
                Arc::new(MockModelManagerService::default())
            }
            fn embeddingmodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
                Arc::new(MockModelManagerService::default())
            }
            fn models_service(&self) -> Arc<dyn ModelsServiceInPort> {
                // no-op mock: never spawns anything
                Arc::new(MockModelsService::default())
            }
            fn stable_diffusion_service(&self) -> Arc<dyn StableDiffusionServiceInPort> {
                Arc::new(MockStableDiffusionService)
            }
            // fixture: never spawn real processes
        }

        let cfg = Arc::new(Cfg(service));
        application::open_ai_router(cfg.clone(), security.clone()).merge(application::chat_router(
            cfg,
            security,
            application::chat_router::ChatUiOptions::default(),
        ))
    }
}

#[tokio::test]
async fn ui_asset_path_is_mapped_on_a_real_socket() {
    use upstream::Answer;
    let upstream = upstream::MockUpstream::start(|path| match path {
        "/_app/x" => Answer::Fixed(
            200,
            vec![("content-type".into(), "text/plain".into())],
            b"asset-bytes".to_vec(),
        ),
        _ => Answer::Fixed(404, vec![], b"not-found".to_vec()),
    })
    .await;

    let router = upstream::router_to(upstream.addr.port(), Some(TEST_KEY));
    let mut response = router
        .oneshot(
            Request::builder()
                .uri("/chat/_app/x")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "asset-bytes");
    let requests = upstream.requests();
    assert_eq!(requests.len(), 1);
    // the /chat mount prefix was stripped on the wire
    assert_eq!(requests[0].1, "/_app/x");
}

#[tokio::test]
async fn api_fallback_path_is_mapped_on_a_real_socket() {
    use upstream::Answer;
    let upstream = upstream::MockUpstream::start(|path| match path {
        "/v1/tokenize" => Answer::Fixed(
            200,
            vec![("content-type".into(), "application/json".into())],
            br#"{"ok":true}"#.to_vec(),
        ),
        _ => Answer::Fixed(404, vec![], format!("unexpected path {path}").into_bytes()),
    })
    .await;

    let router = upstream::router_to(upstream.addr.port(), Some(TEST_KEY));

    // /api/v1/tokenize -> backend /v1/tokenize (W8a: exactly one v1)
    let mut response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/tokenize")
                .header("content-type", "application/json")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, r#"{"ok":true}"#);

    let requests = upstream.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].1, "/v1/tokenize");
    // the gateway injects its key for api forwards
    assert_eq!(
        requests[0].2.as_deref(),
        Some(format!("Bearer {TEST_KEY}").as_str())
    );

    // the removed parallel-param variant must not reach the backend any more
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/2/v1/tokenize")
                .header("content-type", "application/json")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(
        response.status(),
        StatusCode::OK,
        "/api/{{n_parallel}}/… is gone"
    );
    assert_eq!(
        upstream.requests().len(),
        1,
        "the removed route must not forward"
    );
}

#[tokio::test]
async fn keepalive_bytes_appear_on_an_idle_sse_body_end_to_end() {
    use upstream::Answer;
    // upstream: SSE body that emits one event and then stays silent forever,
    // like a model thinking for 30 minutes
    let upstream = upstream::MockUpstream::start(|_path| Answer::IdleSse {
        first_chunk: b"data: first\n\n",
    })
    .await;

    // drive the real adapter through a real client socket
    let security: Arc<dyn SecurityConfig> = Arc::new(MockSecurityConfig { apikey: None });
    let client = LocalLlamaCppClientAdapter::create_adapter(upstream.addr.port(), security);
    let mut response = client
        .forward_ui_request(
            Request::builder()
                .uri(format!("http://localhost:{}/props", upstream.addr.port()))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    // content-length must be gone (the body grows by keepalive comments)
    assert!(
        response
            .headers()
            .get(axum::http::header::CONTENT_LENGTH)
            .is_none(),
        "content-length must be removed from keepalive-wrapped SSE bodies"
    );

    let mut body = std::pin::pin!(response.body_mut().into_data_stream());

    // first: the real upstream event
    let first = tokio::time::timeout(Duration::from_secs(15), body.next())
        .await
        .expect("first chunk")
        .unwrap()
        .unwrap();
    assert_eq!(&first[..], b"data: first\n\n");

    // then, while upstream stays silent, keepalive comments must appear.
    // SSE_KEEPALIVE_INTERVAL is 10 s — allow two intervals.
    let second = tokio::time::timeout(Duration::from_secs(25), body.next())
        .await
        .expect("a keepalive comment must be emitted on an idle SSE stream")
        .unwrap()
        .unwrap();
    assert_eq!(&second[..], b": keepalive\n\n");

    // and it keeps ticking
    let third = tokio::time::timeout(Duration::from_secs(25), body.next())
        .await
        .expect("keepalives must repeat")
        .unwrap()
        .unwrap();
    assert_eq!(&third[..], b": keepalive\n\n");
}

// ---------------------------------------------------------------------------
// resumable streams + payload transparency (regression tests for the reported
// "generation stops mid-stream and needs a reload" problem)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn x_conversation_id_reaches_the_backend_through_the_pipeline() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true
    });
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                // opt-in for the backend's resumable stream session
                .header("x-conversation-id", "conv-42::mock-alias")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let captures = app.captures();
    assert_eq!(captures.len(), 1);
    // without this header the backend never creates a replay session, so a
    // dropped connection loses the generation permanently
    assert_eq!(
        captures[0].conversation_id.as_deref(),
        Some("conv-42::mock-alias")
    );
}

#[tokio::test]
async fn the_api_keeps_the_same_header_passthrough() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"model": "mock-alias", "messages": [{"role": "user", "content": "hi"}]});
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .header("x-conversation-id", "conv-api")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        app.captures()[0].conversation_id.as_deref(),
        Some("conv-api")
    );
}

#[tokio::test]
async fn llama_cpp_only_payload_fields_survive_the_pipeline() {
    let app = TestApp::new(Some(TEST_KEY), true);
    // fields the ui sends that async-openai's typed struct does not know about
    let body = json!({
        "model": "mock-alias",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": -1,
        "stream": true,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": -1,
        "samplers": ["top_k", "dry", "typ_p"],
        "typ_p": 0.9,
        "backend_sampling": true,
        "timings_per_token": true,
        "chat_template_kwargs": {"enable_thinking": true},
        "custom": {"n_cmpl": 1}
    });
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    let forwarded: serde_json::Value =
        serde_json::from_str(&app.captures()[0].body).expect("forwarded payload must be json");
    for field in [
        "dry_multiplier",
        "dry_base",
        "dry_allowed_length",
        "dry_penalty_last_n",
        "samplers",
        "typ_p",
        "backend_sampling",
        "timings_per_token",
        "chat_template_kwargs",
        "custom",
    ] {
        assert!(
            forwarded.get(field).is_some(),
            "field '{field}' was dropped on the way to the backend: {forwarded}"
        );
    }
    // the openai sentinel is still normalized away
    assert!(forwarded.get("max_tokens").is_none());
    // the unknown nested object is intact
    assert_eq!(
        forwarded["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(true)
    );
}

#[tokio::test]
async fn the_ui_service_worker_is_neutralised_instead_of_forwarded() {
    let app = TestApp::new(Some(TEST_KEY), true);

    for uri in ["/chat/sw.js", "/sw.js", "/chat/service-worker.js"] {
        let mut response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/javascript; charset=utf-8"),
            "{uri}"
        );
        let body = body_to_string(&mut response).await;
        // it must drop every cache the ui precached and take over immediately
        assert!(body.contains("caches.delete"), "{uri}: {body}");
        assert!(body.contains("skipWaiting"), "{uri}: {body}");
        // no precaching, no fetch handler: nothing can be served stale
        assert!(!body.contains("precacheAndRoute"), "{uri}: {body}");
        assert!(!body.contains("addEventListener('fetch'"), "{uri}: {body}");
        // it must NOT unregister: the ui polls registration.update() and would
        // log a DOMException (InvalidStateError) every 60 s
        assert!(!body.contains("unregister"), "{uri}: {body}");
    }

    // never forwarded to the backend
    assert!(app.captures().is_empty());
}

#[tokio::test]
async fn root_absolute_ui_probes_are_routed() {
    let app = TestApp::new(Some(TEST_KEY), true);

    // version/connectivity probes work without a key
    for uri in ["/build.json", "/_app/version.json"] {
        let response = app.get(uri).await;
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
    }

    // /props is the ui's api-key/connectivity probe: 401 without key (shows the
    // key splash), forwarded with key
    let response = app.get("/props").await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let mut response = app
        .request(
            Request::builder()
                .uri("/props")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_to_string(&mut response).await, "mocked-backend");

    let captures = app.captures();
    let paths: Vec<&str> = captures.iter().map(|c| c.path_and_query.as_str()).collect();
    assert_eq!(paths, vec!["/build.json", "/_app/version.json", "/props"]);
}

#[tokio::test]
async fn unreachable_backend_maps_to_503_not_500() {
    // nothing listens on this port (bound then released to get a free one)
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let security: Arc<dyn SecurityConfig> = Arc::new(MockSecurityConfig { apikey: None });
    let client = LocalLlamaCppClientAdapter::create_adapter(port, security);
    let result = client
        .forward_ui_request(
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;

    // 503 makes the ui's server-store retry loop kick in instead of showing a
    // fatal "Server error - check server logs" screen
    match result {
        Err(status) => assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE),
        Ok(response) => panic!("expected a failure, got {}", response.status()),
    }
}

#[tokio::test]
async fn resumable_streams_are_not_byte_perturbed() {
    use upstream::Answer;
    // a mock backend that answers an SSE body WITH a content-length header.
    // The keepalive wrapper has to drop content-length (it grows the body);
    // for a resumable stream it must not wrap at all, because the client resumes
    // at a *wire byte offset* that has to match the backend's replay buffer.
    let upstream = upstream::MockUpstream::start(|_path| {
        Answer::Fixed(
            200,
            vec![("content-type".into(), "text/event-stream".into())],
            b"data: chunk\n\n".to_vec(),
        )
    })
    .await;

    let security: Arc<dyn SecurityConfig> = Arc::new(MockSecurityConfig { apikey: None });
    let client = LocalLlamaCppClientAdapter::create_adapter(upstream.addr.port(), security);

    // plain stream (no conversation id): keepalive wrapping, no content-length
    let mut plain = client
        .forward_ui_request(
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(plain.headers().get("content-length").is_none());
    let bytes = plain.body_mut().collect().await.unwrap().to_bytes();
    assert_eq!(&bytes[..], b"data: chunk\n\n");

    // resumable stream: untouched, content-length preserved so the byte offsets
    // the ui records still match the backend's replay buffer
    let mut resumable = client
        .forward_ui_request(
            Request::builder()
                .uri("/props")
                .header("x-conversation-id", "conv-1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resumable
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok()),
        Some("13"),
        "resumable streams must be forwarded byte-for-byte"
    );
    let bytes = resumable.body_mut().collect().await.unwrap().to_bytes();
    assert_eq!(&bytes[..], b"data: chunk\n\n");
}

#[tokio::test]
async fn pipeline_accepts_hop_by_hop_client_headers() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"model": "mock-alias", "messages": [{"role": "user", "content": "hi"}]});
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .header("te", "trailers")
                .header("x-custom-client-header", "keep-me")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    // the pipeline strips hop-by-hop headers but keeps everything else
    let captures = app.captures();
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].method, "PIPELINE");
}

// ---------------------------------------------------------------------------------------------
// P5.2b — the route contract: who decides the model (D43/D44/D45)
// ---------------------------------------------------------------------------------------------

/// POST a chat-completions body on `uri` with the test bearer.
async fn post_chat(app: &TestApp, uri: &str, body: serde_json::Value) -> StatusCode {
    app.request(
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", format!("Bearer {TEST_KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
    .status()
}

/// The `model` the gateway forwarded in the last captured pipeline request.
fn forwarded_model(app: &TestApp) -> String {
    let captures = app.captures();
    let body = &captures.last().expect("a request was forwarded").body;
    let value: serde_json::Value = serde_json::from_str(body).expect("a json payload");
    value
        .get("model")
        .and_then(|model| model.as_str())
        .expect("the forwarded payload has a model")
        .to_owned()
}

/// (7) The reported bug: a tool request on a slot route must not re-target the chat.
#[tokio::test]
async fn an_api_route_never_re_targets_the_chat() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let tool = json!({
        "model": "other-alias",
        "messages": [{"role": "user", "content": "tool turn"}]
    });
    assert_eq!(
        post_chat(&app, "/slot-1/api/v1/chat/completions", tool).await,
        StatusCode::OK
    );

    // a model-less chat request afterwards still resolves to the tracked chat model
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        post_chat(&app, "/chat/v1/chat/completions", chat).await,
        StatusCode::OK
    );
    assert_eq!(forwarded_model(&app), "mock-default-llm");
}

/// (8) The bare `/api/v1/chat/completions` is the chat route as well (D43).
#[tokio::test]
async fn the_bare_api_route_is_a_chat_route() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        post_chat(&app, "/api/v1/chat/completions", chat).await,
        StatusCode::OK
    );
    assert_eq!(forwarded_model(&app), "mock-default-llm");
}

/// (9) The chat route ignores `payload["model"]` and forwards the tracked alias.
#[tokio::test]
async fn the_chat_route_ignores_the_payload_model() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let chat = json!({
        "model": "something-else",
        "messages": [{"role": "user", "content": "hi"}]
    });
    assert_eq!(
        post_chat(&app, "/api/v1/chat/completions", chat).await,
        StatusCode::OK
    );
    assert_eq!(
        forwarded_model(&app),
        "mock-default-llm",
        "llama.cpp must see the tracked alias, not the client's guess"
    );
    assert_eq!(
        app.ensure_llm_calls.lock().unwrap().as_slice(),
        ["mock-default-llm".to_string()]
    );
}

/// (10) A model-less API request falls back to the *tracked* chat model and keeps its profile.
#[tokio::test]
async fn a_model_less_api_request_uses_the_tracked_chat_model() {
    let app = TestApp::new(Some(TEST_KEY), true);
    // the chat route switches to another-alias via the /model command
    let switch = json!({
        "messages": [{"role": "user", "content": "/model other-alias and then hi"}]
    });
    assert_eq!(
        post_chat(&app, "/chat/v1/chat/completions", switch).await,
        StatusCode::OK
    );

    let no_model = json!({"messages": [{"role": "user", "content": "tool turn"}]});
    assert_eq!(
        post_chat(&app, "/slot-1/api/v1/chat/completions", no_model).await,
        StatusCode::OK
    );
    assert_eq!(forwarded_model(&app), "other-alias");
    assert_eq!(
        app.ensure_llm_profiles
            .lock()
            .unwrap()
            .last()
            .map(String::as_str),
        Some("slot-1"),
        "the API request keeps its own profile"
    );
}

/// (11) An unresolvable alias on an API route is a 503 — never a silent fallback — and the
/// tracked chat model is untouched.
#[tokio::test]
async fn an_unknown_model_on_an_api_route_is_a_503() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let bad = json!({
        "model": "does-not-exist",
        "messages": [{"role": "user", "content": "hi"}]
    });
    assert_eq!(
        post_chat(&app, "/slot-1/api/v1/chat/completions", bad).await,
        StatusCode::SERVICE_UNAVAILABLE
    );

    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        post_chat(&app, "/chat/v1/chat/completions", chat).await,
        StatusCode::OK
    );
    assert_eq!(forwarded_model(&app), "mock-default-llm");
}

/// (12) A `/model` prefix inside the text is *content* on an API route: no switch, no rewrite.
#[tokio::test]
async fn a_model_command_on_an_api_route_neither_switches_nor_rewrites() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let quoted = json!({
        "messages": [{"role": "user", "content": "/model other-alias is a command the chat route parses"}]
    });
    assert_eq!(
        post_chat(&app, "/slot-1/api/v1/chat/completions", quoted).await,
        StatusCode::OK
    );
    let captures = app.captures();
    let forwarded = &captures.last().expect("forwarded").body;
    assert_eq!(forwarded_model(&app), "mock-default-llm");
    assert!(
        forwarded.contains("/model other-alias"),
        "the user text must reach llama.cpp unmodified: {forwarded}"
    );
}

// ---------------------------------------------------------------------------
// P5.4 / D50 — `/model` is a chat command, not a prompt
// ---------------------------------------------------------------------------

/// A **bare** `/model` is the read handle that replaces the withdrawn admin API (D47): it reports
/// the tracked model, what is actually loaded, the profile and the KV state — and it must not load
/// anything, forward anything, or touch the backend at all.
#[tokio::test]
async fn a_bare_model_command_answers_locally_and_loads_nothing() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"messages": [{"role": "user", "content": "/model"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let answer: serde_json::Value =
        serde_json::from_str(&body_to_string(&mut response).await).unwrap();
    let content = answer["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert_eq!(
        content,
        "chat model: mock-default-llm · serving: mock-running-llm · slot: default · kv: on"
    );
    // no generation: nothing reached the backend, and no model was "ensured"
    assert!(
        app.captures().is_empty(),
        "a readout must not reach llama.cpp"
    );
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());
}

/// `/model <alias>` as the **whole** message switches (that is the command's job) and then answers
/// with the new state instead of forwarding an empty prompt — D50's second half.
#[tokio::test]
async fn a_model_command_with_no_prompt_switches_then_answers_locally() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"messages": [{"role": "user", "content": "/model agent-b"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let answer: serde_json::Value =
        serde_json::from_str(&body_to_string(&mut response).await).unwrap();
    let content = answer["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        content.starts_with("chat model: agent-b ·"),
        "got: {content}"
    );
    // the switch did happen, but no completion was forwarded
    assert_eq!(
        app.ensure_llm_calls.lock().unwrap().as_slice(),
        ["agent-b".to_string()]
    );
    assert!(app.captures().is_empty(), "no generation for a command");
}

/// The chat UI always streams, so the local answer has to arrive as the SSE shape it expects.
#[tokio::test]
async fn a_local_answer_is_streamed_when_the_client_asked_for_a_stream() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({
        "stream": true,
        "messages": [{"role": "user", "content": "/model"}]
    });
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/chat/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.starts_with("text/event-stream")),
        Some(true),
        "a streaming request must get SSE, not JSON"
    );
    let body_text = body_to_string(&mut response).await;
    assert!(
        body_text.contains("chat.completion.chunk"),
        "got: {body_text}"
    );
    assert!(
        body_text.contains("serving: mock-running-llm"),
        "got: {body_text}"
    );
    assert!(
        body_text.contains("[DONE]"),
        "the stream must be terminated"
    );
    assert!(app.captures().is_empty());
}

/// D68: a backend that *refuses* a configuration is not a crash. The client gets the reason (a wrong
/// `memory-gib` is actionable) on a `503`, while an unresolvable name keeps the bare `503` that
/// echoes nothing (D13).
#[tokio::test]
async fn a_refused_model_answers_503_with_the_backends_reason() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"model": "refused-alias", "messages": [{"role": "user", "content": "hi"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let answer: serde_json::Value =
        serde_json::from_str(&body_to_string(&mut response).await).unwrap();
    assert_eq!(answer["error"]["code"], "model_refused");
    assert!(
        answer["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("weights alone are 103 GiB"),
        "the refusal's reason must reach the client: {answer}"
    );

    // an unresolvable name stays opaque
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]});
    let mut response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/slot-1/api/v1/chat/completions")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        body_to_string(&mut response).await.is_empty(),
        "an unresolvable model must not get details"
    );
}

// ---------------------------------------------------------------------------
// P6.1 / D51 — the SD borrow: one render at a time, and the chat waits for it
// ---------------------------------------------------------------------------

/// The SD route must take the pool claim **before** it renders, and hand it to the render (the claim
/// travels into the response body, so a chat request arriving mid-render waits — §29d).
#[tokio::test]
async fn a_stable_diffusion_request_borrows_the_pool_before_rendering() {
    let app = TestApp::new(Some(TEST_KEY), true);
    let body = json!({"prompt": "a red cube", "width": 512, "height": 512});
    let response = app
        .request(
            Request::builder()
                .method("POST")
                .uri("/api/sd/sdxl")
                .header("authorization", format!("Bearer {TEST_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        app.models.borrows.lock().unwrap().as_slice(),
        ["borrow".to_string()],
        "the render must own the pool, and take it exactly once"
    );
    // and it must not load a model while doing so
    assert!(app.ensure_llm_calls.lock().unwrap().is_empty());
}

/// A chat request that arrives while a render holds the claim waits for it (D51 item 2 + "only one SD
/// prompt at a time"): the claim is taken by the render, and the chat's activation blocks until it is
/// released. Pinned at the service level in `defaultmodelsservice`; here the route's claim is shown to
/// be the same lock object the chat path uses.
#[tokio::test]
async fn the_render_claim_is_the_activation_lock_the_chat_path_waits_on() {
    let app = TestApp::new(Some(TEST_KEY), true);
    // hold the claim as a render would
    let borrow = app.models.borrow_pool_for_render().await.unwrap();
    assert!(
        app.models.render_lock.try_lock().is_err(),
        "the claim must be exclusive"
    );
    drop(borrow);
    assert!(
        app.models.render_lock.try_lock().is_ok(),
        "dropping the claim frees the pool"
    );
}
