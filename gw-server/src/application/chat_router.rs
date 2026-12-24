//! The chat surface — the one part of this server that is **deliberately llama.cpp-shaped**.
//!
//! Kept in its own module, with its own routes and its own completion handler, because it is on its
//! way out: the operator plans to replace it with a modular frontend (open-webui and friends), at
//! which point this file and its mount in `main.rs` are deleted and the API surface in `openairouter`
//! is untouched. Everything here may therefore assume llama.cpp: the chat UI bundle proxied under
//! `/chat`, the tracked chat model (D44), the `/model` and `/stop` commands, the answer's `model`
//! rewrite (D75), and the chat-template/reasoning flags.
//!
//! It shares exactly two things with the rest of the server: [`crate::application::completions`]
//! (forwarding, request defaults, the `503` shape) and [`crate::application::openairouter::get_models`]
//! (the UI's model list). Nothing in `openairouter` depends on this module.

use crate::{
    application::{
        completions::{
            CompletionRequest, activation_error_response, forward_completion, request_cancel,
            respond_with_keepalive,
        },
        middleware::{check_auth, check_bearer},
        openairouter::{get_models, post_embeddings},
    },
    domain::slot::Slot,
    model::{ApplicationConfig, SecurityConfig},
};
use axum::{
    Json,
    body::Body,
    extract::{Path, Request, State},
    http::{Method, Response, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Redirect},
    routing::{Router, any, get, post},
};
use futures_util::stream;
use std::sync::Arc;
use tracing::{error, info, warn};

/// The two deployment switches that exist **only** for the chat surface. They used to sit on
/// `ApplicationConfig` (the trait every service sees), which is exactly the kind of leak this module
/// exists to stop: they are passed in here instead, and disappear with the module.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChatUiOptions {
    /// serve the upstream ui model on a document load (off for fixtures that must not spawn backends)
    pub ensure_chat_model_on_document: bool,
    /// forward the upstream pwa service worker instead of the kill switch (opt-in, see
    /// `chat_ui_service_worker`)
    pub forward_pwa_service_worker: bool,
}

/// state shared by the chat-ui routes
#[derive(Clone)]
struct ChatUiState {
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
    options: ChatUiOptions,
}

pub fn create_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
    options: ChatUiOptions,
) -> Router {
    let chat_ui_state = ChatUiState {
        config: config.clone(),
        security_config: security_config.clone(),
        options,
    };

    // --- the chat completion route --------------------------------------------
    //   `/api/v1/chat/completions` on the bare host IS the chat route (D43/D44): the payload's
    //   `model` is ignored, the model is tracked server-side, `/model` and `/stop` work here.
    let chat_secured = Router::new()
        .route("/api/v1/chat/completions", post(post_completions))
        .layer(axum::middleware::from_fn_with_state(
            security_config.clone(),
            check_auth,
        ))
        .with_state(config.clone());

    // --- chat-ui ---------------------------------------------------------------
    //   the upstream ui is re-presented under /chat. There is intentionally no
    //   route- or content-whitelist any more: reads are forwarded transparently
    //   (the backend's own auth middleware decides what is public), writes are
    //   secured, and endpoints the ui requests root-absolute are aliased below.

    let chat_ui = Router::new()
        .route("/chat", get(redirect_chat))
        .route("/chat/", get(chat_ui_document_handler))
        // the upstream ui registers its service worker relatively, so it lands
        // on /chat/sw.js (older bundles) or /chat/service-worker.js (the current
        // naming). see chat_ui_service_worker for why we do not forward either
        .route("/chat/sw.js", get(chat_ui_service_worker))
        .route("/chat/service-worker.js", get(chat_ui_service_worker))
        .route("/chat/{*path}", any(chat_ui_dispatch))
        .with_state(chat_ui_state.clone());

    // root-absolute read-endpoints used by the upstream ui
    let chat_ui_open_aliases = Router::new()
        .route("/v1/models", get(get_models))
        .route("/health", get(forward_ui))
        .route("/v1/health", get(forward_ui))
        // the ui prefixes these with its (empty) sveltekit base, so they are
        // requested at the origin root, not under /chat
        .route("/build.json", get(forward_ui))
        .route("/_app/version.json", get(forward_ui))
        .with_state(config.clone());

    // legacy root-scoped service worker registrations (pre /chat era) - it needs the chat options,
    // so it carries the chat-ui state rather than the bare config
    let legacy_service_worker = Router::new()
        .route("/sw.js", get(root_service_worker))
        .with_state(chat_ui_state);

    let chat_ui_secured_aliases = Router::new()
        .route("/models", any(forward_ui))
        .route("/models/{*path}", any(forward_ui))
        .route("/tools", any(forward_ui))
        .route("/cors-proxy", any(forward_ui))
        // the ui probes /props for api-key validation and connectivity; without
        // this alias those probes 404 and the error screen never recovers
        .route("/props", any(forward_ui))
        .layer(axum::middleware::from_fn_with_state(
            security_config,
            check_auth,
        ))
        .with_state(config);

    Router::new()
        .merge(chat_secured)
        .merge(chat_ui)
        .merge(chat_ui_open_aliases)
        .merge(chat_ui_secured_aliases)
        .merge(legacy_service_worker)
}
/// `/chat` must be redirected to `/chat/`: the ui is a single-page app whose
/// relative urls are resolved against the document url, so the trailing slash is
/// what keeps every request inside the prefix.
///
/// `307`, not `308` (D49): axum 0.8's `Redirect::permanent` is **308 Permanent
/// Redirect**, and like 301 it is cacheable by default - a trailing-slash
/// normalization is not something a browser should remember forever, because a
/// later decision to serve the document at `/chat` directly would be fought by
/// cached redirects in every browser that ever visited. `Redirect::temporary`
/// answers 307: keeps the method, not cached by default.
async fn redirect_chat() -> Redirect {
    Redirect::temporary("/chat/")
}

async fn chat_ui_dispatch(
    State(state): State<ChatUiState>,
    Path(path): Path<String>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    chat_ui_dispatch_for(Slot::default_slot(), state, path, request).await
}

async fn chat_ui_dispatch_for(
    profile: Slot,
    state: ChatUiState,
    path: String,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let is_read = matches!(*request.method(), Method::GET | Method::HEAD);

    // reads stay public (upstream serves the ui and its assets without a key);
    // everything else needs the apikey, exactly like the rest of the gateway
    if !is_read {
        check_bearer(&state.security_config, request.headers())?;
    }

    match (is_read, path.as_str()) {
        // the document: make sure *some* language model is being served
        (true, "") => chat_ui_document_for(profile, state, request).await,
        // requests issued by the ui itself are routed through the same pipeline
        // as the public api, so model-switching and the /model & /stop commands
        // keep working
        (false, "v1/chat/completions") => {
            post_completions(State(state.config.clone()), request).await
        }
        (false, "v1/embeddings") => post_embeddings(State(state.config.clone()), request).await,
        // anything else: forwarded transparently - unknown upstream endpoints
        // work by construction
        _ => {
            state
                .config
                .openai_chat_completions_service()
                .forward_ui_request(request)
                .await
        }
    }
}

async fn chat_ui_document_handler(
    State(state): State<ChatUiState>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    chat_ui_document(state, request).await
}

async fn chat_ui_document(
    state: ChatUiState,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    chat_ui_document_for(Slot::default_slot(), state, request).await
}

async fn chat_ui_document_for(
    profile: Slot,
    state: ChatUiState,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let cancel = request_cancel();
    if state.options.ensure_chat_model_on_document {
        // D44: opening the page must neither force the env default nor fight the tracked chat
        // model — it ensures whatever the chat is actually conversing with.
        let default_model_alias = state.config.models_service().current_chat_model().await;
        state
            .config
            .models_service()
            .ensure_any_languagemodel_is_served(profile, &default_model_alias, &cancel)
            .await
            // 503 (not 500) so the ui treats it as "still starting" and retries
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    }
    state
        .config
        .openai_chat_completions_service()
        .forward_ui_request(request)
        .await
}

/// The llama.cpp ui installs its own workbox service worker with
/// `register("./sw.js", {scope: "./"})` — or, in newer bundles, `./service-worker.js` —
/// i.e. at `/chat/sw.js` / `/chat/service-worker.js` with scope `/chat/` when
/// re-presented by the gateway. That worker precaches the *document* (`./`) plus the
/// hashed bundle, and keeps serving them from cache. After a llama.cpp rebuild the page
/// would keep running the previous build (which then talks to a newer backend) until the
/// browser cache is cleared by hand.
///
/// The stale worker is not merely cosmetic: the current bundle never re-registers, it
/// only polls `registration.update()`, which re-fetches the *existing* registration's
/// script url. And a document served from the precache never reaches the gateway, so
/// the chat-model ensure on the document route never runs — measured 2026-11-30: no
/// backend was ever started, every proxied `/props` answered `503`, and the ui looped
/// on "loading model" forever. Neutralising only `sw.js` was therefore half the fix.
///
/// The gateway therefore answers both worker urls itself with an inert worker: it has
/// no fetch handler and no precache, so it cannot serve anything stale, but it
/// stays registered. It deletes every cache left behind by the old worker and
/// reloads the controlled windows once (only when it actually cleaned something,
/// so there is no reload loop).
///
/// Staying registered is deliberate: `unregister()` would make the ui's own 60 s
/// update poll (`registration.update()`) reject with `InvalidStateError` and log a
/// DOMException to the console for as long as the page is open. Not claiming
/// clients is deliberate too - an uncontrolled page keeps the ui's
/// localStorage-based build-version check working.
///
async fn chat_ui_service_worker(
    State(state): State<ChatUiState>,
    request: Request,
) -> Response<Body> {
    if state.options.forward_pwa_service_worker {
        // opt-in: forward the real worker and keep upstream pwa behaviour
        return match state
            .config
            .openai_chat_completions_service()
            .forward_ui_request(request)
            .await
        {
            Ok(response) => response,
            Err(status) => status.into_response(),
        };
    }

    kill_switch_service_worker_response()
}

/// same as `chat_ui_service_worker`, for legacy root-scoped registrations
async fn root_service_worker(State(state): State<ChatUiState>, request: Request) -> Response<Body> {
    if state.options.forward_pwa_service_worker {
        return match state
            .config
            .openai_chat_completions_service()
            .forward_ui_request(request)
            .await
        {
            Ok(response) => response,
            Err(status) => status.into_response(),
        };
    }

    kill_switch_service_worker_response()
}

fn kill_switch_service_worker_response() -> Response<Body> {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/javascript; charset=utf-8")
        .header("cache-control", "no-cache, no-store, must-revalidate")
        .body(Body::from(CHAT_UI_SERVICE_WORKER_KILL_SWITCH))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// neutralises the stale llama.cpp ui service worker and everything it cached.
/// see `chat_ui_service_worker`.
///
/// deliberately NOT `self.registration.unregister()`: the ui polls
/// `registration.update()` every 60 s and an unregistered registration makes that
/// reject with a DOMException (`InvalidStateError`), which the ui logs as a red
/// console error. An inert-but-registered worker is just as harmless and quiet.
const CHAT_UI_SERVICE_WORKER_KILL_SWITCH: &str = r#"
// served by mai-server: the llama.cpp ui's precaching service worker pins a
// stale document + bundle across backend rebuilds. this worker replaces it and
// deliberately does nothing: no precache, no fetch handler, so nothing can be
// served from a previous build.
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    let hadCaches = false;
    try {
      const keys = await caches.keys();
      hadCaches = keys.length > 0;
      await Promise.all(keys.map((key) => caches.delete(key)));
    } catch (e) {
      // no cache api (or denied) - nothing to clean
    }
    if (hadCaches) {
      // the pages still running the previously cached bundle have to come back
      // for the freshly served one. guarded by hadCaches so this cannot loop.
      try {
        const clients = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
        for (const client of clients) {
          client.navigate(client.url).catch(() => {});
        }
      } catch (e) {
        // client list unavailable - the user can simply reload
      }
    }
  })());
});
"#;

async fn forward_ui(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    application_config
        .openai_chat_completions_service()
        .forward_ui_request(request)
        .await
}

/// The chat route: `/model` and `/stop` are commands here, the model is the tracked one (D44), and
/// the answer's `model` is rewritten to what was served (D75).
async fn post_completions(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let mut request = CompletionRequest::read(request, &application_config).await?;

    // `/stop` is a chat-route command (D48): an API client must not stop the chat's model
    if check_user_prompt_for_stop_llamacpp(&mut request.payload) {
        return Ok(stop_everything(&application_config).await);
    }

    // P5.4/D50: a **command-only** message is answered here, and `/model` with no argument
    // reads the state out - neither is forwarded as a prompt. `/model` alone must not cost a
    // model load (that is the whole point of a read handle, D47).
    let command = take_chat_model_command(&mut request.payload);
    if matches!(command, Some(ModelCommand::Readout)) {
        return Ok(local_chat_answer(
            &request.payload,
            &chat_state_readout(&application_config).await,
        ));
    }
    if let (Some(claimed), None) = (&request.client_model, chat_command_alias(&command)) {
        warn!(
            "chat route ignores payload model '{claimed}' - the chat model is tracked; use `/model <alias>` or a /slot-n route to choose a model"
        );
    }
    let streaming = request
        .payload
        .get("stream")
        .and_then(|stream| stream.as_bool())
        .unwrap_or(false);
    let keepalive_interval = application_config.nonstream_json_keepalive_interval();
    respond_with_keepalive(
        keepalive_interval,
        streaming,
        serve_chat_completion(application_config, request, command),
    )
    .await
}

async fn serve_chat_completion(
    application_config: Arc<dyn ApplicationConfig>,
    mut request: CompletionRequest,
    command: Option<ModelCommand>,
) -> Result<Response<Body>, StatusCode> {
    let alias = chat_command_alias(&command);
    let served = match application_config
        .models_service()
        .ensure_chat_model_is_served(alias.map(str::to_owned), &request.cancel)
        .await
    {
        Ok(served) => served,
        Err(error) => {
            error!("error serving the chat model");
            return Ok(activation_error_response(error));
        }
    };
    if matches!(command, Some(ModelCommand::SetOnly(_))) {
        // the switch happened; the answer to "do it" is the new state, not a generation
        return Ok(local_chat_answer(
            &request.payload,
            &chat_state_readout(&application_config).await,
        ));
    }
    // llama.cpp must see the truth, not what the client guessed
    if let Some(object) = request.payload.as_object_mut() {
        object.insert(
            "model".to_owned(),
            serde_json::Value::String(served.clone()),
        );
    }

    forward_completion(
        &application_config,
        request.headers,
        request.payload,
        &served,
    )
    .await
}

/// `/stop`: abort a running render first (it holds the activation lock for its whole body, P6.1/D51
/// item 6), then the best-effort save (3.5/D42), then both backends.
async fn stop_everything(application_config: &Arc<dyn ApplicationConfig>) -> Response<Body> {
    use async_openai::types::chat::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
        FinishReason, Role,
    };
    use axum::response::sse::{Event, Sse};
    use std::convert::Infallible;
    // 3.5 (design §14): the current context is saved *before* the stop - a manual
    // /stop must not silently drop it (best-effort; a failed save never blocks it)
    //
    // P6.1/D51 item 6: abort the render **first**. It holds the activation lock for its whole body,
    // so `save_current_before_stop` (which takes that lock) would otherwise block until the render
    // finished - and `/stop` during a render is exactly the "stop everything now" the operator means.
    // `abort_all` kills and awaits the child (verified, U4/§27d), the render's body ends, the borrow
    // drops, and the save below runs immediately.
    application_config
        .stable_diffusion_service()
        .abort_all()
        .await;
    application_config
        .models_service()
        .save_current_before_stop()
        .await;
    application_config
        .languagemodelmanager_service()
        .stop_llamacpp_process()
        .await;
    application_config
        .embeddingmodelmanager_service()
        .stop_llamacpp_process()
        .await;
    let response_json = serde_json::to_string(&CreateChatCompletionStreamResponse {
        id: "none".into(),
        choices: vec![ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some("No llama.cpp-processes running".into()),
                tool_calls: None,
                #[allow(deprecated)]
                function_call: None,
                refusal: None,
            },
            finish_reason: Some(FinishReason::Stop), // Wichtig für das Client-Ende
            logprobs: None,
        }],
        service_tier: None,
        created: 0,
        model: "none".into(),
        #[allow(deprecated)]
        system_fingerprint: None,
        object: "chat.completion.chunk".into(), // Wichtig für Kompatibilität
        usage: None,
    })
    .unwrap();

    let stream = stream::iter(vec![
        Ok::<_, Infallible>(Event::default().data(response_json)),
        Ok::<_, Infallible>(Event::default().data("[DONE]")), // Beendet den Stream beim Client
    ]);

    Sse::new(stream).into_response()
}

fn process_last_user_prompt_in_chat_completions<T>(
    payload: &mut serde_json::Value,
    proc: impl Fn(&mut String) -> Option<T>,
) -> Option<T> {
    let messages = payload.get_mut("messages")?.as_array_mut()?;

    // last plain-text user message; multimodal content arrays are left alone
    let last_index = messages.iter().rposition(|message| {
        message
            .get("role")
            .and_then(|role| role.as_str())
            .is_some_and(|role| role == "user")
            && message.get("content").and_then(|c| c.as_str()).is_some()
    })?;

    let mut text = messages[last_index]
        .get("content")
        .and_then(|c| c.as_str())?
        .to_string();

    let detected = proc(&mut text)?;
    messages[last_index]["content"] = serde_json::Value::String(text);

    Some(detected)
}

/// The chat-route `/model` command, classified by what is left of the message (P5.4, D50).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ModelCommand {
    /// Bare `/model`: no argument, nothing to switch — answer with the state readout.
    Readout,
    /// `/model <alias>` as the whole message: switch, then answer with the readout instead of
    /// forwarding an empty prompt (today that empty prompt still costs a generation).
    SetOnly(String),
    /// `/model <alias>` followed by a real prompt: switch and forward the rest, as before.
    SetAndAsk(String),
}

/// The alias a [`ModelCommand`] carries, if any.
fn chat_command_alias(command: &Option<ModelCommand>) -> Option<&str> {
    match command {
        Some(ModelCommand::SetOnly(alias)) | Some(ModelCommand::SetAndAsk(alias)) => {
            Some(alias.as_str())
        }
        Some(ModelCommand::Readout) | None => None,
    }
}

/// Read the `/model` command (if any) out of the last user message and strip it from the prompt.
pub(crate) fn take_chat_model_command(payload: &mut serde_json::Value) -> Option<ModelCommand> {
    process_last_user_prompt_in_chat_completions(payload, |text| {
        const MODEL_COMMAND: &str = "/model";
        // the command is the *first word*: `/modelx` and `/models/…` are ordinary prompts
        let after = text.trim_start().strip_prefix(MODEL_COMMAND)?;
        if !after.is_empty() && !after.starts_with(char::is_whitespace) {
            return None;
        }
        let alias = after.split_whitespace().next().map(str::to_owned);
        let Some(alias) = alias else {
            // `/model` with no argument (D50): a read handle, not a prompt
            info!("detected bare /model command in user-text - will report the chat state");
            *text = String::new();
            return Some(ModelCommand::Readout);
        };
        info!("detected /model command in user-text - will set requested model to '{alias}'");
        let remaining = after
            .trim_start()
            .strip_prefix(alias.as_str())
            .unwrap_or_default()
            .trim_start()
            .to_owned();
        *text = remaining.clone();
        info!("removed extracted model-command from user-prompt.");
        info!("cleaned user-prompt: '{remaining}'");
        if remaining.is_empty() {
            Some(ModelCommand::SetOnly(alias))
        } else {
            Some(ModelCommand::SetAndAsk(alias))
        }
    })
}

/// `chat model: <tracked> · serving: <running alias or "nothing"> · slot: default · kv: <on|off>`
///
/// This is the read side of the withdrawn admin API (D47) where the operator actually is (D50): it
/// must never load a model — `get_running_languagemodel_alias` reads the managed process' state.
async fn chat_state_readout(application_config: &Arc<dyn ApplicationConfig>) -> String {
    let chat_model = application_config
        .models_service()
        .current_chat_model()
        .await;
    let serving = application_config
        .models_service()
        .get_running_languagemodel_alias()
        .await
        .unwrap_or_else(|| "nothing".to_owned());
    let kv = if application_config
        .models_service()
        .is_kv_persistence_enabled()
    {
        "on"
    } else {
        "off"
    };
    format!("chat model: {chat_model} · serving: {serving} · slot: default · kv: {kv}")
}

/// Answer a chat-route command locally, in the shape the client asked for: SSE when the request was
/// streaming (the chat UI always streams), a plain completion otherwise. No model is called, so this
/// costs nothing and works while nothing is loaded.
fn local_chat_answer(payload: &serde_json::Value, text: &str) -> Response<Body> {
    use axum::response::sse::{Event, Sse};
    use std::convert::Infallible;

    let model = payload
        .get("model")
        .and_then(|model| model.as_str())
        .unwrap_or("none")
        .to_owned();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);

    if payload
        .get("stream")
        .and_then(|stream| stream.as_bool())
        .unwrap_or(false)
    {
        let chunk = serde_json::json!({
            "id": "local-answer",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
        });
        let stream = stream::iter(vec![
            Ok::<_, Infallible>(Event::default().data(chunk.to_string())),
            Ok::<_, Infallible>(Event::default().data("[DONE]")),
        ]);
        return Sse::new(stream).into_response();
    }

    let answer = serde_json::json!({
        "id": "local-answer",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    });
    (StatusCode::OK, Json(answer)).into_response()
}

fn check_user_prompt_for_stop_llamacpp(payload: &mut serde_json::Value) -> bool {
    const STOP_COMMAND: &str = "/stop";
    if let Some(text) = process_last_user_prompt_in_chat_completions(payload, |text| {
        // Exact match only. The former `strip_prefix` arm stopped both backends on any
        // message merely *beginning* with "/stop" ("/stop that", "/stopwatch …") - a chat
        // keystroke destroying the whole slot's KV (KV-LOSS-FINDINGS C4).
        // The text is deliberately left alone: a detected `/stop` is short-circuited and never
        // forwarded, so stripping it would only change what the log shows.
        if text.trim() == STOP_COMMAND {
            Some(String::new())
        } else {
            None
        }
    }) {
        info!("detected {STOP_COMMAND} command in user-text - will set stop llama.cpp-processes");
        info!("removed extracted stop-command from user-prompt.");
        info!("cleaned user-prompt: '{text}'");
        true
    } else {
        false
    }
}

#[cfg(test)]
mod stop_command_tests {
    use super::check_user_prompt_for_stop_llamacpp;

    fn chat_payload(last_user_text: &str) -> serde_json::Value {
        serde_json::json!({
            "messages": [
                { "role": "user", "content": last_user_text }
            ]
        })
    }

    #[test]
    fn only_the_exact_stop_command_stops_the_backends() {
        let mut exact = chat_payload("/stop");
        assert!(check_user_prompt_for_stop_llamacpp(&mut exact));
        // the detected request is short-circuited and never forwarded, so the text is kept
        assert_eq!(exact["messages"][0]["content"], "/stop");

        for text in [
            "/stop that background job",
            "/stopwatch started",
            "please /stop",
            "/stop ",
            "  /stop  ",
        ] {
            let mut payload = chat_payload(text);
            let detected = check_user_prompt_for_stop_llamacpp(&mut payload);
            // "/stop " and "  /stop  " trim to the command; everything else must not stop
            assert_eq!(detected, text.trim() == "/stop", "text: {text:?}");
            // the message text itself is never modified (a detected one is not forwarded)
            assert_eq!(payload["messages"][0]["content"], text, "text: {text:?}");
        }
    }
}
