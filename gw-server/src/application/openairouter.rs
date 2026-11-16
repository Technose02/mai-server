use crate::{
    application::{
        middleware::{check_auth, check_bearer},
        model::{
            apply_request_defaults, normalize_chat_completions_payload,
            normalize_embeddings_payload, read_request_head_and_body,
        },
    },
    domain::{
        ports::{ActivationError, NeverCancelled, RequestCancel},
        profile::Profile,
    },
    model::ApplicationConfig,
    model::SecurityConfig,
};
use axum::{
    Json,
    body::Body,
    extract::{Path, Query, Request, State},
    http::{Method, Response, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Redirect},
    routing::{Router, any, get, post},
};
use futures_util::stream;
use staticmodelconfig::ModelList;
use std::{collections::HashMap, sync::Arc};
use tracing::{error, info, trace, warn};

/// D40: the client-request cancellation signal for one HTTP request. axum 0.8.x exposes no
/// observable client cancellation (verified in the vendored source: `axum_core::body::Body`
/// has no `is_canceled` / `cx.is_cancelled()`, and the body stream is fully consumed before
/// the activation wait, so a dropped connection is not observable from the handler) — the
/// signal is the never-firing one, and the disconnect exit is wired at the port level and
/// exercised by the service's unit tests. A future axum version (or a raw-connection hook)
/// can supply the real signal without touching the domain (docs/unreviewed-areas.md §20h).
fn request_cancel() -> Arc<dyn RequestCancel> {
    Arc::new(NeverCancelled)
}

/// state shared by the chat-ui routes
#[derive(Clone)]
struct ChatUiState {
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
}

pub fn create_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
) -> Router {
    let chat_ui_state = ChatUiState {
        config: config.clone(),
        security_config: security_config.clone(),
    };

    // --- openai-compatible api -------------------------------------------------
    //   paths and openness of these routes must not change: the api is the
    //   primary product of this server
    let api_open = Router::new()
        .route("/api/v1/models", get(get_models))
        .with_state(config.clone());

    let api_secured = Router::new()
        .route("/api/v1/chat/completions", post(post_completions))
        .route("/api/v1/embeddings", post(post_embeddings))
        .route("/api/v1/{*path}", any(api_fallback))
        // no `/api/v2`: `v1` is the only defined version at this root, and a version that nothing
        // claims is answered by the root fallback instead of by an explicit route. Same bare 404 to
        // the client, but `unmatched_route` also logs it - the mistyped version is exactly the case
        // worth seeing, and an explicit 404 route hid it (D46). An unknown suffix *under* `v1` is
        // still forwarded by `api_fallback`, so the transparent pass-through is unchanged.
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
        // on /chat/sw.js. see chat_ui_service_worker for why we do not forward it
        .route("/chat/sw.js", get(chat_ui_service_worker))
        .route("/chat/{*path}", any(chat_ui_dispatch))
        .with_state(chat_ui_state.clone());

    // --- the api routes (per-profile) ------------------------------------------
    //   a profile is a persisted KV-cache identity taken from the url path. It
    //   never decides which model is served (that stays alias-driven, see
    //   docs/kv-cache-profiles.md §3), so these routes run the *same* pipeline as
    //   the stateless ones and only pass the profile along.
    //
    //   The profile is one ordinary path segment, not a nested router per profile:
    //   the handler resolves it with `Profile::from_url_segment_enabled`, so an
    //   unknown name is a plain 404 and no request content can reach a path or a
    //   message.
    //
    //   One UI document, on the chat route: `/{profile}/chat…` is gone (D43). The
    //   chat profile is not a url segment at all (`Profile::has_url_segment`), so
    //   `/default/chat`, `/default/api/v1/…` and `/slot-1/chat/…` are all answered
    //   by the root fallback - a bare 404, logged, with nothing echoed back.
    let profile_routes = Router::new()
        .route("/{profile}/api/v1/{*path}", any(profile_api_dispatch))
        .with_state(chat_ui_state);

    // root-absolute read-endpoints used by the upstream ui
    let chat_ui_open_aliases = Router::new()
        .route("/v1/models", get(get_models))
        .route("/health", get(forward_ui))
        .route("/v1/health", get(forward_ui))
        // the ui prefixes these with its (empty) sveltekit base, so they are
        // requested at the origin root, not under /chat
        .route("/build.json", get(forward_ui))
        .route("/_app/version.json", get(forward_ui))
        // legacy root-scoped service worker registrations (pre /chat era)
        .route("/sw.js", get(root_service_worker))
        .with_state(config.clone());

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
        .merge(api_open)
        .merge(api_secured)
        .merge(chat_ui)
        .merge(chat_ui_open_aliases)
        .merge(chat_ui_secured_aliases)
        .merge(profile_routes)
        .fallback(unmatched_route)
}

/// Anything no route claims.
///
/// The answer stays a bare `404`, but it is logged: with the profile in the url
/// path, a root-absolute call from the ui (the one thing the document-relative
/// ui contract does not survive) or a mistyped profile segment is exactly the
/// failure worth seeing, and axum's silent default would hide it.
///
/// Requests *under* `/chat/…` never reach this - the ui catch-all claims them.
async fn unmatched_route(request: Request) -> StatusCode {
    warn!(
        "unmatched {} {} -> 404",
        request.method(),
        request.uri().path()
    );
    StatusCode::NOT_FOUND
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
    chat_ui_dispatch_for(Profile::default_profile(), state, path, request).await
}

async fn chat_ui_dispatch_for(
    profile: Profile,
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
            post_chat_completions_impl(state.config.clone(), ChatRoute::Chat, request).await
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

/// `/{profile}/api/v1/{*path}` - the openai-compatible surface, scoped to `profile`.
///
/// The stateless `/api/v1/…` routes spread these endpoints over separate routes and
/// apply `check_auth` as a layer; here one route carries all of them, so the same
/// openness is decided per request: the model list is public, everything else needs
/// the apikey.
async fn profile_api_dispatch(
    State(state): State<ChatUiState>,
    Path((profile_segment, api_path)): Path<(String, String)>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let Some(profile) =
        Profile::from_url_segment_enabled(&profile_segment, state.config.kv_cache_profile_count())
    else {
        // This wildcard route claims the path, so `unmatched_route` never runs for it and the
        // log is the only place the three 404 classes get told apart (D46): an unknown name, a
        // defined-but-disabled one (D28), and `default` - the chat profile, which has no url at
        // all because the chat route is the bare host (D43). The segment goes into the log and
        // never into the response, which stays a bare 404: nothing may leak whether a name is
        // real (D13), and `403` would claim a route that does not exist.
        warn!(
            "profile segment '{profile_segment}' does not route (unknown, disabled, or `default` \
             - the chat route is the bare host) -> 404"
        );
        return Err(StatusCode::NOT_FOUND);
    };

    match (request.method().clone(), api_path.as_str()) {
        (Method::GET, "models") => {
            let Query(query_map) = Query::<HashMap<String, String>>::try_from_uri(request.uri())
                .map_err(|_| StatusCode::BAD_REQUEST)?;
            get_models_impl(state.config.clone(), query_map).await
        }
        (Method::POST, "chat/completions") => {
            check_bearer(&state.security_config, request.headers())?;
            post_chat_completions_impl(state.config.clone(), ChatRoute::Api(profile), request).await
        }
        // embeddings are stateless (separate process, aliases only)
        (Method::POST, "embeddings") => {
            check_bearer(&state.security_config, request.headers())?;
            post_embeddings_impl(state.config.clone(), request).await
        }
        _ => {
            check_bearer(&state.security_config, request.headers())?;
            api_fallback_impl(state.config.clone(), Some(profile), api_path, request).await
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
    chat_ui_document_for(Profile::default_profile(), state, request).await
}

async fn chat_ui_document_for(
    profile: Profile,
    state: ChatUiState,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let cancel = request_cancel();
    if !state.config.skip_chatui_model_ensure() {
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
/// `register("./sw.js", {scope: "./"})`, i.e. at `/chat/sw.js` with scope
/// `/chat/` when re-presented by the gateway. That worker precaches the *document*
/// (`./`) plus the hashed bundle, and keeps serving them from cache. After a
/// llama.cpp rebuild the page would keep running the previous build (which then
/// talks to a newer backend) until the browser cache is cleared by hand.
///
/// The gateway therefore answers the sw.js url itself with an inert worker: it has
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
    if state.config.serve_chatui_pwa_service_worker() {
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
async fn root_service_worker(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    request: Request,
) -> Response<Body> {
    if application_config.serve_chatui_pwa_service_worker() {
        return match application_config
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

async fn get_models(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    Query(query_map): Query<HashMap<String, String>>,
) -> Result<Response<Body>, StatusCode> {
    get_models_impl(application_config, query_map).await
}

async fn get_models_impl(
    application_config: Arc<dyn ApplicationConfig>,
    query_map: HashMap<String, String>,
) -> Result<Response<Body>, StatusCode> {
    if let Some(val) = query_map.get("names-only")
        && val == "true"
    {
        Ok((
            StatusCode::OK,
            application_config.models_service().get_model_names(),
        )
            .into_response())
    } else {
        Ok((
            StatusCode::OK,
            Json::<&ModelList>::from(application_config.models_service().get_models().as_ref()),
        )
            .into_response())
    }
}

async fn post_completions(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    post_chat_completions_impl(application_config, ChatRoute::Chat, request).await
}

/// Which class of route a completion arrived on — they differ in *who* decides the model
/// (P5.2, D43/D44/D45). Kept as a type so a future route cannot silently pick the wrong half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatRoute {
    /// `/chat/…` and the bare `/api/v1/…`: the chat route. It owns the tracked chat model, honours
    /// `/model <alias>` and `/stop`, and rewrites `payload["model"]` with what it actually served.
    Chat,
    /// `/slot-n/api/v1/…`: an API route. `payload["model"]` is authoritative, `/model` is never
    /// scanned, and the tracked chat model is only ever *read* (as the model-less fallback).
    Api(Profile),
}

async fn post_chat_completions_impl(
    application_config: Arc<dyn ApplicationConfig>,
    route: ChatRoute,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    // the raw json body is forwarded (only minimally normalized), so llama.cpp
    // specific fields the ui sends survive; the request headers are carried over
    // too - `X-Conversation-Id` opts into upstream resumable streams and must not
    // be lost, and the uri `/model` & `/stop` commands keep working.
    let (client_headers, request_body) = read_request_head_and_body(request).await?;
    let cancel = request_cancel();

    // what the *client* claimed, read before normalization fills a default in. On the chat route the
    // value is ignored (D44); on an API route it is authoritative (a name that does not resolve is a
    // 503, never a silent fallback).
    let client_model = serde_json::from_str::<serde_json::Value>(&request_body)
        .ok()
        .and_then(|value| {
            value
                .get("model")
                .and_then(|model| model.as_str())
                .map(|model| model.trim().to_owned())
        })
        .filter(|model| !model.is_empty());

    // the running process no longer influences which model is served (D44) — normalization only
    // needs *an* alias to fill a missing field, and both branches overwrite it below
    let placeholder_alias = application_config
        .models_service()
        .get_default_languagemodel_alias();
    let mut payload = normalize_chat_completions_payload(&request_body, &placeholder_alias)?;

    trace!("request: {}", payload);

    // `/stop` is a chat-route command (D48): an API client must not stop the chat's model
    if route == ChatRoute::Chat && check_user_prompt_for_stop_llamacpp(&mut payload) {
        use async_openai::types::chat::{
            ChatChoiceStream, ChatCompletionStreamResponseDelta,
            CreateChatCompletionStreamResponse, FinishReason, Role,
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

        return Ok(Sse::new(stream).into_response());
    }

    // who decides the model: the chat route by `/model` + the tracked alias; an API route by the
    // payload alone. Neither consults the running process any more (D44). The profile whose KV
    // identity the request belongs to is the chat profile on the chat route (it has no url, D43) and
    // the slot profile on an API route — `ensure_*` resolves it from the variant.
    let served_model = match route {
        ChatRoute::Chat => {
            let command = take_chat_model_command(&mut payload);
            if let (Some(claimed), None) = (&client_model, chat_command_alias(&command)) {
                warn!(
                    "chat route ignores payload model '{claimed}' - the chat model is tracked; use `/model <alias>` or a /slot-n route to choose a model"
                );
            }
            // P5.4/D50: a **command-only** message is answered here, and `/model` with no argument
            // reads the state out — neither is forwarded as a prompt. `/model` alone must not cost a
            // model load (that is the whole point of a read handle, D47).
            if matches!(command, Some(ModelCommand::Readout)) {
                return Ok(local_chat_answer(
                    &payload,
                    &chat_state_readout(&application_config).await,
                ));
            }
            let alias = chat_command_alias(&command);
            let served = match application_config
                .models_service()
                .ensure_chat_model_is_served(alias.map(str::to_owned), &cancel)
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
                    &payload,
                    &chat_state_readout(&application_config).await,
                ));
            }
            // llama.cpp must see the truth, not what the client guessed
            if let Some(object) = payload.as_object_mut() {
                object.insert(
                    "model".to_owned(),
                    serde_json::Value::String(served.clone()),
                );
            }
            served
        }
        ChatRoute::Api(profile) => {
            let requested = match client_model.clone() {
                Some(requested) => requested,
                None => {
                    // absent means "give me what the chat is using" (D45) — read, never write
                    let chat_model = application_config
                        .models_service()
                        .current_chat_model()
                        .await;
                    info!(
                        "completion on /{}/api/v1 carries no model - using the chat model '{chat_model}'",
                        profile.url_name()
                    );
                    chat_model
                }
            };
            // P5.4/R5: an API request that names no model is *allowed* to inherit the chat model, but
            // when that inheritance also reloads a 90 GB model it is the expensive surprise nobody
            // asked for — say so at warn, naming both, so the log explains the five-minute pause.
            let before = application_config
                .models_service()
                .get_running_languagemodel_alias()
                .await;
            if let Err(error) = application_config
                .models_service()
                .ensure_api_model_is_served(profile, &requested, &cancel)
                .await
            {
                error!("error serving requested model '{requested}'");
                // D68: a refusal carries its reason, and that is what makes the `503` actionable
                return Ok(activation_error_response(error));
            }
            if client_model.is_none()
                && before
                    .as_deref()
                    .is_some_and(|running| running != requested)
            {
                warn!(
                    "a model-less /{}/api/v1 request inherited the chat model '{requested}' and switched the backend from '{}' - address the model explicitly to avoid that load",
                    profile.url_name(),
                    before.unwrap_or_else(|| "nothing".to_owned()),
                );
            }
            if let Some(object) = payload.as_object_mut() {
                object.insert(
                    "model".to_owned(),
                    serde_json::Value::String(requested.clone()),
                );
            }
            requested
        }
    };

    application_config
        .stable_diffusion_service()
        .abort_all()
        .await;

    // the agent's sampling/template values are applied to this request instead of being baked
    // into the process: switching them must not reload a 90 GB model.
    if let Some(request_defaults) = application_config
        .models_service()
        .get_request_defaults(&served_model)
        .await
    {
        apply_request_defaults(&mut payload, &request_defaults);
    }

    let payload = serde_json::to_string(&payload).map_err(|e| {
        error!("error serializing chat-completions payload: {e}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

    let streaming = payload_streams(&payload);
    let response = application_config
        .openai_chat_completions_service()
        .process_chat_completions_json(client_headers, payload)
        .await?;

    // D75: the backend reports its own `--alias` in a chat response (llama.cpp sets
    // `oaicompat_model = meta->model_name`), so naming an alias of the running configuration would
    // answer with the *other* name. Rewrite it to what the client asked for — non-streaming only:
    // the SSE body is proxied byte for byte on purpose (resumable streams, P4/D42), and a per-chunk
    // rewrite would break that invariant for a cosmetic field. See docs/unreviewed-areas.md §39.
    if streaming {
        return Ok(response);
    }
    Ok(rewrite_response_model(response, &served_model).await)
}

/// Is the (already serialized) chat payload a streaming request?
fn payload_streams(payload: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(payload)
        .ok()
        .and_then(|value| value.get("stream").and_then(|stream| stream.as_bool()))
        .unwrap_or(false)
}

/// Replace `model` in a non-streaming completion body with the alias actually requested, keeping
/// status and headers. Anything that is not a JSON object with a `model` field is returned untouched
/// (a proxy response, an error, a body type we do not own) — this must never change an answer, only
/// the name in it.
async fn rewrite_response_model(response: Response<Body>, served_model: &str) -> Response<Body> {
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, 64 * 1024 * 1024).await else {
        error!(
            "could not read the completion body to rewrite its model field - returning it as-is"
        );
        return Response::from_parts(parts, Body::empty());
    };
    let Ok(mut json) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    let Some(model) = json.get("model").and_then(|model| model.as_str()) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    if model == served_model {
        return Response::from_parts(parts, Body::from(bytes));
    }
    let Some(object) = json.as_object_mut() else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    object.insert(
        "model".to_owned(),
        serde_json::Value::String(served_model.to_owned()),
    );
    let body = match serde_json::to_vec(&json) {
        Ok(body) => body,
        Err(error) => {
            error!(
                "could not serialize the rewriten completion body ({error}) - returning it as-is"
            );
            bytes.to_vec()
        }
    };
    // the length changed: drop the upstream's framing headers so axum recomputes them
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    parts.headers.remove(axum::http::header::TRANSFER_ENCODING);
    Response::from_parts(parts, Body::from(body))
}

async fn post_embeddings(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    post_embeddings_impl(application_config, request).await
}

async fn post_embeddings_impl(
    application_config: Arc<dyn ApplicationConfig>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let (client_headers, request_body) = read_request_head_and_body(request).await?;
    let cancel = request_cancel();

    let default_model_alias = application_config
        .models_service()
        .get_default_embeddingmodel_alias();
    let payload = normalize_embeddings_payload(&request_body, &default_model_alias)?;

    let requested_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(default_model_alias.as_str())
        .to_string();

    if let Err(error) = application_config
        .models_service()
        .ensure_requested_embeddingmodel_is_served(&requested_model, &cancel)
        .await
    {
        error!("error serving requested embedding model '{requested_model}'");
        return Ok(activation_error_response(error));
    }

    let payload = serde_json::to_string(&payload).map_err(|e| {
        error!("error serializing embeddings payload: {e}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

    application_config
        .openai_embeddings_service()
        .process_embedding_json(client_headers, payload)
        .await
}

async fn api_fallback(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    Path(api_path): Path<String>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    api_fallback_impl(application_config, None, api_path, request).await
}

/// Forwards a path the gateway knows nothing about, under a `v1` root - the transparent
/// pass-through (`/props`, `/tools`, `/cors-proxy`, `/tokenize`, …) work by construction.
///
/// `profile` says which root the request came in on, so the line names the full url: the
/// profile dispatcher only carries the tail, and "unexpected POST to tokenize" is not the
/// thing an operator can act on (D46). A profile name from the table, never request text.
async fn api_fallback_impl(
    application_config: Arc<dyn ApplicationConfig>,
    profile: Option<Profile>,
    api_path: String,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    match profile {
        Some(profile) => warn!(
            "unexpected {}-request to /{}/api/v1/{api_path}",
            request.method(),
            profile.url_name()
        ),
        None => warn!(
            "unexpected {}-request to /api/v1/{api_path}",
            request.method()
        ),
    }

    application_config
        .openai_chat_completions_service()
        .forward_api_request(request)
        .await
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
enum ModelCommand {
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
fn take_chat_model_command(payload: &mut serde_json::Value) -> Option<ModelCommand> {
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

/// A failed activation, as the client should see it (D68). A **refusal** comes with the backend's own
/// reason — "it declares 82 GiB but its weights alone are 103" is actionable, a bare `503` is not —
/// while everything else (an unresolvable name, a re-target, a crash loop, a cancellation) stays a
/// plain `503` with nothing echoed, exactly as D13 requires.
fn activation_error_response(error: ActivationError) -> Response<Body> {
    match error {
        ActivationError::Refused(reason) => {
            let body = serde_json::json!({
                "error": {
                    "message": reason,
                    "type": "backend_refused",
                    "code": "model_refused",
                }
            });
            (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
        }
        ActivationError::Failed => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

/// `chat model: <tracked> · serving: <running alias or "nothing"> · profile: default · kv: <on|off>`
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
    format!("chat model: {chat_model} · serving: {serving} · profile: default · kv: {kv}")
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

#[cfg(test)]
mod route_pattern_tests {
    use axum::{
        Router,
        body::Body,
        http::{Request, StatusCode},
        routing::any,
    };
    use tower::ServiceExt;

    /// The chat-ui routing relies on specific pattern combinations. Axum panics
    /// at registration time on conflicting patterns, and the `/chat/` document
    /// must be matched by the catch-all wildcard - both are asserted here so a
    /// future refactor cannot silently break the ui routes.
    #[tokio::test]
    async fn chat_ui_patterns_are_valid_and_match_document() {
        let dummy = || async { StatusCode::OK };

        let router = Router::new()
            .route("/chat", any(dummy))
            .route("/chat/", any(dummy))
            .route("/chat/{*path}", any(dummy))
            .route("/v1/models", any(dummy))
            .route("/models", any(dummy))
            .route("/models/{*path}", any(dummy))
            .route("/tools", any(dummy))
            .route("/cors-proxy", any(dummy));

        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/chat/")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        for uri in [
            "/chat",
            "/chat/_app/immutable/bundle.x.js",
            "/chat/props?autoload=false",
            "/chat/v1/models",
            "/v1/models",
            "/models/load",
            "/tools",
            "/cors-proxy",
        ] {
            let response = router
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "unexpected status for {uri}"
            );
        }
    }
}

#[cfg(test)]
mod model_command_tests {
    use super::{ModelCommand, take_chat_model_command};

    fn chat_payload(last_user_text: &str) -> serde_json::Value {
        serde_json::json!({
            "messages": [
                { "role": "user", "content": last_user_text }
            ]
        })
    }

    fn text_of(payload: &serde_json::Value) -> String {
        payload["messages"][0]["content"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// P5.4/D50: `/model` with no argument is a **read** handle — it must never become a prompt
    /// (the model would answer the word "/model" and, until P5.4, charge a whole generation for it).
    #[test]
    fn a_bare_model_command_is_a_readout_and_leaves_no_prompt() {
        for text in ["/model", "/model ", "  /model  "] {
            let mut payload = chat_payload(text);
            assert_eq!(
                take_chat_model_command(&mut payload),
                Some(ModelCommand::Readout),
                "text: {text:?}"
            );
            assert_eq!(text_of(&payload), "", "text: {text:?}");
        }
    }

    /// A command-only switch is answered locally: no empty prompt is forwarded (D50).
    #[test]
    fn a_model_command_with_only_an_alias_is_a_switch_only() {
        let mut payload = chat_payload("/model qwen3.8-27b-thinking-ud-q4-k-xl-cq8");
        assert_eq!(
            take_chat_model_command(&mut payload),
            Some(ModelCommand::SetOnly(
                "qwen3.8-27b-thinking-ud-q4-k-xl-cq8".to_owned()
            ))
        );
        assert_eq!(text_of(&payload), "");
    }

    /// `/model X` followed by a real question keeps its text and is forwarded (unchanged).
    #[test]
    fn a_model_command_with_a_prompt_forwards_the_rest() {
        let mut payload = chat_payload("/model other-alias  switch please\nand then answer");
        assert_eq!(
            take_chat_model_command(&mut payload),
            Some(ModelCommand::SetAndAsk("other-alias".to_owned()))
        );
        assert_eq!(text_of(&payload), "switch please\nand then answer");
    }

    /// Only the *first word* is the command: `/modelx`, `/models/…`, `/model_x` and a `/model`
    /// deeper in the sentence are ordinary prompts. A false positive here would silently change
    /// the model (or, worse, report a readout instead of answering the user).
    #[test]
    fn words_that_merely_start_with_the_command_are_prompts() {
        for text in [
            "/modelx",
            "/models/load",
            "/model_x",
            "please /model other-alias",
            "what does /model do?",
        ] {
            let mut payload = chat_payload(text);
            assert_eq!(
                take_chat_model_command(&mut payload),
                None,
                "text: {text:?}"
            );
            assert_eq!(text_of(&payload), text, "text: {text:?}");
        }
    }

    /// The command is taken from the **last** user message only (the same rule `/stop` follows),
    /// and a multimodal content array is left alone — a documented limitation, not a fix.
    #[test]
    fn only_the_last_plain_text_user_message_is_scanned() {
        let mut payload = serde_json::json!({
            "messages": [
                { "role": "user", "content": "/model old-alias" },
                { "role": "assistant", "content": "ok" },
                { "role": "user", "content": "a real question" }
            ]
        });
        assert_eq!(take_chat_model_command(&mut payload), None);
        assert_eq!(payload["messages"][0]["content"], "/model old-alias");

        let mut multimodal = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "/model other-alias"}]
            }]
        });
        assert_eq!(take_chat_model_command(&mut multimodal), None);
    }
}

#[cfg(test)]
mod response_model_rewrite_tests {
    use super::{payload_streams, rewrite_response_model};
    use axum::{
        body::Body,
        http::{Response, StatusCode, header::CONTENT_LENGTH},
    };

    async fn body_of(response: Response<Body>) -> (StatusCode, String) {
        let (parts, body) = response.into_parts();
        let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap();
        (parts.status, String::from_utf8_lossy(&bytes).to_string())
    }

    /// D75: llama.cpp answers with its own `--alias`, so naming an alias of the running configuration
    /// would print the *other* name. The gateway rewrites it to what the client asked for.
    #[tokio::test]
    async fn the_answered_model_is_the_one_that_was_requested() {
        let upstream = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_LENGTH, "999")
            .body(Body::from(
                r#"{"id":"x","object":"chat.completion","model":"modelA","choices":[]}"#,
            ))
            .unwrap();
        let (status, body) =
            body_of(rewrite_response_model(upstream, "modelA-thinking").await).await;
        assert_eq!(status, StatusCode::OK);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(json["model"], "modelA-thinking");
        assert_eq!(json["id"], "x", "everything else is untouched");
    }

    /// Nothing to do: the same name. And a body that is not ours (an error, a proxy body) must come
    /// back byte-identical, not be re-serialized or dropped.
    #[tokio::test]
    async fn a_matching_or_foreign_body_is_returned_unchanged() {
        let same = Response::builder()
            .body(Body::from(r#"{"model":"modelA"}"#))
            .unwrap();
        let (_, body) = body_of(rewrite_response_model(same, "modelA").await).await;
        assert_eq!(body, r#"{"model":"modelA"}"#);

        let not_json = "mocked-backend";
        let foreign = Response::builder().body(Body::from(not_json)).unwrap();
        let (_, body) = body_of(rewrite_response_model(foreign, "modelA").await).await;
        assert_eq!(body, not_json);
    }

    #[test]
    fn streaming_is_recognised_from_the_serialised_payload() {
        assert!(payload_streams(r#"{"stream":true,"messages":[]}"#));
        assert!(!payload_streams(r#"{"messages":[]}"#));
        assert!(!payload_streams(r#"{"stream":false}"#));
        assert!(!payload_streams("not json"));
    }
}
