//! The API surface: the part of this server that is *not* the chat.
//!
//! `/{profile}/api/v1/…` and the bare `/api/v1/…` routes (minus the chat completion route, which
//! lives in [`crate::application::chat_router`]): the payload's `model` is authoritative (D44/D45),
//! `/model` and `/stop` are never interpreted, and the answer is not rewritten for the client's
//! benefit. This module is the one that must survive the chat surface's removal, so nothing here may
//! start depending on `chat_router`.

use crate::{
    application::{
        completions::{
            CompletionRequest, activation_error_response, forward_completion, request_cancel,
            respond_with_keepalive,
        },
        middleware::{check_auth, check_bearer},
        model::{normalize_embeddings_payload, read_request_head_and_body},
    },
    domain::slot::Slot,
    model::{ApplicationConfig, SecurityConfig},
};
use axum::{
    Json,
    body::Body,
    extract::{Path, Query, Request, State},
    http::{Method, Response, StatusCode},
    response::IntoResponse,
    routing::{Router, any, get, post},
};
use staticmodelconfig::ModelList;
use std::{collections::HashMap, sync::Arc};
use tracing::{error, info, warn};

/// state shared by the per-profile api routes
#[derive(Clone)]
pub(crate) struct SlotDispatchState {
    pub(crate) config: Arc<dyn ApplicationConfig>,
    pub(crate) security_config: Arc<dyn SecurityConfig>,
}

pub fn create_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
) -> Router {
    // --- openai-compatible api -------------------------------------------------
    //   paths and openness of these routes must not change: the api is the
    //   primary product of this server
    let api_open = Router::new()
        .route("/api/v1/models", get(get_models))
        .with_state(config.clone());

    let api_secured = Router::new()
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

    // --- the api routes (per-profile) ------------------------------------------
    //   a profile is a persisted KV-cache identity taken from the url path. It
    //   never decides which model is served (that stays alias-driven, see
    //   docs/kv-cache-profiles.md §3), so these routes run the *same* pipeline as
    //   the stateless ones and only pass the profile along.
    //
    //   The profile is one ordinary path segment, not a nested router per profile:
    //   the handler resolves it with `Slot::from_url_segment_enabled`, so an
    //   unknown name is a plain 404 and no request content can reach a path or a
    //   message.
    let profile_routes = Router::new()
        .route("/{profile}/api/v1/{*path}", any(profile_api_dispatch))
        .with_state(SlotDispatchState {
            config,
            security_config,
        });

    Router::new()
        .merge(api_open)
        .merge(api_secured)
        .merge(profile_routes)
        .fallback(unmatched_route)
}

/// Anything no route claims.
///
/// The answer stays a bare `404`, but it is logged: with the profile in the url
/// path, a root-absolute call from the ui (the one thing the document-relative
/// ui contract does not survive) or a mistyped slot segment is exactly the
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

/// `/{profile}/api/v1/{*path}` - the openai-compatible surface, scoped to `profile`.
///
/// The stateless `/api/v1/…` routes spread these endpoints over separate routes and
/// apply `check_auth` as a layer; here one route carries all of them, so the same
/// openness is decided per request: the model list is public, everything else needs
/// the apikey.
async fn profile_api_dispatch(
    State(state): State<SlotDispatchState>,
    Path((slot_segment, api_path)): Path<(String, String)>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let Some(profile) = Slot::from_url_segment_routable(&slot_segment) else {
        // This wildcard route claims the path, so `unmatched_route` never runs for it and the
        // log is the only place the three 404 classes get told apart (D46): an unknown name, a
        // defined-but-disabled one (D28), and `default` - the chat profile, which has no url at
        // all because the chat route is the bare host (D43). The segment goes into the log and
        // never into the response, which stays a bare 404: nothing may leak whether a name is
        // real (D13), and `403` would claim a route that does not exist.
        warn!(
            "slot segment '{slot_segment}' does not route (unknown, or `default` - the chat \
             route is the bare host) -> 404"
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
            api_completions(state.config.clone(), profile, request).await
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

/// A `/slot-n/api/v1/chat/completions` request: the payload's `model` is authoritative here, and a
/// missing one inherits the chat model *read-only* (D45).
async fn api_completions(
    application_config: Arc<dyn ApplicationConfig>,
    profile: Slot,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let request = CompletionRequest::read(request, &application_config).await?;
    let requested = match request.client_model.clone() {
        Some(requested) => requested,
        None => {
            // absent means "give me what the chat is using" (D45) - read, never write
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
    let streaming = request
        .payload
        .get("stream")
        .and_then(|stream| stream.as_bool())
        .unwrap_or(false);
    let keepalive_interval = application_config.nonstream_json_keepalive_interval();
    respond_with_keepalive(
        keepalive_interval,
        streaming,
        serve_api_completion(application_config, profile, requested, request),
    )
    .await
}

async fn serve_api_completion(
    application_config: Arc<dyn ApplicationConfig>,
    profile: Slot,
    requested: String,
    mut request: CompletionRequest,
) -> Result<Response<Body>, StatusCode> {
    // P5.4/R5: an API request that names no model is *allowed* to inherit the chat model, but
    // when that inheritance also reloads a 90 GB model it is the expensive surprise nobody
    // asked for - say so at warn, naming both, so the log explains the five-minute pause.
    let before = application_config
        .models_service()
        .get_running_languagemodel_alias()
        .await;
    if let Err(error) = application_config
        .models_service()
        .ensure_api_model_is_served(profile, &requested, &request.cancel)
        .await
    {
        error!("error serving requested model '{requested}'");
        // D68: a refusal carries its reason, and that is what makes the `503` actionable
        return Ok(activation_error_response(error));
    }
    if request.client_model.is_none()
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
    if let Some(object) = request.payload.as_object_mut() {
        object.insert(
            "model".to_owned(),
            serde_json::Value::String(requested.clone()),
        );
    }

    forward_completion(
        &application_config,
        request.headers,
        request.payload,
        &requested,
    )
    .await
}

pub(crate) async fn get_models(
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

pub(crate) async fn post_embeddings(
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
    profile: Option<Slot>,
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
    use crate::application::chat_router::{ModelCommand, take_chat_model_command};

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
    use crate::application::completions::{payload_streams, rewrite_response_model};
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
