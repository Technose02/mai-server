//! The plumbing every completion request shares, whoever the caller is.
//!
//! Deliberately **neutral**: nothing here knows about the chat route's tracked model, `/model`,
//! `/stop` or the answer's `model` rewrite (those are `chat_router`'s) and nothing here knows about
//! the API route's payload-authoritative model (that is `openairouter`'s). What is left is the part
//! that must stay identical for both: the cancellation signal, the error *shape* (`503` with a
//! refusal's reason, D68), the per-alias request defaults, forwarding, and the D75 `model` rewrite.

use crate::{
    application::model::{
        apply_request_defaults, normalize_chat_completions_payload, read_request_head_and_body,
    },
    domain::ports::{ActivationError, NeverCancelled, RequestCancel},
    model::ApplicationConfig,
};
use axum::{
    Json,
    body::Body,
    extract::Request,
    http::{HeaderMap, Response, StatusCode},
    response::IntoResponse,
};
use std::sync::Arc;
use tracing::{error, trace};

/// D40: the client-request cancellation signal for one HTTP request. axum 0.8.x exposes no
/// observable client cancellation (verified in the vendored source: `axum_core::body::Body`
/// has no `is_canceled` / `cx.is_cancelled()`, and the body stream is fully consumed before
/// the activation wait, so a dropped connection is not observable from the handler) — the
/// signal is the never-firing one, and the disconnect exit is wired at the port level and
/// exercised by the service's unit tests. A future axum version (or a raw-connection hook)
/// can supply the real signal without touching the domain (docs/unreviewed-areas.md §20h).
pub(crate) fn request_cancel() -> Arc<dyn RequestCancel> {
    Arc::new(NeverCancelled)
}

/// Is the (already serialized) chat payload a streaming request?
pub(crate) fn payload_streams(payload: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(payload)
        .ok()
        .and_then(|value| value.get("stream").and_then(|stream| stream.as_bool()))
        .unwrap_or(false)
}

/// Replace `model` in a non-streaming completion body with the alias actually requested, keeping
/// status and headers. Anything that is not a JSON object with a `model` field is returned untouched
/// (a proxy response, an error, a body type we do not own) — this must never change an answer, only
/// the name in it.
pub(crate) async fn rewrite_response_model(
    response: Response<Body>,
    served_model: &str,
) -> Response<Body> {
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

/// A failed activation, as the client should see it (D68). A **refusal** comes with the backend's own
/// reason — "it declares 82 GiB but its weights alone are 103" is actionable, a bare `503` is not —
/// while everything else (an unresolvable name, a re-target, a crash loop, a cancellation) stays a
/// plain `503` with nothing echoed, exactly as D13 requires.
pub(crate) fn activation_error_response(error: ActivationError) -> Response<Body> {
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

/// The head of every completion request, read once: the raw body (llama.cpp-specific fields the UI
/// sends must survive), the headers (`X-Conversation-Id` opts into upstream resumable streams), the
/// model the *client* claimed before normalization fills a default in, and the cancellation signal.
pub(crate) struct CompletionRequest {
    pub(crate) headers: HeaderMap,
    pub(crate) client_model: Option<String>,
    pub(crate) payload: serde_json::Value,
    pub(crate) cancel: Arc<dyn RequestCancel>,
}

impl CompletionRequest {
    pub(crate) async fn read(
        request: Request,
        application_config: &Arc<dyn ApplicationConfig>,
    ) -> Result<Self, StatusCode> {
        let (headers, request_body) = read_request_head_and_body(request).await?;
        let client_model = serde_json::from_str::<serde_json::Value>(&request_body)
            .ok()
            .and_then(|value| {
                value
                    .get("model")
                    .and_then(|model| model.as_str())
                    .map(|model| model.trim().to_owned())
            })
            .filter(|model| !model.is_empty());
        // the running process no longer influences which model is served (D44) - normalization only
        // needs *an* alias to fill a missing field, and both callers overwrite it below
        let placeholder_alias = application_config
            .models_service()
            .get_default_languagemodel_alias();
        let payload = normalize_chat_completions_payload(&request_body, &placeholder_alias)?;
        trace!("request: {payload}");
        Ok(Self {
            headers,
            client_model,
            payload,
            cancel: request_cancel(),
        })
    }
}

/// The tail both routes share once the model is decided: give the pool to a pending render, apply
/// the alias's request defaults, forward, and rewrite the answer's `model` for non-streaming bodies.
pub(crate) async fn forward_completion(
    application_config: &Arc<dyn ApplicationConfig>,
    headers: HeaderMap,
    mut payload: serde_json::Value,
    served_model: &str,
) -> Result<Response<Body>, StatusCode> {
    application_config
        .stable_diffusion_service()
        .abort_all()
        .await;

    // the profile's sampling/template values are applied to this request instead of being baked
    // into the process: switching them must not reload a 90 GB model.
    if let Some(request_defaults) = application_config
        .models_service()
        .get_request_defaults(served_model)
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
        .process_chat_completions_json(headers, payload)
        .await?;

    // D75: the backend reports its own `--alias` in a chat response (llama.cpp sets
    // `oaicompat_model = meta->model_name`), so naming an alias of the running configuration would
    // answer with the *other* name. Rewrite it to what the client asked for - non-streaming only:
    // the SSE body is proxied byte for byte on purpose (resumable streams, P4/D42), and a per-chunk
    // rewrite would break that invariant for a cosmetic field. See docs/unreviewed-areas.md §39.
    if streaming {
        return Ok(response);
    }
    Ok(rewrite_response_model(response, served_model).await)
}
