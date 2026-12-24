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
    body::{Body, Bytes},
    extract::Request,
    http::{HeaderMap, HeaderValue, Response, StatusCode, header::CONTENT_TYPE},
    response::IntoResponse,
};
use std::{future::Future, sync::Arc, time::Duration};
use tracing::{error, trace};

const JSON_KEEPALIVE_WS: &[u8] = b" ";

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

/// Run one completion `work` future, optionally behind an early `200 OK` JSON response that emits
/// whitespace heartbeats until `work` produces the real answer. Only non-streaming requests are
/// wrapped; streaming already has its SSE keepalive, and `None` keeps the historical status shape.
pub(crate) async fn respond_with_keepalive<F>(
    keepalive_interval: Option<Duration>,
    streaming: bool,
    work: F,
) -> Result<Response<Body>, StatusCode>
where
    F: Future<Output = Result<Response<Body>, StatusCode>> + Send + 'static,
{
    if let Some(interval) = keepalive_interval
        && !streaming
    {
        return Ok(json_keepalive_response(work, interval));
    }
    work.await
}

/// Commit a `200 OK`, `Content-Type: application/json`, chunked response immediately and let a
/// background task run `work`. JSON allows leading whitespace, so a byte-per-interval heartbeat is
/// invisible to any JSON parser and keeps proxies/NATs from dropping an otherwise silent connection
/// during model load, prefill or a long generation. The task is aborted if the response body is
/// dropped (client disconnect), so no orphaned generation keeps the single LLM slot busy.
fn json_keepalive_response<F>(work: F, idle_interval: Duration) -> Response<Body>
where
    F: Future<Output = Result<Response<Body>, StatusCode>> + Send + 'static,
{
    let (result_tx, result_rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(async move {
        let outcome: Result<Bytes, Bytes> = match work.await {
            Ok(response) => {
                let (parts, body) = response.into_parts();
                match axum::body::to_bytes(body, 64 * 1024 * 1024).await {
                    Ok(bytes) if parts.status.is_success() => Ok(bytes),
                    Ok(bytes) if !bytes.is_empty() => Err(bytes),
                    Ok(_) => Err(json_error_bytes(
                        format!("backend returned {}", parts.status),
                        parts.status.as_u16(),
                    )),
                    Err(error) => Err(json_error_bytes(
                        format!("could not read backend response body: {error}"),
                        StatusCode::BAD_GATEWAY.as_u16(),
                    )),
                }
            }
            Err(status) => Err(json_error_bytes(
                format!("backend returned {status}"),
                status.as_u16(),
            )),
        };
        let _ = result_tx.send(outcome);
    });

    let body = Body::from_stream(json_keepalive_stream(result_rx, handle, idle_interval));
    let mut response = Response::new(body);
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn json_error_bytes(message: String, code: u16) -> Bytes {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "backend_error",
            "code": code,
        }
    });
    Bytes::from(serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec()))
}

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

fn json_keepalive_stream(
    result_rx: tokio::sync::oneshot::Receiver<Result<Bytes, Bytes>>,
    handle: tokio::task::JoinHandle<()>,
    idle_interval: Duration,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> {
    let mut result_rx = result_rx;
    let abort_on_drop = AbortOnDrop(Some(handle));
    let mut interval = tokio::time::interval(idle_interval);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    async_stream::stream! {
        let _abort_on_drop = abort_on_drop;
        // an interval's first tick is immediate; consume it so heartbeats only follow real idle time
        interval.tick().await;

        loop {
            tokio::select! {
                _ = interval.tick() => {
                    yield Ok(Bytes::from_static(JSON_KEEPALIVE_WS));
                }
                result = &mut result_rx => {
                    match result {
                        Ok(Ok(bytes)) => yield Ok(bytes),
                        Ok(Err(bytes)) => yield Ok(bytes),
                        Err(_) => yield Err(std::io::Error::other(
                            "completion task ended without a result"
                        )),
                    }
                    break;
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn completion_ok(body: &'static str) -> Response<Body> {
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn nonstream_json_keepalive_commits_early_and_emits_whitespace_until_the_answer() {
        let response = json_keepalive_response(
            async {
                tokio::time::sleep(Duration::from_millis(80)).await;
                Ok(completion_ok(r#"{"model":"mock","choices":[]}"#))
            },
            Duration::from_millis(20),
        );
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        assert!(
            bytes.starts_with(b" "),
            "expected at least one whitespace heartbeat before the answer: {:?}",
            String::from_utf8_lossy(&bytes)
        );
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["model"], "mock");
    }

    #[tokio::test]
    async fn nonstream_json_keepalive_carries_an_inband_error_body() {
        let response = json_keepalive_response(
            async {
                Ok(activation_error_response(ActivationError::Refused(
                    "not enough memory".to_owned(),
                )))
            },
            Duration::from_secs(10),
        );
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["type"], "backend_refused");
        assert_eq!(json["error"]["message"], "not enough memory");
    }

    #[tokio::test]
    async fn nonstream_json_keepalive_does_not_commit_early_when_streaming_or_disabled() {
        let streaming = respond_with_keepalive(Some(Duration::from_secs(10)), true, async {
            Ok::<_, StatusCode>(completion_ok(r#"{"ok":true}"#))
        })
        .await
        .unwrap();
        assert_eq!(streaming.status(), StatusCode::OK);

        let disabled = respond_with_keepalive(None, false, async {
            Err::<Response<Body>, _>(StatusCode::SERVICE_UNAVAILABLE)
        })
        .await;
        assert_eq!(disabled.unwrap_err(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn dropping_the_early_response_aborts_the_completion_task() {
        struct FlagOnDrop(Arc<AtomicBool>);
        impl Drop for FlagOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let flag = dropped.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let response = json_keepalive_response(
            async move {
                let _guard = FlagOnDrop(flag);
                let _ = started_tx.send(());
                std::future::pending::<Result<Response<Body>, StatusCode>>().await
            },
            Duration::from_secs(10),
        );
        started_rx.await.unwrap();
        drop(response);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(dropped.load(Ordering::SeqCst));
    }
}
