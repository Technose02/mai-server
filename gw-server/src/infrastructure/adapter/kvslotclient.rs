//! The **slot client**: a minimal HTTP client for llama.cpp's slot endpoints (design §16,
//! phase 2.5). Phase 3 uses it to save and restore a profile's KV blob through the spawned
//! LLM backend: as of 3.2c `DefaultModelsService::save_kv` / `restore_kv` are built on it
//! (still unwired into the request path — that is 3.2d). The client itself is unit-tested
//! against a local stub server.
//!
//! # Wire shape (verified against the installed source)
//!
//! Checked in `/data0/inference/llama.cpp` at `184f65360` (`tools/server/server-context.cpp`),
//! the build the production gateway spawns:
//!
//! * `GET /slots` → a JSON **array** of slots. Each entry carries `id`, `n_ctx`,
//!   `is_processing` and — once a task exists — `n_prompt_tokens` (the field the design calls
//!   "n_past"), `n_prompt_tokens_processed` and `n_prompt_tokens_cache`.
//! * `POST /slots/{id_slot}?action=save|restore` — `id_slot` is a **path** parameter and
//!   `action` a query parameter (the design's `POST /slots?id_slot=0` shorthand is not the
//!   wire). The body is `{"filename": "<stem>__<key>.slot"}` and is required; upstream validates
//!   it with `fs_validate_filename` (no path separators, ≤ 255 chars — our names from
//!   `slot_file_name` pass).
//! * Save answers `{id_slot, filename, n_saved, n_written, timings.save_ms}`, restore
//!   `{id_slot, filename, n_restored, n_read, timings.restore_ms}`.
//! * Errors: `501` when the backend was started without `--slot-save-path`, `400` for a bad
//!   slot id / filename / a failed restore, `500` for server faults.
//!
//! The backend is spawned with `--api-key`, so every request carries the gateway's key as
//! `Authorization: Bearer …`. There is **no wall-clock timeout** on any of these calls (D20):
//! a 16 GiB save can take minutes, and killing it mid-write is exactly what the manifest-first
//! protocol of phase 3 is built to absorb — not a client-side deadline.

use crate::model::SecurityConfig;
use http_body_util::BodyExt;
use hyper_util::{
    client::legacy::{Client as LegacyClient, connect::HttpConnector},
    rt::TokioExecutor,
};
use serde_json::Value;
use std::{sync::Arc, time::Duration};
use tracing::{trace, warn};

/// The slot endpoints this client speaks (design §16, phase 2.5).
///
/// Not `Clone` and no `Send + Sync` ceremony on purpose: phase 3 will hold exactly one of
/// these, next to the LLM controller it talks to.
pub struct KvSlotClient {
    client: LegacyClient<HttpConnector, axum::body::Body>,
    base_url: String,
    security_config: Arc<dyn SecurityConfig>,
}

impl KvSlotClient {
    pub fn create_adapter(port: u16, security_config: Arc<dyn SecurityConfig>) -> Arc<Self> {
        // llama-server (cpp-httplib) closes idle keep-alive connections after 5 s
        // (`Keep-Alive: timeout=5`); expire ours earlier, exactly like
        // `LocalLlamaCppClientAdapter` does, so a request never races an upstream close.
        let client = LegacyClient::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(3))
            .build(HttpConnector::new());
        Arc::new(Self {
            client,
            base_url: format!("http://localhost:{port}"),
            security_config,
        })
    }

    /// `GET /slots` — the slot table as reported by the backend.
    pub async fn get_slots(&self) -> Result<Vec<SlotInfo>, KvSlotClientError> {
        let body = self
            .request(axum::http::Method::GET, "/slots", Some(Value::Null))
            .await?;
        let slots: Vec<SlotInfo> = match serde_json::from_str(&body) {
            Ok(slots) => slots,
            Err(error) => {
                return Err(KvSlotClientError::BadResponse {
                    path: "/slots".to_owned(),
                    detail: error.to_string(),
                });
            }
        };
        Ok(slots)
    }

    /// `POST /slots/{id_slot}?action=save` with `{"filename": …}` — asks the backend to write
    /// the slot's KV state to the save directory. No timeout (D20).
    pub async fn save(
        &self,
        id_slot: i64,
        filename: &str,
    ) -> Result<SlotActionResult, KvSlotClientError> {
        self.action("save", id_slot, filename).await
    }

    /// `POST /slots/{id_slot}?action=restore` with `{"filename": …}` — asks the backend to load
    /// the blob back into the slot. No timeout (D20).
    pub async fn restore(
        &self,
        id_slot: i64,
        filename: &str,
    ) -> Result<SlotActionResult, KvSlotClientError> {
        self.action("restore", id_slot, filename).await
    }

    async fn action(
        &self,
        action: &str,
        id_slot: i64,
        filename: &str,
    ) -> Result<SlotActionResult, KvSlotClientError> {
        let path = format!("/slots/{id_slot}?action={action}");
        let body = self
            .request(
                axum::http::Method::POST,
                &path,
                Some(serde_json::json!({ "filename": filename })),
            )
            .await?;
        let value: Value = match serde_json::from_str(&body) {
            Ok(value) => value,
            Err(error) => {
                return Err(KvSlotClientError::BadResponse {
                    path: path.clone(),
                    detail: error.to_string(),
                });
            }
        };
        let id_slot = value
            .get("id_slot")
            .and_then(Value::as_i64)
            .unwrap_or(id_slot);
        let filename = value
            .get("filename")
            .and_then(Value::as_str)
            .unwrap_or(filename)
            .to_owned();
        // save: n_saved / n_written · restore: n_restored / n_read — one field pair either way
        let n_tokens = value
            .get("n_saved")
            .or_else(|| value.get("n_restored"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let n_bytes = value
            .get("n_written")
            .or_else(|| value.get("n_read"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Ok(SlotActionResult {
            id_slot,
            filename,
            n_tokens,
            n_bytes,
        })
    }

    /// One request to the backend: the gateway's api key is injected (the backend was spawned
    /// with `--api-key`), the body sent verbatim. A non-2xx becomes
    /// [`KvSlotClientError::Http`] with the upstream body; a transport failure becomes
    /// [`KvSlotClientError::Transport`].
    async fn request(
        &self,
        method: axum::http::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<String, KvSlotClientError> {
        let uri = format!("{}{}", self.base_url, path);
        let mut request = axum::http::Request::builder()
            .method(method)
            .uri(uri.clone())
            .header(axum::http::header::HOST, "localhost")
            .header(
                axum::http::header::CONTENT_TYPE,
                axum::http::header::HeaderValue::from_static("application/json"),
            )
            .body(axum::body::Body::from(
                body.map(|b| b.to_string()).unwrap_or_default(),
            ))
            .map_err(|error| KvSlotClientError::Transport(error.to_string()))?;

        if let Some(api_key) = self.security_config.get_apikey() {
            request.headers_mut().insert(
                axum::http::header::AUTHORIZATION,
                axum::http::HeaderValue::from_str(&format!("Bearer {api_key}"))
                    .map_err(|error| KvSlotClientError::Transport(error.to_string()))?,
            );
        }

        trace!("kvslotclient {uri}");
        let response = self
            .client
            .request(request)
            .await
            .map_err(|error| KvSlotClientError::Transport(error.to_string()))?;
        let status = response.status().as_u16();
        let bytes = response
            .into_body()
            .collect()
            .await
            .map_err(|error| KvSlotClientError::Transport(error.to_string()))?
            .to_bytes();
        let body = String::from_utf8_lossy(&bytes).into_owned();

        if !(200..300).contains(&status) {
            warn!("kvslotclient {uri} -> {status}: {body}");
            return Err(KvSlotClientError::Http { status, body });
        }
        Ok(body)
    }
}

/// One entry of `GET /slots`, reduced to what phase 3 needs: the slot id, whether it is busy,
/// and the number of tokens its prompt currently holds (0 before the first task).
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct SlotInfo {
    pub id: i64,
    #[serde(default)]
    pub is_processing: bool,
    /// `n_prompt_tokens` in the upstream payload; absent before the first task
    #[serde(default)]
    pub n_prompt_tokens: u64,
}

/// The upstream answer to a save/restore, field-pair collapsed (n_saved/n_restored,
/// n_written/n_read).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotActionResult {
    pub id_slot: i64,
    pub filename: String,
    pub n_tokens: u64,
    pub n_bytes: u64,
}

/// Failure of one slot request.
#[derive(Debug)]
pub enum KvSlotClientError {
    /// the backend did not answer at all (connection refused, reset)
    Transport(String),
    /// the backend answered with a non-2xx status
    Http { status: u16, body: String },
    /// a 2xx answer that did not parse
    BadResponse { path: String, detail: String },
}

impl std::fmt::Display for KvSlotClientError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            KvSlotClientError::Transport(detail) => {
                write!(formatter, "kvslotclient transport failure: {detail}")
            }
            KvSlotClientError::Http { status, body } => {
                write!(formatter, "kvslotclient http {status}: {body}")
            }
            KvSlotClientError::BadResponse { path, detail } => {
                write!(formatter, "kvslotclient bad response from {path}: {detail}")
            }
        }
    }
}

impl std::error::Error for KvSlotClientError {}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::Full;
    use hyper::{
        Request, Response,
        body::{Bytes, Incoming},
        server::conn::http1,
        service,
    };
    use hyper_util::rt::TokioIo;
    use std::borrow::Cow;
    use std::sync::{Arc, Mutex};

    struct TestSecurityConfig;
    impl SecurityConfig for TestSecurityConfig {
        fn get_apikey(&self) -> Option<Cow<'_, str>> {
            Some(Cow::Borrowed("test-key"))
        }
    }

    struct Captured {
        method: String,
        uri: String,
        auth: Option<String>,
        body: String,
    }

    /// A stub of the llama-server slot endpoints on a random localhost port: it records
    /// every request and answers with the canned upstream payloads (the shapes measured in
    /// `tools/server/server-context.cpp` at 184f65360).
    async fn start_stub() -> (u16, Arc<Mutex<Vec<Captured>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let captured: Arc<Mutex<Vec<Captured>>> = Arc::new(Mutex::new(Vec::new()));
        let server_captured = captured.clone();

        tokio::spawn(async move {
            let captured = server_captured;
            loop {
                let Ok((tcp, _)) = listener.accept().await else {
                    break;
                };
                let captured = captured.clone();
                tokio::spawn(async move {
                    let service = service::service_fn(move |req: Request<Incoming>| {
                        let captured = captured.clone();
                        async move {
                            let method = req.method().to_string();
                            let path = req.uri().path().to_owned();
                            let query = req.uri().query().unwrap_or_default().to_owned();
                            let auth = req
                                .headers()
                                .get(axum::http::header::AUTHORIZATION)
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned);
                            let body = req.into_body().collect().await.unwrap().to_bytes();
                            captured.lock().unwrap().push(Captured {
                                method: method.clone(),
                                uri: if query.is_empty() {
                                    path.clone()
                                } else {
                                    format!("{path}?{query}")
                                },
                                auth,
                                body: String::from_utf8_lossy(&body).into_owned(),
                            });

                            let (status, payload) = match (method.as_str(), path.as_str()) {
                                ("GET", "/slots") => (
                                    200,
                                    r#"[{"id": 0, "n_ctx": 8192, "is_processing": false, "n_prompt_tokens": 42}]"#,
                                ),
                                ("POST", "/slots/0") if query.contains("action=save") => (
                                    200,
                                    r#"{"id_slot": 0, "filename": "p0__0000000000000000.slot", "n_saved": 42, "n_written": 1234, "timings": {"save_ms": 5.0}}"#,
                                ),
                                ("POST", "/slots/0") if query.contains("action=restore") => (
                                    200,
                                    r#"{"id_slot": 0, "filename": "p0__0000000000000000.slot", "n_restored": 42, "n_read": 1234, "timings": {"restore_ms": 7.0}}"#,
                                ),
                                _ => (
                                    501,
                                    r#"{"code": 501, "message": "This server does not support slots action. Start it with `--slot-save-path`", "type": "not_supported_error"}"#,
                                ),
                            };
                            let mut res = Response::new(Full::new(Bytes::from(payload)));
                            *res.status_mut() = axum::http::StatusCode::try_from(status).unwrap();
                            res.headers_mut().insert(
                                axum::http::header::CONTENT_TYPE,
                                axum::http::HeaderValue::from_static("application/json"),
                            );
                            Ok::<Response<Full<Bytes>>, std::convert::Infallible>(res)
                        }
                    });
                    let tcp = TokioIo::new(tcp);
                    let _ = http1::Builder::new().serve_connection(tcp, service).await;
                });
            }
        });

        (port, captured)
    }

    fn client(port: u16) -> Arc<KvSlotClient> {
        KvSlotClient::create_adapter(port, Arc::new(TestSecurityConfig))
    }

    #[tokio::test]
    async fn get_slots_parses_the_slot_table_and_sends_the_key() {
        let (port, captured) = start_stub().await;
        let client = client(port);

        let slots = client.get_slots().await.unwrap();
        assert_eq!(
            slots,
            vec![SlotInfo {
                id: 0,
                is_processing: false,
                n_prompt_tokens: 42,
            }]
        );

        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "GET");
        assert_eq!(captured[0].uri, "/slots");
        assert_eq!(captured[0].auth.as_deref(), Some("Bearer test-key"));
    }

    #[tokio::test]
    async fn save_posts_the_filename_to_the_id_slot_path_with_action_save() {
        let (port, captured) = start_stub().await;
        let client = client(port);

        let result = client.save(0, "p0__0000000000000000.slot").await.unwrap();
        assert_eq!(
            result,
            SlotActionResult {
                id_slot: 0,
                filename: "p0__0000000000000000.slot".to_owned(),
                n_tokens: 42,
                n_bytes: 1234,
            }
        );

        let captured = captured.lock().unwrap();
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].uri, "/slots/0?action=save");
        assert_eq!(
            captured[0].body,
            r#"{"filename":"p0__0000000000000000.slot"}"#
        );
        assert_eq!(captured[0].auth.as_deref(), Some("Bearer test-key"));
    }

    #[tokio::test]
    async fn restore_posts_the_filename_to_the_id_slot_path_with_action_restore() {
        let (port, captured) = start_stub().await;
        let client = client(port);

        let result = client
            .restore(0, "p0__0000000000000000.slot")
            .await
            .unwrap();
        assert_eq!(result.n_tokens, 42);
        assert_eq!(result.n_bytes, 1234);

        let captured = captured.lock().unwrap();
        assert_eq!(captured[0].uri, "/slots/0?action=restore");
        assert_eq!(
            captured[0].body,
            r#"{"filename":"p0__0000000000000000.slot"}"#
        );
    }

    #[tokio::test]
    async fn a_501_from_the_backend_becomes_an_http_error_with_the_status() {
        let (port, _captured) = start_stub().await;
        let client = client(port);

        // slot 1 is not served by the stub → 501, the upstream "no --slot-save-path" shape
        let error = client
            .save(1, "p0__0000000000000000.slot")
            .await
            .unwrap_err();
        match error {
            KvSlotClientError::Http { status, .. } => assert_eq!(status, 501),
            other => panic!("expected Http {{ status: 501 }}, got {other:?}"),
        }
    }
}
