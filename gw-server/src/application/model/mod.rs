use axum::{
    extract::Request,
    http::{HeaderMap, StatusCode},
};
use base64::prelude::{BASE64_STANDARD, Engine};
use http_body_util::BodyExt;
use inference_backends::{
    ContextSize, LlamaCppConfigArgs, LlamaCppRequestDefaults, LlamaCppRunConfig, LoadMode,
    OnOffAutoValue,
    stablediffusioncpp::{RefImageArgs, SamplingMethod, Scheduler},
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::PathBuf, sync::Arc};
use tracing::error;

const DEFAULT_PARALLEL: u8 = 1;

// Structs here are wrappers for the models from inference backends but enriched with Serialization/Deserialization capabilities

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum LlamaCppProcessStateResponse {
    Stopped,
    Running(LlamaCppRunConfigDto),
    Starting(LlamaCppRunConfigDto),
    Stopping,
}

impl From<inference_backends::LlamaCppProcessState> for LlamaCppProcessStateResponse {
    fn from(value: inference_backends::LlamaCppProcessState) -> Self {
        match value {
            managed_process::ProcessState::Running(run_config) => {
                LlamaCppProcessStateResponse::Running(run_config.into())
            }
            managed_process::ProcessState::Starting(run_config) => {
                LlamaCppProcessStateResponse::Starting(run_config.into())
            }
            managed_process::ProcessState::Stopped => LlamaCppProcessStateResponse::Stopped,
            managed_process::ProcessState::Stopping(_, None) => {
                LlamaCppProcessStateResponse::Stopping
            }
            managed_process::ProcessState::Stopping(_, Some(run_config)) => {
                LlamaCppProcessStateResponse::Starting(run_config.into())
            }
        }
    }
}

fn default_to_false() -> bool {
    false
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "kebab-case")]
pub struct LlamaCppRunConfigDto {
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub env: HashMap<String, String>,

    pub alias: String,

    pub model_path: String,

    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub model_draft: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub lora_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub lora_scale: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub prio: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub threads: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub threads_batch: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub parallel: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub n_gpu_layers: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ctx_size: Option<ContextSize>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub flash_attn: Option<OnOffAutoValue>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub fit: Option<OnOffAutoValue>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub batch_size: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ubatch_size: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_type_v: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_type_k: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_ram: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_reuse: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub spec_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub spec_draft_n_max: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub memory_gib: Option<u32>,
    #[serde(default)]
    pub cpu_moe: bool,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub moe_cache_mib: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub moe_cache_cpu_share: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub tensor_overrides: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub temp: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub top_k: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub load_mode: Option<LoadMode>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub reasoning_effort: Option<String>,

    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub jinja: bool,
    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub no_warmup: bool,
    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub no_context_shift: bool,
    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub no_cont_batching: bool,

    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub chat_template_kwargs: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub reasoning: Option<OnOffAutoValue>,

    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub reasoning_budget: Option<i16>,

    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub no_cache_prompt: bool,

    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub embeddings: bool,
}

impl LlamaCppRunConfigDto {
    pub fn map_into_domain(self, api_key: Option<impl Into<String>>) -> LlamaCppRunConfig {
        LlamaCppRunConfig {
            env_handle: Arc::new(self.env),
            parallel: self.parallel.unwrap_or(DEFAULT_PARALLEL),
            threads: self.threads.unwrap_or(-1),
            threads_batch: self.threads_batch.unwrap_or(-1),
            args_handle: Arc::new(LlamaCppConfigArgs {
                alias: self.alias.clone(),
                executable: None,
                env: Default::default(),
                api_key: api_key.map(Into::<String>::into),
                memory_gib: self.memory_gib,
                cpu_moe: self.cpu_moe,
                moe_cache_mib: self.moe_cache_mib,
                moe_cache_cpu_share: self.moe_cache_cpu_share,
                tensor_overrides: self.tensor_overrides.clone(),
                batch_size: self.batch_size,
                cache_type_k: self.cache_type_k.clone(),
                cache_type_v: self.cache_type_v.clone(),
                ctx_size: self.ctx_size,
                model_path: self.model_path.clone(),
                mmproj_path: self.mmproj_path.clone(),
                model_draft: self.model_draft.clone(),
                lora_path: self.lora_path.clone(),
                lora_scale: self.lora_scale,
                prio: self.prio,
                min_p: self.min_p,
                n_gpu_layers: self.n_gpu_layers,
                jinja: self.jinja,
                load_mode: self.load_mode,
                no_warmup: self.no_warmup,
                flash_attn: self.flash_attn.clone(),
                fit: self.fit.clone(),
                ubatch_size: self.ubatch_size,
                no_cont_batching: self.no_cont_batching,
                no_context_shift: self.no_context_shift,
                cache_ram: self.cache_ram,
                cache_reuse: self.cache_reuse,
                spec_type: self.spec_type,
                spec_draft_n_max: self.spec_draft_n_max,
                temp: self.temp,
                repeat_penalty: self.repeat_penalty,
                presence_penalty: self.presence_penalty,
                seed: self.seed,
                top_k: self.top_k,
                top_p: self.top_p,
                chat_template_kwargs: self.chat_template_kwargs.clone(),
                reasoning: self.reasoning.clone(),
                reasoning_budget: self.reasoning_budget,
                no_cache_prompt: self.no_cache_prompt,
                embeddings: self.embeddings,
                reasoning_effort: self.reasoning_effort.clone(),
            }),
        }
    }
}

impl From<LlamaCppRunConfig> for LlamaCppRunConfigDto {
    fn from(value: LlamaCppRunConfig) -> Self {
        LlamaCppRunConfigDto {
            env: (*value.env_handle).clone(),
            parallel: Some(value.parallel),
            alias: value.args_handle.alias.clone(),
            batch_size: value.args_handle.batch_size,
            model_path: value.args_handle.model_path.clone(),
            mmproj_path: value.args_handle.mmproj_path.clone(),
            model_draft: value.args_handle.model_draft.clone(),
            lora_path: value.args_handle.lora_path.clone(),
            lora_scale: value.args_handle.lora_scale,
            prio: value.args_handle.prio,
            min_p: value.args_handle.min_p,
            threads: Some(value.threads),
            threads_batch: Some(value.threads_batch),
            n_gpu_layers: value.args_handle.n_gpu_layers,
            jinja: value.args_handle.jinja,
            ctx_size: value.args_handle.ctx_size,
            cache_type_k: value.args_handle.cache_type_k.clone(),
            cache_type_v: value.args_handle.cache_type_v.clone(),
            cache_ram: value.args_handle.cache_ram,
            cache_reuse: value.args_handle.cache_reuse,
            spec_type: value.args_handle.spec_type.clone(),
            spec_draft_n_max: value.args_handle.spec_draft_n_max,
            memory_gib: value.args_handle.memory_gib,
            cpu_moe: value.args_handle.cpu_moe,
            moe_cache_mib: value.args_handle.moe_cache_mib,
            moe_cache_cpu_share: value.args_handle.moe_cache_cpu_share,
            tensor_overrides: value.args_handle.tensor_overrides.clone(),
            load_mode: value.args_handle.load_mode,
            no_warmup: value.args_handle.no_warmup,
            flash_attn: value.args_handle.flash_attn.clone(),
            fit: value.args_handle.fit.clone(),
            ubatch_size: value.args_handle.ubatch_size,
            no_context_shift: value.args_handle.no_context_shift,
            no_cont_batching: value.args_handle.no_cont_batching,
            temp: value.args_handle.temp,
            repeat_penalty: value.args_handle.repeat_penalty,
            presence_penalty: value.args_handle.presence_penalty,
            seed: value.args_handle.seed,
            top_k: value.args_handle.top_k,
            top_p: value.args_handle.top_p,
            chat_template_kwargs: value.args_handle.chat_template_kwargs.clone(),
            reasoning: value.args_handle.reasoning.clone(),
            reasoning_budget: value.args_handle.reasoning_budget,
            no_cache_prompt: value.args_handle.no_cache_prompt,
            embeddings: value.args_handle.embeddings,
            reasoning_effort: value.args_handle.reasoning_effort.clone(),
        }
    }
}

/// headers and utf8 body of an incoming request.
///
/// The body is handed to the backend as json text: no typed round-trip, so
/// llama.cpp-only fields (`samplers`, `dry_*`, `backend_sampling`, `custom`, ...)
/// survive untouched instead of being silently dropped.
pub async fn read_request_head_and_body(
    request: Request,
) -> Result<(HeaderMap, String), StatusCode> {
    let (parts, body) = request.into_parts();
    let request_body = body
        .into_data_stream()
        .collect()
        .await
        .map_err(|e| {
            error!("error reading request-body as bytes: {e}");
            StatusCode::BAD_REQUEST
        })?
        .to_bytes();

    Ok((
        parts.headers,
        String::from_utf8_lossy(&request_body).into_owned(),
    ))
}

/// parses a json payload, mapping malformed input to 422 (the status the typed
/// path returned before, so clients keep seeing the same contract).
fn parse_json_payload(request_body: &str) -> Result<serde_json::Value, StatusCode> {
    serde_json::from_str::<serde_json::Value>(request_body.trim_ascii()).map_err(|e| {
        error!("error deserializing payload (expected json object): {e}");
        StatusCode::UNPROCESSABLE_ENTITY
    })
}

/// normalizes a chat-completions payload without re-typing it.
///
/// Only two things are touched:
/// - the openai sentinel `max_tokens: -1` (means "no limit" for some clients,
///   but is not a valid openai value) is dropped
/// - a missing/empty `model` is filled with the currently served alias, because
///   llama.cpp needs one to pick the model
///
pub fn normalize_chat_completions_payload(
    request_body: &str,
    default_model_alias: &str,
) -> Result<serde_json::Value, StatusCode> {
    let mut payload = parse_json_payload(request_body)?;

    if payload.get("max_tokens").and_then(|v| v.as_i64()) == Some(-1)
        && let Some(object) = payload.as_object_mut()
    {
        object.remove("max_tokens");
    }

    let has_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .is_some_and(|model| !model.trim().is_empty());
    if !has_model && let Some(object) = payload.as_object_mut() {
        object.insert(
            "model".to_string(),
            serde_json::Value::String(default_model_alias.to_string()),
        );
    }

    Ok(payload)
}

/// Applies an profile's request defaults to a chat payload, without overriding anything the
/// client sent. This is what keeps sampling and chat-template switches out of the process
/// identity: they never restart a backend, they only change the body of this one request.
pub fn apply_request_defaults(payload: &mut serde_json::Value, defaults: &LlamaCppRequestDefaults) {
    let Some(object) = payload.as_object_mut() else {
        return;
    };

    let mut insert_if_absent = |key: &str, value: serde_json::Value| {
        if !object.contains_key(key) {
            object.insert(key.to_string(), value);
        }
    };

    if let Some(temp) = defaults.temp {
        insert_if_absent("temperature", serde_json::json!(temp));
    }
    if let Some(top_k) = defaults.top_k {
        insert_if_absent("top_k", serde_json::json!(top_k));
    }
    if let Some(top_p) = defaults.top_p {
        insert_if_absent("top_p", serde_json::json!(top_p));
    }
    if let Some(min_p) = defaults.min_p {
        insert_if_absent("min_p", serde_json::json!(min_p));
    }
    if let Some(repeat_penalty) = defaults.repeat_penalty {
        insert_if_absent("repeat_penalty", serde_json::json!(repeat_penalty));
    }
    if let Some(presence_penalty) = defaults.presence_penalty {
        insert_if_absent("presence_penalty", serde_json::json!(presence_penalty));
    }
    if let Some(seed) = defaults.seed {
        insert_if_absent("seed", serde_json::json!(seed));
    }
    if let Some(reasoning_effort) = &defaults.reasoning_effort {
        insert_if_absent("reasoning_effort", serde_json::json!(reasoning_effort));
    }
    if let Some(kwargs) = &defaults.chat_template_kwargs {
        match serde_json::from_str::<serde_json::Value>(kwargs) {
            Ok(mut value) => {
                // Per-key merge, mirroring llama.cpp's own merge of request kwargs over its
                // defaults: the client's keys win, the profile's fill the rest. Replacing the
                // whole object would drop the profile's other keys for this request only, which
                // re-renders the conversation and breaks the KV prefix (KV-LOSS-FINDINGS C2).
                // A client value that is not an object is left alone.
                match object
                    .get_mut("chat_template_kwargs")
                    .and_then(serde_json::Value::as_object_mut)
                {
                    Some(client) => {
                        for (key, v) in value.as_object_mut().expect("parsed object") {
                            client.entry(key.clone()).or_insert(v.clone());
                        }
                    }
                    None => {
                        // (the `insert_if_absent` closure above still uniquely borrows
                        // `object`, so the insert is inlined here)
                        if !object.contains_key("chat_template_kwargs") {
                            object.insert("chat_template_kwargs".to_owned(), value);
                        }
                    }
                }
            }
            Err(error) => {
                error!("ignoring chat-template-kwargs '{kwargs}': not valid json ({error})")
            }
        }
    }
}

/// normalizes an embeddings payload (model injection only).
pub fn normalize_embeddings_payload(
    request_body: &str,
    default_model_alias: &str,
) -> Result<serde_json::Value, StatusCode> {
    let mut payload = parse_json_payload(request_body)?;

    let has_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .is_some_and(|model| !model.trim().is_empty());
    if !has_model && let Some(object) = payload.as_object_mut() {
        object.insert(
            "model".to_string(),
            serde_json::Value::String(default_model_alias.to_string()),
        );
    }

    Ok(payload)
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "kebab-case")]
pub struct StableDiffusionPromptDto {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cfg_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub guidance: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub init_png: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_1: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_2: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_3: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_4: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_5: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_6: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_7: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_8: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_9: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub ref_png_10: Option<String>,
}

impl StableDiffusionPromptDto {
    pub fn with_init_png_data(mut self, init_png_data: Vec<u8>) -> Self {
        self.init_png = Some(BASE64_STANDARD.encode(init_png_data));
        self
    }

    pub fn with_ref_png_1_data(mut self, ref_png_1_data: Vec<u8>) -> Self {
        self.ref_png_1 = Some(BASE64_STANDARD.encode(ref_png_1_data));
        self
    }

    pub fn with_ref_png_2_data(mut self, ref_png_2_data: Vec<u8>) -> Self {
        self.ref_png_2 = Some(BASE64_STANDARD.encode(ref_png_2_data));
        self
    }

    pub fn with_ref_png_3_data(mut self, ref_png_3_data: Vec<u8>) -> Self {
        self.ref_png_3 = Some(BASE64_STANDARD.encode(ref_png_3_data));
        self
    }

    pub fn with_ref_png_4_data(mut self, ref_png_4_data: Vec<u8>) -> Self {
        self.ref_png_4 = Some(BASE64_STANDARD.encode(ref_png_4_data));
        self
    }

    pub fn with_ref_png_5_data(mut self, ref_png_5_data: Vec<u8>) -> Self {
        self.ref_png_5 = Some(BASE64_STANDARD.encode(ref_png_5_data));
        self
    }

    pub fn with_ref_png_6_data(mut self, ref_png_6_data: Vec<u8>) -> Self {
        self.ref_png_6 = Some(BASE64_STANDARD.encode(ref_png_6_data));
        self
    }

    pub fn with_ref_png_7_data(mut self, ref_png_7_data: Vec<u8>) -> Self {
        self.ref_png_7 = Some(BASE64_STANDARD.encode(ref_png_7_data));
        self
    }

    pub fn with_ref_png_8_data(mut self, ref_png_8_data: Vec<u8>) -> Self {
        self.ref_png_8 = Some(BASE64_STANDARD.encode(ref_png_8_data));
        self
    }

    pub fn with_ref_png_9_data(mut self, ref_png_9_data: Vec<u8>) -> Self {
        self.ref_png_9 = Some(BASE64_STANDARD.encode(ref_png_9_data));
        self
    }

    pub fn with_ref_png_10_data(mut self, ref_png_10_data: Vec<u8>) -> Self {
        self.ref_png_10 = Some(BASE64_STANDARD.encode(ref_png_10_data));
        self
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub enum StableDiffusionSse {
    GenerationStarted,
    Progress {
        step: usize,
        nsteps: usize,
    },
    StdOutLine {
        text: String,
    },
    StdErrLine {
        text: String,
    },
    Error {
        message: String,
    },
    GenerationFinished {
        b64_encoded_image: String,
        prompt: String,
        width: usize,
        height: usize,
        cfg_scale: f32,
        guidance: f32,
        seed: u32,
        steps: usize,
        scheduler: Scheduler,
        sampling_method: SamplingMethod,
        ref_image_args: Option<RefImageArgs>,
        init_png: Box<Option<Vec<u8>>>,
        ref_png_1: Box<Option<Vec<u8>>>,
        ref_png_2: Box<Option<Vec<u8>>>,
        ref_png_3: Box<Option<Vec<u8>>>,
        ref_png_4: Box<Option<Vec<u8>>>,
        ref_png_5: Box<Option<Vec<u8>>>,
        ref_png_6: Box<Option<Vec<u8>>>,
        ref_png_7: Box<Option<Vec<u8>>>,
        ref_png_8: Box<Option<Vec<u8>>>,
        ref_png_9: Box<Option<Vec<u8>>>,
        ref_png_10: Box<Option<Vec<u8>>>,
        lora_models: Box<HashMap<PathBuf, f32>>,
    },
    Killed,
}

#[cfg(test)]
mod payload_normalisation_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn missing_model_is_filled_with_the_served_alias() {
        let payload = normalize_chat_completions_payload(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            "served-alias",
        )
        .unwrap();
        assert_eq!(payload["model"], json!("served-alias"));
        // the rest of the body is untouched
        assert_eq!(payload["messages"][0]["content"], json!("hi"));
    }

    #[test]
    fn an_explicit_model_wins() {
        let payload = normalize_chat_completions_payload(
            r#"{"model":"explicit","messages":[]}"#,
            "served-alias",
        )
        .unwrap();
        assert_eq!(payload["model"], json!("explicit"));
    }

    #[test]
    fn the_max_tokens_sentinel_is_dropped_but_real_values_survive() {
        let sentinel = normalize_chat_completions_payload(
            r#"{"model":"m","max_tokens":-1,"messages":[]}"#,
            "served-alias",
        )
        .unwrap();
        assert!(sentinel.get("max_tokens").is_none());

        let real = normalize_chat_completions_payload(
            r#"{"model":"m","max_tokens":512,"messages":[]}"#,
            "served-alias",
        )
        .unwrap();
        assert_eq!(real["max_tokens"], json!(512));
    }

    #[test]
    fn unknown_and_upstream_only_fields_survive_verbatim() {
        let payload = normalize_chat_completions_payload(
            r#"{"model":"m","messages":[],"samplers":["top_k"],"dry_multiplier":0.8,
                "backend_sampling":true,"custom":{"n_cmpl":2},"nested":{"deep":[1,2,3]}}"#,
            "served-alias",
        )
        .unwrap();
        assert_eq!(payload["samplers"], json!(["top_k"]));
        assert_eq!(payload["dry_multiplier"], json!(0.8));
        assert_eq!(payload["backend_sampling"], json!(true));
        assert_eq!(payload["custom"]["n_cmpl"], json!(2));
        assert_eq!(payload["nested"]["deep"], json!([1, 2, 3]));
    }

    #[test]
    fn malformed_json_is_rejected_with_422() {
        assert_eq!(
            normalize_chat_completions_payload("not json", "served-alias").unwrap_err(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            normalize_embeddings_payload("{[", "served-alias").unwrap_err(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }

    #[test]
    fn embeddings_payload_gets_a_model_too() {
        let payload = normalize_embeddings_payload(r#"{"input":"hello"}"#, "bge-m3").unwrap();
        assert_eq!(payload["model"], json!("bge-m3"));
        assert_eq!(payload["input"], json!("hello"));
    }

    #[test]
    fn request_defaults_fill_the_payload_but_never_override_the_client() {
        let mut payload = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.1
        });
        let defaults = LlamaCppRequestDefaults {
            temp: Some(0.9),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.0),
            repeat_penalty: None,
            presence_penalty: Some(1.5),
            seed: Some(42),
            chat_template_kwargs: Some(r#"{"enable_thinking":false}"#.into()),
            reasoning_effort: Some("none".into()),
        };

        apply_request_defaults(&mut payload, &defaults);

        // the client's own value wins
        assert_eq!(payload["temperature"], json!(0.1));
        // everything else is filled in
        assert_eq!(payload["top_k"], json!(20));
        assert_eq!(payload["presence_penalty"], json!(1.5));
        assert_eq!(payload["seed"], json!(42));
        assert_eq!(
            payload["chat_template_kwargs"]["enable_thinking"],
            json!(false)
        );
        assert_eq!(payload["reasoning_effort"], json!("none"));
        // nothing else is touched
        assert_eq!(payload["messages"][0]["content"], json!("hi"));
    }

    #[test]
    fn chat_template_kwargs_merge_per_key_over_the_agents() {
        let mut payload = json!({
            "messages": [],
            "chat_template_kwargs": { "enable_thinking": true }
        });
        let defaults = LlamaCppRequestDefaults {
            chat_template_kwargs: Some(
                r#"{"enable_thinking":false,"preserve_thinking":"true"}"#.into(),
            ),
            ..Default::default()
        };

        apply_request_defaults(&mut payload, &defaults);

        // the client's key wins
        assert_eq!(
            payload["chat_template_kwargs"]["enable_thinking"],
            json!(true)
        );
        // the profile's other key survives this request (no alternating renderings, C2)
        assert_eq!(
            payload["chat_template_kwargs"]["preserve_thinking"],
            json!("true")
        );
    }

    #[test]
    fn a_non_object_client_chat_template_kwargs_is_left_alone() {
        let mut payload = json!({ "messages": [], "chat_template_kwargs": null });
        let defaults = LlamaCppRequestDefaults {
            chat_template_kwargs: Some(r#"{"enable_thinking":true}"#.into()),
            ..Default::default()
        };

        apply_request_defaults(&mut payload, &defaults);

        assert_eq!(payload["chat_template_kwargs"], json!(null));
    }

    #[test]
    fn invalid_chat_template_kwargs_are_ignored() {
        let mut payload = json!({"messages": []});
        let defaults = LlamaCppRequestDefaults {
            chat_template_kwargs: Some("not json".into()),
            ..Default::default()
        };

        apply_request_defaults(&mut payload, &defaults);

        assert!(payload.get("chat_template_kwargs").is_none());
    }
}
