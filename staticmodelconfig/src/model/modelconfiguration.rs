//! **Legacy (v1) model configuration — read-only.**
//!
//! The flat layout (`alias`, `model-path`, `max-ctx-size`, `vocab-type`, `n-params`, …) that all
//! files used before the agent rework. It is kept so that a checkout with old files still loads;
//! `Profile` converts it in memory.
//!
//! Do not add fields here. Anything that changes a process belongs in `runtime`, anything that
//! changes one request belongs in `request-defaults`, and model metadata is derived from the
//! GGUF header.
//!
//! **The five constant knobs carry the same serde defaults as `RuntimeParams`** (`jinja`,
//! `flash-attn`, `batch-size`, `ubatch-size`, `cache-reuse`; P1.5). Without them a legacy file that
//! omits a key and a nested file that omits it produce *different* `RuntimeParams` — hence a
//! different `group_key`, a different argv and two processes for one configuration. They are read
//! from `profile` so the two readers cannot drift apart again.

use crate::{Error, Result};
use inference_backends::{ContextSize, LoadMode, OnOffAutoValue};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::profile::is_archived_path;

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "kebab-case")]
pub struct ModelConfiguration {
    pub alias: String,

    pub model_path: String,

    pub max_ctx_size: ContextSize,

    pub vocab_type: u8,
    pub n_vocab: u64,
    pub n_ctx_train: u64,
    pub n_embd: u64,
    pub n_params: u64,
    pub size: u64,
    pub capabilities: Vec<String>,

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
    pub n_gpu_layers: Option<i16>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "super::profile::default_flash_attn"
    )]
    pub flash_attn: Option<OnOffAutoValue>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub fit: Option<OnOffAutoValue>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "super::profile::default_batch_size"
    )]
    pub batch_size: Option<u16>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "super::profile::default_ubatch_size"
    )]
    pub ubatch_size: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_type_v: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_ram: Option<i16>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "super::profile::default_cache_reuse"
    )]
    pub cache_reuse: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub spec_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub spec_draft_n_max: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default = "Option::default")]
    pub cache_type_k: Option<String>,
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
        default = "super::profile::default_true"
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
    pub embeddings: bool,

    #[serde(
        skip_serializing_if = "std::ops::Not::not",
        default = "default_to_false"
    )]
    pub no_cache_prompt: bool,
}

fn default_to_false() -> bool {
    false
}

impl ModelConfiguration {
    pub fn load_from_json_file(file: &Path) -> Result<Self> {
        if is_archived_path(file) {
            return Err(Error::Archived(file.to_path_buf()));
        }
        if !file.is_file()
            || !file
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".json")
        {
            Err(Error::NotAJsonFile(file.to_path_buf()))
        } else {
            let data = std::fs::read(file).map_err(Error::IoError)?;
            let model_configuration =
                serde_json::from_slice::<ModelConfiguration>(&data).map_err(|e| {
                    Error::DeserializationError(format!(
                        "failed to deserialize a file as model_configuraton: {e}"
                    ))
                })?;
            Ok(model_configuration)
        }
    }

    pub fn load_from_json_files(dir: &Path) -> Result<(Vec<Self>, Vec<PathBuf>)> {
        let (mut model_configurations, mut json_files) = (Vec::new(), Vec::new());

        let mut read_dir = dir.read_dir().map_err(Error::IoError)?;

        while let Some(Ok(entry)) = read_dir.next() {
            if entry.path().is_file()
                && !is_archived_path(&entry.path())
                && entry
                    .file_name()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .ends_with(".json")
            {
                json_files.push(entry.path());

                model_configurations.push(ModelConfiguration::load_from_json_file(
                    entry.path().as_path(),
                )?);
            }
        }
        Ok((model_configurations, json_files))
    }
}
