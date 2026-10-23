use crate::llamacpp::LoadMode;
use serde::{Deserialize, Serialize, de::Visitor};
use std::{collections::HashMap, sync::Arc};
use tokio::process::Command;

/// Prompt-cache pool in host RAM when a model configuration does not set one.
/// llama.cpp's own default is 8192 MiB, which is a hidden 8 GiB on a machine that has
/// ~12 GiB available while a 90 GB model is resident.
const DEFAULT_CACHE_RAM_MIB: i16 = 4096;

#[derive(Debug, Clone, PartialEq)]
pub struct LlamaCppRunConfig {
    pub env_handle: Arc<HashMap<String, String>>,
    pub args_handle: Arc<LlamaCppConfigArgs>,
    pub parallel: u8,
    pub threads: i8,
    pub threads_batch: i8,
}

impl LlamaCppRunConfig {
    pub fn apply_args(&self, cmd: &mut Command) {
        self.args_handle.apply(cmd);
        cmd.arg("--parallel");
        cmd.arg(self.parallel.to_string());
        cmd.arg("--threads");
        cmd.arg(self.threads.to_string());
        cmd.arg("--threads-batch");
        cmd.arg(self.threads_batch.to_string());
    }

    pub fn apply_env(&self, cmd: &mut Command) {
        for (key, val) in self.env_handle.iter() {
            cmd.env(key, val);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ContextSize {
    Custom(u64),
    T8192,
    T16384,
    T32768,
    T65536,
    T131072,
    T262144,
}

impl AsRef<u64> for ContextSize {
    fn as_ref(&self) -> &u64 {
        match self {
            ContextSize::Custom(c) => c,
            ContextSize::T8192 => &8192,
            ContextSize::T16384 => &16384,
            ContextSize::T32768 => &32768,
            ContextSize::T65536 => &65536,
            ContextSize::T131072 => &131072,
            ContextSize::T262144 => &262144,
        }
    }
}
impl From<&ContextSize> for u64 {
    fn from(value: &ContextSize) -> Self {
        value.as_ref().to_owned()
    }
}

impl From<u64> for ContextSize {
    fn from(value: u64) -> Self {
        match value {
            8192 => Self::T8192,
            16384 => Self::T16384,
            32768 => Self::T32768,
            65536 => Self::T65536,
            131072 => Self::T131072,
            other => Self::Custom(other),
        }
    }
}

impl PartialEq for ContextSize {
    fn eq(&self, other: &Self) -> bool {
        Into::<u64>::into(self) == Into::<u64>::into(other)
    }
}

impl PartialOrd for ContextSize {
    fn ge(&self, other: &Self) -> bool {
        Into::<u64>::into(self) >= Into::<u64>::into(other)
    }
    fn gt(&self, other: &Self) -> bool {
        Into::<u64>::into(self) > Into::<u64>::into(other)
    }
    fn le(&self, other: &Self) -> bool {
        Into::<u64>::into(self) <= Into::<u64>::into(other)
    }
    fn lt(&self, other: &Self) -> bool {
        Into::<u64>::into(self) < Into::<u64>::into(other)
    }
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self.gt(other) {
            Some(std::cmp::Ordering::Greater)
        } else if self.lt(other) {
            Some(std::cmp::Ordering::Less)
        } else {
            Some(std::cmp::Ordering::Equal)
        }
    }
}

//#[derive(Debug, Clone)]
//pub enum OnOffValue {
//    On,
//    Off,
//    Other(String),
//}

#[derive(Debug, Clone)]
pub enum OnOffAutoValue {
    On,
    Off,
    Auto,
    Other(String),
}

impl<'a, 's> From<&'a OnOffAutoValue> for &'s str
where
    'a: 's,
{
    fn from(value: &'a OnOffAutoValue) -> Self {
        match value {
            OnOffAutoValue::Off => "off",
            OnOffAutoValue::On => "on",
            OnOffAutoValue::Auto => "auto",
            OnOffAutoValue::Other(s) => s,
        }
    }
}

impl From<OnOffAutoValue> for String {
    fn from(value: OnOffAutoValue) -> Self {
        match value {
            OnOffAutoValue::Off => "off".into(),
            OnOffAutoValue::On => "on".into(),
            OnOffAutoValue::Auto => "auto".into(),
            OnOffAutoValue::Other(s) => s,
        }
    }
}

impl From<String> for OnOffAutoValue {
    fn from(value: String) -> Self {
        match value.to_lowercase().as_str() {
            "on" => OnOffAutoValue::On,
            "off" => OnOffAutoValue::Off,
            "auto" => OnOffAutoValue::Auto,
            _ => OnOffAutoValue::Other(value),
        }
    }
}

impl PartialEq for OnOffAutoValue {
    fn eq(&self, other: &Self) -> bool {
        match self {
            OnOffAutoValue::On => matches!(other, OnOffAutoValue::On),
            OnOffAutoValue::Off => matches!(other, OnOffAutoValue::Off),
            OnOffAutoValue::Auto => matches!(other, OnOffAutoValue::Auto),
            OnOffAutoValue::Other(s) => {
                if let OnOffAutoValue::Other(other_s) = other
                    && other_s == s
                {
                    true
                } else {
                    false
                }
            }
        }
    }
}

struct OnOffAutoValueVisitor;

impl<'de> Visitor<'de> for OnOffAutoValueVisitor {
    type Value = OnOffAutoValue;

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Into::<OnOffAutoValue>::into(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Into::<OnOffAutoValue>::into(String::from(v)))
    }

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("expected any String")
    }
}

impl<'de> Deserialize<'de> for OnOffAutoValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_string(OnOffAutoValueVisitor)
    }
}

impl Serialize for OnOffAutoValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.into())
    }
}

struct ContextSizeVisitor;
impl<'de> Visitor<'de> for ContextSizeVisitor {
    type Value = ContextSize;
    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("expected a u64")
    }
    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Into::<ContextSize>::into(v))
    }
}

impl<'de> Deserialize<'de> for ContextSize {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_u64(ContextSizeVisitor)
    }
}

impl Serialize for ContextSize {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_u64(self.into())
    }
}

#[derive(Debug, Clone)]
pub struct LlamaCppConfigArgs {
    pub alias: String,
    pub api_key: Option<String>,

    pub model_path: String,

    pub mmproj_path: Option<String>,
    pub model_draft: Option<String>,

    pub prio: Option<u8>,
    pub n_gpu_layers: Option<i16>,
    pub jinja: bool,
    pub ctx_size: Option<ContextSize>,
    pub load_mode: Option<LoadMode>,
    pub no_warmup: bool,
    pub flash_attn: Option<OnOffAutoValue>,
    pub fit: Option<OnOffAutoValue>,
    pub batch_size: Option<u16>,
    pub ubatch_size: Option<u16>,
    pub cache_type_v: Option<String>,
    pub cache_type_k: Option<String>,
    pub cache_ram: Option<i16>,
    pub cache_reuse: Option<i16>,
    pub spec_type: Option<String>,
    pub spec_draft_n_max: Option<u8>,
    pub no_context_shift: bool,
    pub no_cont_batching: bool,
    pub min_p: Option<f32>,
    pub temp: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub top_k: Option<u16>,
    pub top_p: Option<f32>,
    pub chat_template_kwargs: Option<String>,
    pub reasoning: Option<OnOffAutoValue>,
    pub reasoning_budget: Option<i16>,
    pub embeddings: bool,
    pub no_cache_prompt: bool,
    pub reasoning_effort: Option<String>,
}

/// Values that belong to an agent but are applied to the *request payload*, never to the
/// process. Changing one of these must not restart anything.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlamaCppRequestDefaults {
    pub temp: Option<f32>,
    pub top_k: Option<u16>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub chat_template_kwargs: Option<String>,
    pub reasoning_effort: Option<String>,
}

impl LlamaCppConfigArgs {
    /// The process identity: everything that has to be decided when `llama-server` is spawned.
    ///
    /// Deliberately excludes `alias`, `api_key` and everything the gateway can apply per request
    /// (see [`LlamaCppConfigArgs::request_defaults`]). Two configurations with the same group key
    /// are served by the same process, so switching between them costs no reload.
    pub fn group_key(&self) -> String {
        use std::fmt::Write as _;

        let mut key = String::new();
        let _ = write!(
            key,
            "model={}|mmproj={:?}|draft={:?}|prio={:?}|ngl={:?}|ctx={:?}|load={:?}|fa={:?}\
             |fit={:?}|b={:?}|ub={:?}|ctk={:?}|ctv={:?}|cram={:?}|creuse={:?}|spec={:?}\
             |specmax={:?}|jinja={}|warmup={}|shift={}|contb={}|embd={}|prompt={}\
             |reasoning={:?}|budget={:?}",
            self.model_path,
            self.mmproj_path,
            self.model_draft,
            self.prio,
            self.n_gpu_layers,
            self.ctx_size,
            self.load_mode,
            self.flash_attn,
            self.fit,
            self.batch_size,
            self.ubatch_size,
            self.cache_type_k,
            self.cache_type_v,
            self.cache_ram,
            self.cache_reuse,
            self.spec_type,
            self.spec_draft_n_max,
            self.jinja,
            self.no_warmup,
            self.no_context_shift,
            self.no_cont_batching,
            self.embeddings,
            self.no_cache_prompt,
            self.reasoning,
            self.reasoning_budget,
        );
        key
    }

    /// The subset that the gateway injects into the request body. `reasoning` and
    /// `reasoning_budget` are *not* here: llama.cpp only accepts them as process flags, so they
    /// stay part of the group key.
    pub fn request_defaults(&self) -> LlamaCppRequestDefaults {
        LlamaCppRequestDefaults {
            temp: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            chat_template_kwargs: self.chat_template_kwargs.clone(),
            reasoning_effort: self.reasoning_effort.clone(),
        }
    }
}

impl PartialEq for LlamaCppConfigArgs {
    fn eq(&self, other: &Self) -> bool {
        self.group_key() == other.group_key()
    }
}

impl LlamaCppConfigArgs {
    fn apply(&self, cmd: &mut Command) {
        cmd.arg("--alias");
        cmd.arg(&self.alias);

        cmd.arg("--model");
        //cmd.arg(self.model_path.to_string_lossy().as_ref());
        cmd.arg(self.model_path.as_str());

        if let Some(api_key) = &self.api_key {
            cmd.arg("--api-key");
            cmd.arg(api_key);
        }

        if let Some(mmproj_path) = &self.mmproj_path {
            cmd.arg("--mmproj");
            //cmd.arg(mmproj_path.to_string_lossy().as_ref());
            cmd.arg(mmproj_path.as_str());
        }

        if let Some(model_draft) = &self.model_draft {
            cmd.arg("--model-draft");
            //cmd.arg(mmproj_path.to_string_lossy().as_ref());
            cmd.arg(model_draft.as_str());
        }

        if let Some(prio) = self.prio {
            cmd.arg("--prio");
            cmd.arg(prio.to_string());
        }

        if let Some(n_gpu_layers) = self.n_gpu_layers {
            cmd.arg("--n-gpu-layers");
            cmd.arg(n_gpu_layers.to_string());
        }

        // Load mode: only when the agent asks for one, otherwise llama.cpp's default (`auto`).
        // On an integrated GPU `auto` resolves to "read into buffers" (both backends report
        // `mmap_support = false`), so `mmap` has to be requested explicitly.
        //
        // `mlock` is the safe choice for a model whose weights are a large fraction of RAM: with
        // `mmap` the ROCm path stalls inside `load_tensors` while copying a 93.7 GB mapping into
        // device buffers (>120 s without progress, machine not out of memory), whereas `mlock`
        // loads the same model in ~73 s. `mmap` remains available per agent, but see
        // docs/unreviewed-areas.md before using it on a very large model.
        if let Some(load_mode) = self.load_mode {
            cmd.arg("--load-mode");
            cmd.arg(load_mode.as_ref());
        }

        if self.jinja {
            cmd.arg("--jinja");
        }

        if self.no_warmup {
            cmd.arg("--no-warmup");
        }

        if self.embeddings {
            cmd.arg("--embeddings");
        }

        if self.no_cache_prompt {
            cmd.arg("--no-cache-prompt");
        }

        if let Some(ctx_size) = self.ctx_size {
            cmd.arg("--ctx-size");
            cmd.arg(Into::<u64>::into(&ctx_size).to_string());
        }

        if let Some(flash_attn) = &self.flash_attn {
            cmd.arg("--flash-attn");
            cmd.arg(Into::<String>::into(flash_attn.clone()));
        }

        // `--fit` is inert as soon as n_gpu_layers is set (common/fit.cpp aborts), so state that
        // explicitly instead of relying on a default that upstream may change.
        match (&self.fit, self.n_gpu_layers) {
            (Some(fit), _) => {
                cmd.arg("--fit");
                cmd.arg(Into::<String>::into(fit.clone()));
            }
            (None, Some(_)) => {
                cmd.arg("--fit");
                cmd.arg("off");
            }
            (None, None) => {}
        }

        if let Some(batch_size) = self.batch_size {
            cmd.arg("--batch-size");
            cmd.arg(batch_size.to_string());
        }

        if let Some(ubatch_size) = self.ubatch_size {
            cmd.arg("--ubatch-size");
            cmd.arg(ubatch_size.to_string());
        }

        if let Some(cache_type_v) = &self.cache_type_v {
            cmd.arg("--cache-type-v");
            cmd.arg(cache_type_v);
        }

        if let Some(cache_type_k) = &self.cache_type_k {
            cmd.arg("--cache-type-k");
            cmd.arg(cache_type_k);
        }

        cmd.arg("--cache-ram");
        cmd.arg(self.cache_ram.unwrap_or(DEFAULT_CACHE_RAM_MIB).to_string());

        if let Some(cache_reuse) = &self.cache_reuse {
            cmd.arg("--cache-reuse");
            cmd.arg(cache_reuse.to_string());
        }

        if let Some(spec_type) = &self.spec_type {
            cmd.arg("--spec-type");
            cmd.arg(spec_type);
        }

        if let Some(spec_draft_n_max) = &self.spec_draft_n_max {
            cmd.arg("--spec-draft-n-max");
            cmd.arg(spec_draft_n_max.to_string());
        }

        if self.no_context_shift {
            cmd.arg("--no-context-shift");
        }

        if self.no_cont_batching {
            cmd.arg("--no-cont-batching");
        }

        if let Some(min_p) = self.min_p {
            cmd.arg("--min-p");
            cmd.arg(format!("{min_p:.2}"));
        }

        if let Some(temp) = self.temp {
            cmd.arg("--temp");
            cmd.arg(format!("{temp:.2}"));
        }

        if let Some(repeat_penalty) = self.repeat_penalty {
            cmd.arg("--repeat-penalty");
            cmd.arg(format!("{repeat_penalty:.2}"));
        }

        if let Some(presence_penalty) = self.presence_penalty {
            cmd.arg("--presence-penalty");
            cmd.arg(format!("{presence_penalty:.2}"));
        }

        if let Some(seed) = self.seed {
            cmd.arg("--seed");
            cmd.arg(seed.to_string());
        }

        if let Some(top_k) = self.top_k {
            cmd.arg("--top-k");
            cmd.arg(top_k.to_string());
        }

        if let Some(top_p) = self.top_p {
            cmd.arg("--top-p");
            cmd.arg(format!("{top_p:.2}"));
        }

        if let Some(reasoning) = &self.reasoning {
            cmd.arg("--reasoning");
            cmd.arg(Into::<String>::into(reasoning.clone()));
        }

        if let Some(reasoning_budget) = &self.reasoning_budget {
            cmd.arg("--reasoning-budget");
            cmd.arg(reasoning_budget.to_string());
        }

        if let Some(chat_template_kwargs) = &self.chat_template_kwargs {
            cmd.arg("--chat-template-kwargs");
            cmd.arg(chat_template_kwargs);
        }

        /*
        --reasoning-effort LEVEL                reasoning effort level given to the chat template: 'default' to keep
                                        the template default,
                                        or a level such as 'minimal', 'low', 'medium', 'high', 'xhigh' or
                                        'max' (default: default)
                                        (env: LLAMA_ARG_REASONING_EFFORT)
        */
        if let Some(reasoning_effort) = &self.reasoning_effort {
            cmd.arg("--reasoning-effort");
            cmd.arg(reasoning_effort);
        }
    }
}

#[cfg(test)]
mod group_key_tests {
    use super::*;

    fn base() -> LlamaCppConfigArgs {
        LlamaCppConfigArgs {
            alias: "agent-a-max".into(),
            api_key: Some("secret".into()),
            model_path: "/models/a.gguf".into(),
            mmproj_path: None,
            model_draft: None,
            prio: None,
            n_gpu_layers: Some(99),
            jinja: true,
            ctx_size: Some(ContextSize::T262144),
            load_mode: Some(LoadMode::Mmap),
            no_warmup: false,
            flash_attn: Some(OnOffAutoValue::On),
            fit: None,
            batch_size: Some(512),
            ubatch_size: Some(128),
            cache_type_k: Some("q8_0".into()),
            cache_type_v: Some("q8_0".into()),
            cache_ram: Some(4096),
            cache_reuse: None,
            spec_type: None,
            spec_draft_n_max: None,
            no_context_shift: false,
            no_cont_batching: false,
            min_p: Some(0.0),
            temp: Some(1.0),
            repeat_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            seed: None,
            top_k: Some(20),
            top_p: Some(0.95),
            chat_template_kwargs: None,
            reasoning: None,
            reasoning_budget: None,
            embeddings: false,
            no_cache_prompt: false,
            reasoning_effort: None,
        }
    }

    #[test]
    fn sampling_alias_and_key_are_not_part_of_the_process_identity() {
        let mut other = base();
        other.alias = "agent-a-max-nothink".into();
        other.api_key = None;
        other.temp = Some(0.3);
        other.top_k = Some(64);
        other.top_p = Some(0.8);
        other.min_p = Some(0.05);
        other.repeat_penalty = Some(1.1);
        other.presence_penalty = Some(1.5);
        other.seed = Some(7);
        other.chat_template_kwargs = Some(r#"{"enable_thinking":false}"#.into());
        other.reasoning_effort = Some("none".into());

        assert_eq!(base(), other, "these must be served by the same process");
    }

    #[test]
    fn construction_parameters_are_part_of_the_process_identity() {
        for mutate in [
            (|a: &mut LlamaCppConfigArgs| a.ctx_size = Some(ContextSize::T32768)) as fn(&mut LlamaCppConfigArgs),
            |a: &mut LlamaCppConfigArgs| a.model_path = "/models/b.gguf".into(),
            |a: &mut LlamaCppConfigArgs| a.mmproj_path = Some("/models/mmproj.gguf".into()),
            |a: &mut LlamaCppConfigArgs| a.n_gpu_layers = Some(0),
            |a: &mut LlamaCppConfigArgs| a.cache_type_k = Some("f16".into()),
            |a: &mut LlamaCppConfigArgs| a.cache_ram = None,
            |a: &mut LlamaCppConfigArgs| a.batch_size = Some(2048),
            |a: &mut LlamaCppConfigArgs| a.reasoning = Some(OnOffAutoValue::Off),
            |a: &mut LlamaCppConfigArgs| a.embeddings = true,
        ] {
            let mut other = base();
            mutate(&mut other);
            assert_ne!(base(), other, "a restart is required");
        }
    }

    #[test]
    fn request_defaults_expose_only_payload_fields() {
        let mut args = base();
        args.temp = Some(0.4);
        args.top_k = Some(17);
        args.chat_template_kwargs = Some(r#"{"enable_thinking":true}"#.into());
        args.reasoning_effort = Some("high".into());
        // process-only values must not leak into the payload defaults
        args.reasoning = Some(OnOffAutoValue::On);
        args.reasoning_budget = Some(512);

        let defaults = args.request_defaults();
        assert_eq!(defaults.temp, Some(0.4));
        assert_eq!(defaults.top_k, Some(17));
        assert_eq!(
            defaults.chat_template_kwargs.as_deref(),
            Some(r#"{"enable_thinking":true}"#)
        );
        assert_eq!(defaults.reasoning_effort.as_deref(), Some("high"));
    }
}
