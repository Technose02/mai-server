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
            OnOffAutoValue::Other(s) => s.into(),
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

    /// The binary this configuration runs (A1/A2). `None` = the backend's own default, which only
    /// test fixtures rely on; every shipped profile names one, because the path is what selects the
    /// build (and therefore the graphics backend).
    pub executable: Option<String>,

    /// Extra environment for this configuration's child, merged over the gateway's own env.
    pub env: std::collections::BTreeMap<String, String>,

    pub api_key: Option<String>,

    pub model_path: String,

    pub mmproj_path: Option<String>,
    pub model_draft: Option<String>,
    pub lora_path: Option<String>,
    pub lora_scale: Option<f32>,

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

    /// `--cpu-moe`: keep the MoE expert FFN on the host and compute it on the CPU threads. That is
    /// the *slow* path on this machine (50 GiB/s versus ~140 on the GPU, measured), so it exists for
    /// the low-RAM profile only, where a 104 GiB MoE then runs in ~20 GB of RAM.
    pub cpu_moe: bool,
    /// `--moe-cache-mib`: device-side LRU slice of the host experts (only meaningful with `cpu_moe`).
    pub moe_cache_mib: Option<u32>,
    /// `--moe-cache-cpu-share`: share of the cache misses the CPU computes instead of uploading.
    pub moe_cache_cpu_share: Option<f32>,
    /// Expected resident footprint in GiB, declared by the agent. Never reaches argv: it is the input
    /// of the memory guard in `run_backend_process`. Deliberately **not** part of `group_key` — it does
    /// not change what the process computes, only whether we are willing to start it now.
    pub memory_gib: Option<u32>,
    /// `--override-tensor`: per-tensor buffer placement, e.g. `["per_layer_token_embd=CPU"]`.
    /// Measured on Vulkan 2026-11-13: not *required* for `qwen4exp` — with `--load-mode mmap` the
    /// lazy table already stays host-side (byte-identical buffer sizes with and without it) — so
    /// this exists to make the placement explicit instead of implicit.
    pub tensor_overrides: Option<Vec<String>>,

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

        // Canonical form, not the raw `Option`s: `cache_ram: null` and `cache_ram: 4096` pass the
        // same `--cache-ram 4096` to the backend (see `argv_args`), and `fit: null` next to a set
        // `n_gpu_layers` passes `--fit off`. A key built from the `Option`s would put two identical
        // processes into two groups — a reload of a 100 GiB model for nothing (FINDINGS C6, the
        // OPEN `cache_ram`/`fit` line in `docs/PLAN.md`).
        let cache_ram = self.cache_ram.unwrap_or(DEFAULT_CACHE_RAM_MIB);
        let fit = match (self.fit.clone(), self.n_gpu_layers) {
            (Some(fit), _) => Some(fit),
            (None, Some(_)) => Some(OnOffAutoValue::Off),
            (None, None) => None,
        };

        let mut key = String::new();
        let _ = write!(
            key,
            "model={}|mmproj={:?}|draft={:?}|lora={:?}|loras={:?}|prio={:?}|ngl={:?}|ctx={:?}|load={:?}|fa={:?}\
             |fit={:?}|b={:?}|ub={:?}|ctk={:?}|ctv={:?}|cram={:?}|creuse={:?}|spec={:?}\
             |specmax={:?}|cpumoe={}|moecache={:?}|moeshare={:?}|ot={:?}\
             |jinja={}|warmup={}|shift={}|contb={}|embd={}|prompt={}\
             |reasoning={:?}|budget={:?}|exe={:?}|env={:?}",
            self.model_path,
            self.mmproj_path,
            self.model_draft,
            self.lora_path,
            self.lora_scale,
            self.prio,
            self.n_gpu_layers,
            self.ctx_size,
            self.load_mode,
            self.flash_attn,
            fit,
            self.batch_size,
            self.ubatch_size,
            self.cache_type_k,
            self.cache_type_v,
            cache_ram,
            self.cache_reuse,
            self.spec_type,
            self.spec_draft_n_max,
            self.cpu_moe,
            self.moe_cache_mib,
            self.moe_cache_cpu_share,
            self.tensor_overrides,
            self.jinja,
            self.no_warmup,
            self.no_context_shift,
            self.no_cont_batching,
            self.embeddings,
            self.no_cache_prompt,
            self.reasoning,
            self.reasoning_budget,
            self.executable,
            self.env,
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

    /// The exact process argv (in order) that [`LlamaCppConfigArgs::apply`] passes to
    /// `llama-server`. Kept separate from `apply` so a test can compare command lines without
    /// spawning a process: two configurations with an equal `group_key()` must produce an
    /// equal argv (modulo `--alias` / `--api-key`), because they share one process.
    ///
    /// **Not** part of this argv, deliberately (D23 / D36 / D56):
    /// * `chat_template_kwargs` and `reasoning_effort` — per-request payload defaults
    ///   ([`LlamaCppConfigArgs::request_defaults`]); baking the *first* spawner's values into the
    ///   process made every later agent on the same group key inherit them (KV-LOSS-FINDINGS C6a).
    /// * the seven sampling flags (`--temp --top-k --top-p --min-p --repeat-penalty
    ///   --presence-penalty --seed`) — per request by design (D23), and the gateway injects them on
    ///   *every* completion route through the single `apply_request_defaults` call site in
    ///   `post_chat_completions_impl`, so the process copy was a fallback that never decided a
    ///   response while silently diverging the argv of two configs with one group key (FINDINGS
    ///   C6b, the OPEN `cache_ram`/`fit` line in `docs/PLAN.md`).
    ///
    /// `reasoning` / `reasoning_budget` *are* here: llama.cpp accepts them only as process flags,
    /// which is also why they are part of the group key.
    pub fn argv_args(&self) -> Vec<String> {
        let mut argv = vec![
            "--alias".to_owned(),
            self.alias.clone(),
            "--model".to_owned(),
            self.model_path.clone(),
        ];

        if let Some(api_key) = &self.api_key {
            argv.push("--api-key".to_owned());
            argv.push(api_key.clone());
        }

        if let Some(mmproj_path) = &self.mmproj_path {
            argv.push("--mmproj".to_owned());
            argv.push(mmproj_path.clone());
        }

        if let Some(model_draft) = &self.model_draft {
            argv.push("--model-draft".to_owned());
            argv.push(model_draft.clone());
        }

        if let Some(lora_path) = &self.lora_path {
            if let Some(scale) = self.lora_scale {
                argv.push("--lora-scaled".to_owned());
                argv.push(format!("{lora_path}:{scale}"));
            } else {
                argv.push("--lora".to_owned());
                argv.push(lora_path.clone());
            }
        }

        if let Some(prio) = self.prio {
            argv.push("--prio".to_owned());
            argv.push(prio.to_string());
        }

        if let Some(n_gpu_layers) = self.n_gpu_layers {
            argv.push("--n-gpu-layers".to_owned());
            argv.push(n_gpu_layers.to_string());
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
            argv.push("--load-mode".to_owned());
            argv.push(load_mode.as_ref().to_owned());
        }

        if self.jinja {
            argv.push("--jinja".to_owned());
        }

        if self.no_warmup {
            argv.push("--no-warmup".to_owned());
        }

        if self.embeddings {
            argv.push("--embeddings".to_owned());
        }

        if self.no_cache_prompt {
            argv.push("--no-cache-prompt".to_owned());
        }

        if let Some(ctx_size) = self.ctx_size {
            argv.push("--ctx-size".to_owned());
            argv.push(Into::<u64>::into(&ctx_size).to_string());
        }

        if let Some(flash_attn) = &self.flash_attn {
            argv.push("--flash-attn".to_owned());
            argv.push(Into::<String>::into(flash_attn.clone()));
        }

        // `--fit` is inert as soon as n_gpu_layers is set (common/fit.cpp aborts), so state that
        // explicitly instead of relying on a default that upstream may change.
        match (&self.fit, self.n_gpu_layers) {
            (Some(fit), _) => {
                argv.push("--fit".to_owned());
                argv.push(Into::<String>::into(fit.clone()));
            }
            (None, Some(_)) => {
                argv.push("--fit".to_owned());
                argv.push("off".to_owned());
            }
            (None, None) => {}
        }

        if let Some(batch_size) = self.batch_size {
            argv.push("--batch-size".to_owned());
            argv.push(batch_size.to_string());
        }

        if let Some(ubatch_size) = self.ubatch_size {
            argv.push("--ubatch-size".to_owned());
            argv.push(ubatch_size.to_string());
        }

        if let Some(cache_type_v) = &self.cache_type_v {
            argv.push("--cache-type-v".to_owned());
            argv.push(cache_type_v.clone());
        }

        if let Some(cache_type_k) = &self.cache_type_k {
            argv.push("--cache-type-k".to_owned());
            argv.push(cache_type_k.clone());
        }

        argv.push("--cache-ram".to_owned());
        argv.push(self.cache_ram.unwrap_or(DEFAULT_CACHE_RAM_MIB).to_string());

        if let Some(cache_reuse) = &self.cache_reuse {
            argv.push("--cache-reuse".to_owned());
            argv.push(cache_reuse.to_string());
        }

        if let Some(spec_type) = &self.spec_type {
            argv.push("--spec-type".to_owned());
            argv.push(spec_type.clone());
        }

        if let Some(spec_draft_n_max) = self.spec_draft_n_max {
            argv.push("--spec-draft-n-max".to_owned());
            argv.push(spec_draft_n_max.to_string());
        }

        // Weight placement: `cpu_moe` is what makes the low-RAM profile possible (the experts stay
        // in host memory); without it `n_gpu_layers` decides and the GPU computes them.
        if self.cpu_moe {
            argv.push("--cpu-moe".to_owned());
        }
        if let Some(moe_cache_mib) = self.moe_cache_mib {
            argv.push("--moe-cache-mib".to_owned());
            argv.push(moe_cache_mib.to_string());
        }
        if let Some(share) = self.moe_cache_cpu_share {
            argv.push("--moe-cache-cpu-share".to_owned());
            argv.push(format!("{share:.2}"));
        }
        if let Some(overrides) = &self.tensor_overrides {
            for one in overrides {
                argv.push("--override-tensor".to_owned());
                argv.push(one.clone());
            }
        }

        if self.no_context_shift {
            argv.push("--no-context-shift".to_owned());
        }

        if self.no_cont_batching {
            argv.push("--no-cont-batching".to_owned());
        }

        if let Some(reasoning) = &self.reasoning {
            argv.push("--reasoning".to_owned());
            argv.push(Into::<String>::into(reasoning.clone()));
        }

        if let Some(reasoning_budget) = self.reasoning_budget {
            argv.push("--reasoning-budget".to_owned());
            argv.push(reasoning_budget.to_string());
        }

        argv
    }

    fn apply(&self, cmd: &mut Command) {
        for arg in self.argv_args() {
            cmd.arg(arg);
        }
    }
}

impl PartialEq for LlamaCppConfigArgs {
    fn eq(&self, other: &Self) -> bool {
        self.group_key() == other.group_key()
    }
}

#[cfg(test)]
mod group_key_tests {
    use super::*;

    fn base() -> LlamaCppConfigArgs {
        LlamaCppConfigArgs {
            alias: "agent-a-max".into(),
            executable: Some("/opt/llama.cpp/build-vulkan/bin/llama-server".into()),
            env: std::collections::BTreeMap::new(),
            api_key: Some("secret".into()),
            model_path: "/models/a.gguf".into(),
            mmproj_path: None,
            model_draft: None,
            lora_path: None,
            lora_scale: None,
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
            memory_gib: None,
            cpu_moe: false,
            moe_cache_mib: None,
            moe_cache_cpu_share: None,
            tensor_overrides: None,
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
            (|a: &mut LlamaCppConfigArgs| a.ctx_size = Some(ContextSize::T32768))
                as fn(&mut LlamaCppConfigArgs),
            |a: &mut LlamaCppConfigArgs| a.model_path = "/models/b.gguf".into(),
            |a: &mut LlamaCppConfigArgs| a.mmproj_path = Some("/models/mmproj.gguf".into()),
            |a: &mut LlamaCppConfigArgs| a.lora_path = Some("/models/lora.gguf".into()),
            |a: &mut LlamaCppConfigArgs| a.lora_scale = Some(1.1),
            |a: &mut LlamaCppConfigArgs| a.n_gpu_layers = Some(0),
            |a: &mut LlamaCppConfigArgs| a.cache_type_k = Some("f16".into()),
            |a: &mut LlamaCppConfigArgs| a.cache_ram = Some(2048),
            |a: &mut LlamaCppConfigArgs| a.batch_size = Some(2048),
            |a: &mut LlamaCppConfigArgs| a.reasoning = Some(OnOffAutoValue::Off),
            |a: &mut LlamaCppConfigArgs| a.embeddings = true,
        ] {
            let mut other = base();
            mutate(&mut other);
            assert_ne!(base(), other, "a restart is required");
        }
    }

    /// The per-request fields must not leak into the spawn command line: the process must not
    /// carry any agent's template kwargs / reasoning effort *or* sampling values as its defaults
    /// (KV-LOSS-FINDINGS C6a/C6b, D23).
    #[test]
    fn per_request_fields_do_not_reach_the_process_argv() {
        let mut args = base();
        args.chat_template_kwargs = Some(r#"{"enable_thinking":false}"#.into());
        args.reasoning_effort = Some("none".into());
        args.temp = Some(0.4);
        args.top_k = Some(17);
        args.top_p = Some(0.8);
        args.min_p = Some(0.05);
        args.repeat_penalty = Some(1.1);
        args.presence_penalty = Some(1.5);
        args.seed = Some(7);

        let argv = args.argv_args();
        for flag in [
            "--chat-template-kwargs",
            "--reasoning-effort",
            "--temp",
            "--top-k",
            "--top-p",
            "--min-p",
            "--repeat-penalty",
            "--presence-penalty",
            "--seed",
        ] {
            assert!(
                !argv.iter().any(|arg| arg == flag),
                "argv must not carry {flag}: {argv:?}"
            );
        }
        // ... but they must still reach the request payload
        assert_eq!(args.request_defaults().temp, Some(0.4));
    }

    /// The group-key canonicity invariant: two configurations that share one process must produce
    /// the same spawn command line, and equal command lines must produce the same key. Both halves
    /// hold now — the sampling flags are no longer baked into the process (C6b, D56), and
    /// `cache_ram`/`fit` are canonicalised in the key (C6).
    #[test]
    fn equal_group_keys_give_equal_argv_modulo_alias_and_key() {
        let a = base();
        let mut b = base();
        b.alias = "agent-a-min".into();
        b.api_key = Some("other".into());
        b.temp = Some(0.2);
        b.top_k = Some(64);
        b.min_p = Some(0.05);
        b.seed = Some(3);
        b.chat_template_kwargs = Some(r#"{"enable_thinking":true}"#.into());
        b.reasoning_effort = Some("high".into());

        assert_eq!(a.group_key(), b.group_key(), "precondition: same identity");

        // only the two per-process values that must differ may differ
        let strip = |argv: Vec<String>| {
            let mut it = argv.into_iter();
            let mut out = Vec::new();
            while let Some(arg) = it.next() {
                if arg == "--alias" || arg == "--api-key" {
                    it.next(); // drop the value
                    continue;
                }
                out.push(arg);
            }
            out
        };
        assert_eq!(strip(a.argv_args()), strip(b.argv_args()));
    }

    /// `cache_ram: null` and `cache_ram: 4096` spawn the same process, so they must be one group;
    /// the same for `fit: null` next to a set `n_gpu_layers` versus an explicit `--fit off`.
    #[test]
    fn equivalent_spawns_are_one_group() {
        let mut a = base();
        a.cache_ram = None;
        let mut b = base();
        b.cache_ram = Some(DEFAULT_CACHE_RAM_MIB);
        assert_eq!(a.argv_args(), b.argv_args(), "precondition: same argv");
        assert_eq!(a.group_key(), b.group_key());

        // `fit: null` + `n_gpu_layers` == `--fit off` + `n_gpu_layers`
        let mut c = base();
        c.fit = None;
        assert_eq!(c.n_gpu_layers, Some(99));
        let mut d = base();
        d.fit = Some(OnOffAutoValue::Off);
        assert_eq!(c.argv_args(), d.argv_args(), "precondition: same argv");
        assert_eq!(c.group_key(), d.group_key());

        // ... and a *different* cache size is still a different process
        let mut e = base();
        e.cache_ram = Some(2048);
        assert_ne!(e.group_key(), base().group_key());
    }

    /// The MoE placement knobs must reach the command line *and* the process identity: they change
    /// which buffers exist, so two agents that differ only here must not share a process (and a KV
    /// cache). Measured on this box, `cpu-moe` is the difference between ~21 t/s in 82 GiB and
    /// ~8 t/s in 20 GB, so it is never a cosmetic flag.
    #[test]
    fn moe_placement_and_tensor_overrides_reach_argv_and_the_group_key() {
        let mut args = base();
        args.cpu_moe = true;
        args.moe_cache_mib = Some(8192);
        args.moe_cache_cpu_share = Some(0.5);
        args.tensor_overrides = Some(vec!["per_layer_token_embd=CPU".into()]);

        let argv = args.argv_args();
        let joined = argv.join(" ");
        assert!(argv.iter().any(|a| a == "--cpu-moe"), "{argv:?}");
        assert!(joined.contains("--moe-cache-mib 8192"), "{argv:?}");
        assert!(joined.contains("--moe-cache-cpu-share 0.50"), "{argv:?}");
        assert!(
            joined.contains("--override-tensor per_layer_token_embd=CPU"),
            "{argv:?}"
        );

        // ... and they are part of the identity, unlike the sampling flags
        let mut plain = base();
        assert_ne!(plain.group_key(), args.group_key());
        plain.cpu_moe = true;
        assert_ne!(
            plain.group_key(),
            args.group_key(),
            "cache size must matter"
        );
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

    /// A2: two configurations that differ only in the binary are **different processes**. If this
    /// regressed, an alias switch could "reuse" a process built from another build - the exact trap
    /// the per-profile executable exists to avoid.
    #[test]
    fn a_different_executable_is_a_different_group() {
        let mut a = base();
        let mut b = base();
        a.executable = Some("/opt/llama.cpp/build-vulkan/bin/llama-server".into());
        b.executable = Some("/opt/llama.cpp/build-rocm/bin/llama-server".into());
        assert_ne!(a.group_key(), b.group_key());
        assert_ne!(a, b);
    }

    /// ... and so is a different environment, because it changes what the child does.
    #[test]
    fn a_different_env_is_a_different_group() {
        let mut a = base();
        let b = base();
        a.env.insert("GGML_VK_VISIBLE_DEVICES".into(), "0".into());
        assert_ne!(a.group_key(), b.group_key());
    }
}
