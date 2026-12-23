//! The profile configuration: one file describes one profile's fixed serving configuration.
//!
//! Split by lifetime, which is the whole point of the rework:
//!
//! * `model`            - identity of the weights      -> part of the process key
//! * `runtime`          - construction-time parameters -> part of the process key
//! * `request_defaults` - payload defaults             -> applied per request, never restarts
//! * metadata           - derived from the GGUF header at load time, never stored
//!
//! Legacy `static_config_files/*.json` (flat `alias`/`model-path`/... layout) are still read and
//! converted in memory, so nothing has to be migrated in one go.

use super::contextsizeawarealias::ContextSizeAwareAlias;
use super::ggufmeta::GgufMeta;
use super::modelconfiguration::ModelConfiguration;
use crate::{Error, Result};
use inference_backends::{ContextSize, LoadMode, OnOffAutoValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tracing::{trace, warn};

/// The `listed-variants` entry that opts the unsuffixed name itself into `/v1/models`.
pub const BARE_LISTED_VARIANT: &str = "bare";

/// `archived/` is the operator's off-catalogue shelf: a file under an `archived` component is
/// ignored by every loader, whatever that loader does.
pub(crate) fn is_archived_path(path: &Path) -> bool {
    path.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("archived"))
    })
}

/// Identity of the weights. Any change here is a different process and a different KV cache.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct ModelIdentity {
    #[serde(alias = "path")]
    pub model_path: String,

    #[serde(skip_serializing_if = "Option::is_none", alias = "mmproj", default)]
    pub mmproj_path: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none", alias = "draft", default)]
    pub model_draft: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none", alias = "lora", default)]
    pub lora_path: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub lora_scale: Option<f32>,
}

/// Defaults for the knobs that turned out to be **constant across every shipped config**
/// (P1.5, counted on 97 files 2026-11-13: `jinja` 95×true, `flash-attn` 95×on,
/// `n-gpu-layers` 95×99, `batch-size` 94×2048, `ubatch-size` 94×512, `cache-reuse` 90×256).
///
/// Spelling them here instead of in 97 files keeps a per-agent file to what actually *differs*
/// — which is the whole reason the schema has a `runtime` section. A file may still set any of
/// them explicitly; an explicit value always wins over the default.
///
/// `pub(crate)` because the legacy flat reader (`modelconfiguration.rs`) has to apply the *same*
/// defaults: a legacy file that omits a key and a nested file that omits it must produce the same
/// process, or the same configuration would get two `group_key`s.
pub(crate) fn default_true() -> bool {
    true
}
pub(crate) fn default_n_gpu_layers() -> Option<i16> {
    Some(99)
}
pub(crate) fn default_flash_attn() -> Option<OnOffAutoValue> {
    Some(OnOffAutoValue::On)
}
pub(crate) fn default_batch_size() -> Option<u16> {
    Some(2048)
}
pub(crate) fn default_ubatch_size() -> Option<u16> {
    Some(512)
}
pub(crate) fn default_cache_reuse() -> Option<i16> {
    Some(256)
}

/// Construction-time parameters. Changing any of these requires a restart, so they are the
/// only fields (next to `model`) that may influence the process identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub struct RuntimeParams {
    /// Context size for the process. `None` = the model's training context.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub ctx_size: Option<ContextSize>,

    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub slots: Option<u8>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "default_n_gpu_layers"
    )]
    pub n_gpu_layers: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub load_mode: Option<LoadMode>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "default_flash_attn"
    )]
    pub flash_attn: Option<OnOffAutoValue>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub fit: Option<OnOffAutoValue>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "default_batch_size"
    )]
    pub batch_size: Option<u16>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "default_ubatch_size"
    )]
    pub ubatch_size: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub cache_type_k: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub cache_type_v: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub cache_ram: Option<i16>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default = "default_cache_reuse"
    )]
    pub cache_reuse: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub spec_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub spec_draft_n_max: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub prio: Option<u8>,
    /// Per-tensor placement overrides (`-ot`), e.g. `["per_layer_token_embd=CPU"]`.
    ///
    /// Optional, not a requirement: with `load-mode: mmap` the >4 GiB lazy tensor already stays
    /// host-side on Vulkan (measured byte-identical buffer sizes with and without the override).
    /// Use it to pin a placement down so a future default change cannot move a 26.8 GiB table into
    /// device memory.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub tensor_overrides: Option<Vec<String>>,

    /// `--cpu-moe`: compute the MoE expert FFN on the CPU instead of the GPU. Measured on this box:
    /// ~50 GiB/s effective versus ~140 with the experts on the GPU, i.e. a 104 GiB MoE drops from
    /// ~21 t/s to ~8 t/s — but its resident footprint falls from ~82 GiB to ~20 GB. That trade is the
    /// whole point of this flag: use it when RAM, not speed, is the constraint.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub cpu_moe: bool,

    /// `--moe-cache-mib`: keep this many MiB of the host experts in a device-side LRU. Only meaningful
    /// together with `cpu-moe`. Measured: 8 GiB buys +30 % decode over plain `cpu-moe` (13.1 vs 9.8
    /// t/s) for 8 GiB of device memory; 48/64 GiB buy more decode but destroy prefill.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub moe_cache_mib: Option<u32>,

    /// `--moe-cache-cpu-share`: share (0.0–1.0) of cache misses the CPU computes instead of uploading.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub moe_cache_cpu_share: Option<f32>,

    /// Expected **resident footprint in GiB** (device buffers + KV + compute + projector), declared by
    /// the operator. Not a llama.cpp flag: it feeds the memory guard, which refuses to spawn when
    /// `MemFree` is short (see `inference-backends`). `MemAvailable` is the wrong number on this box —
    /// device-visible memory comes from *physically free* pages and amdgpu does not reclaim the model
    /// page cache. Measured footprints: 82 GiB for the 104 GiB MoE in `MODE=gpu` (experts in GTT,
    /// table file-backed), 111 GiB for the same model with `-lm none`, ~28 GB with `cpu-moe`.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub memory_gib: Option<u32>,

    #[serde(skip_serializing_if = "std::ops::Not::not", default = "default_true")]
    pub jinja: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub no_warmup: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub no_context_shift: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub no_cont_batching: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub no_cache_prompt: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub embeddings: bool,
}

/// Values applied to the request payload when the client does not send its own.
/// Never part of the process identity: changing one must not restart anything.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub struct RequestDefaults {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_k: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub chat_template_kwargs: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reasoning: Option<OnOffAutoValue>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reasoning_budget: Option<i16>,
}

/// One additional name for an agent (P5.3).
///
/// An alias may carry **`request-defaults`** and nothing else: two names that differ in anything a
/// process is built from are two models, and modelling them as aliases would only hide the reload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProfileAlias {
    /// just another name for this exact configuration
    Name(String),
    /// a name plus payload defaults that apply only when it is used
    WithDefaults {
        name: String,
        #[serde(
            rename = "request-defaults",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        request_defaults: Option<RequestDefaults>,
        /// Which context-size variants `/v1/models` advertises for this name (operator,
        /// 2026-11-30). Empty (the default) = advertise nothing for this name; non-empty = exactly the
        /// listed spellings (`"max"`, `"131072"`, …), each advertised as `<name>-<entry>`.
        ///
        /// Listing never gates requests: a variant that is not advertised is still served when a
        /// client asks for it by id. This only trims discovery.
        #[serde(
            rename = "listed-variants",
            default,
            skip_serializing_if = "Vec::is_empty"
        )]
        listed_variants: Vec<String>,
    },
}

impl ProfileAlias {
    pub fn name(&self) -> &str {
        match self {
            ProfileAlias::Name(name) => name,
            ProfileAlias::WithDefaults { name, .. } => name,
        }
    }

    pub fn request_defaults(&self) -> Option<&RequestDefaults> {
        match self {
            ProfileAlias::Name(_) => None,
            ProfileAlias::WithDefaults {
                request_defaults, ..
            } => request_defaults.as_ref(),
        }
    }

    /// The variants `/v1/models` advertises for this alias (empty = advertise nothing for it).
    /// See [`Profile::listed_variants`].
    pub fn listed_variants(&self) -> &[String] {
        match self {
            ProfileAlias::Name(_) => &[],
            ProfileAlias::WithDefaults {
                listed_variants, ..
            } => listed_variants,
        }
    }
}

/// The engine a profile is **bound to** (design §7, operator decision 2026-11-19).
///
/// Adjacently tagged on purpose: `kind` selects the variant, and the variant's own struct is the
/// `config` object — so nothing engine-specific sits next to the discriminator, and a new engine is a
/// new variant with its own concepts rather than a new field on a shared struct.
///
/// There is **no default**: a profile without a backend is invalid, and `kind` is never guessed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "config", rename_all = "kebab-case")]
pub enum BackendConfig {
    /// `llama.cpp`'s `llama-server`: a supervised process speaking OpenAI HTTP.
    LlamaCpp(LlamaCppBackendConfig),
}

impl BackendConfig {
    pub fn kind(&self) -> &'static str {
        match self {
            BackendConfig::LlamaCpp(_) => "llama-cpp",
        }
    }

    /// The binary this profile runs. Explicit by design: the path is what names the build (and
    /// therefore the graphics backend); the gateway never knows the word "vulkan".
    pub fn executable(&self) -> &Path {
        match self {
            BackendConfig::LlamaCpp(config) => &config.executable,
        }
    }

    pub fn env(&self) -> &BTreeMap<String, String> {
        match self {
            BackendConfig::LlamaCpp(config) => &config.env,
        }
    }

    /// Replace the executable with its canonical path (called once, at load).
    fn set_executable(&mut self, path: PathBuf) {
        match self {
            BackendConfig::LlamaCpp(config) => config.executable = path,
        }
    }
}

/// Is this a regular file the OS would execute? (`is_file()` alone would accept a non-executable
/// drop-in and fail 90 GB later, at spawn time.)
fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path)
            .map(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// Everything llama.cpp-shaped about one profile. Two profiles of the same model may point at
/// different builds — that is the point of pinning the binary per profile (design §6d).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct LlamaCppBackendConfig {
    /// **Required.** Full path of `llama-server`, validated and canonicalized at load exactly like
    /// `model-path`: what is expected on disk is information the operator reads.
    pub executable: PathBuf,

    /// Extra environment for this profile's child only (it inherits the gateway env, this overlays).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Profile {
    /// Routing key, and the primary **model id** clients use. Also the name of the KV cache
    /// that belongs to this profile.
    pub profile: String,

    /// Additional names for this agent; an alias may override `request-defaults` only (P5.3).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub aliases: Vec<ProfileAlias>,

    /// Which context-size variants `/v1/models` advertises for the profile's **own name**
    /// (operator, 2026-11-30). Empty (the default) = advertise nothing for this name; non-empty =
    /// exactly the listed spellings, each advertised as `<profile>-<entry>`.
    ///
    /// Per-name, not inherited: an alias carries its own `listed-variants` (empty if it has none).
    /// Listing never gates requests — an unadvertised variant is still served by id. Purely discovery.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub listed_variants: Vec<String>,

    pub model: ModelIdentity,

    /// The engine and its configuration. **Required** — a profile *is* a binding to a backend kind and
    /// that kind's config; there is no default engine (design §7).
    pub backend: BackendConfig,

    #[serde(default)]
    pub runtime: RuntimeParams,

    #[serde(default)]
    pub request_defaults: RequestDefaults,

    /// Optional override. When absent, capabilities are derived from the model identity
    /// (`embeddings`, or the presence of a projector). Migrated legacy files carry the value so
    /// that the `/v1/models` payload of the frozen API does not change.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub capabilities: Option<Vec<String>>,

    /// llama.cpp's vocab-type enum. It is opaque, not derivable from a GGUF header, and part of
    /// the published model list, so it is carried through instead of being invented.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub vocab_type: Option<u8>,
}
impl RequestDefaults {
    /// Apply `other` on top of `self`, field by field: `None` in `other` keeps `self`'s value.
    fn merge_over(&mut self, other: &RequestDefaults) {
        macro_rules! take {
            ($($field:ident),+) => { $( if other.$field.is_some() { self.$field = other.$field.clone(); } )+ };
        }
        take!(
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            presence_penalty,
            seed,
            chat_template_kwargs,
            reasoning,
            reasoning_effort,
            reasoning_budget
        );
    }
}

impl Profile {
    /// Whether `name` is this agent's own name or one of its aliases.
    pub fn answers_to(&self, name: &str) -> bool {
        self.profile == name || self.aliases.iter().any(|alias| alias.name() == name)
    }

    /// The request defaults for `name`: the agent's own, with the alias' overrides on top (field by
    /// field — an alias that sets only `temperature` keeps the agent's other defaults).
    pub fn request_defaults_for(&self, name: &str) -> RequestDefaults {
        let mut defaults = self.request_defaults.clone();
        if let Some(alias) = self.aliases.iter().find(|alias| alias.name() == name)
            && let Some(overrides) = alias.request_defaults()
        {
            defaults.merge_over(overrides);
        }
        defaults
    }

    /// Capabilities to advertise. An explicit override wins (legacy files); otherwise they are
    /// derived: an embedding model is one started with `embeddings`, a multimodal one has a
    /// projector.
    pub fn capabilities(&self) -> Vec<String> {
        if let Some(capabilities) = &self.capabilities {
            return capabilities.clone();
        }
        if self.runtime.embeddings {
            vec!["embeddings".to_string()]
        } else if self.model.mmproj_path.is_some() {
            vec!["completion".to_string(), "multimodal".to_string()]
        } else {
            vec!["completion".to_string()]
        }
    }

    /// Every `(name, listed-variants)` pair this profile advertises: its own name first, then each
    /// alias in file order. Used both to build `/v1/models` and to validate the entries at load.
    pub fn advertised_names(&self) -> Vec<(&str, &[String])> {
        let mut names = Vec::with_capacity(1 + self.aliases.len());
        names.push((self.profile.as_str(), self.listed_variants.as_slice()));
        names.extend(
            self.aliases
                .iter()
                .map(|alias| (alias.name(), alias.listed_variants())),
        );
        names
    }

    /// Warn about `listed-variants` entries that would not resolve to a real variant. Nothing is
    /// removed here — [`LoadedProfile::advertised_model_ids`] silently skips them — but the operator
    /// gets a loud line at load instead of wondering why an entry never appeared.
    pub fn warn_about_invalid_listed_variants(&self, file: &Path) {
        for (name, entries) in self.advertised_names() {
            for entry in entries {
                if entry != BARE_LISTED_VARIANT
                    && let Err(error) = ContextSizeAwareAlias::parse_variant(entry)
                {
                    warn!(
                        "{}: profile '{}' lists invalid variant '{entry}' for '{name}': {error}",
                        file.display(),
                        self.profile
                    );
                }
            }
        }
    }

    /// The context size this agent's process is built with. `None` in the file means
    /// "whatever the model was trained with".
    pub fn effective_ctx_size(&self, meta: &GgufMeta) -> ContextSize {
        match self.runtime.ctx_size {
            Some(ctx) => {
                if meta.n_ctx_train > 0 && Into::<u64>::into(&ctx) > meta.n_ctx_train {
                    warn!(
                        "agent '{}' requests ctx-size {} but the model was trained with {} - capping",
                        self.profile,
                        Into::<u64>::into(&ctx),
                        meta.n_ctx_train
                    );
                    ContextSize::from(meta.n_ctx_train)
                } else {
                    ctx
                }
            }
            None => ContextSize::from(meta.n_ctx_train),
        }
    }

    /// Reads either the new nested format or a legacy flat file.
    pub fn load_from_json_file(file: &Path) -> Result<Self> {
        if is_archived_path(file) {
            return Err(Error::Archived(file.to_path_buf()));
        }
        if !file.is_file()
            || !file
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase().ends_with(".json"))
                .unwrap_or(false)
        {
            return Err(Error::NotAJsonFile(file.to_path_buf()));
        }

        let data = std::fs::read(file).map_err(Error::IoError)?;
        let value: serde_json::Value = serde_json::from_slice(&data)
            .map_err(|e| Error::DeserializationError(format!("{}: {e}", file.display())))?;

        let is_nested = value
            .get("model")
            .map(|model| model.is_object())
            .unwrap_or(false);

        if is_nested {
            serde_json::from_value::<Self>(value)
                .map_err(|e| Error::DeserializationError(format!("{}: {e}", file.display())))
        } else {
            let legacy = serde_json::from_value::<ModelConfiguration>(value).map_err(|e| {
                Error::DeserializationError(format!("{} (legacy format): {e}", file.display()))
            })?;
            Ok(Self::from(legacy))
        }
    }
}

impl From<ModelConfiguration> for Profile {
    fn from(legacy: ModelConfiguration) -> Self {
        Self {
            profile: legacy.alias,
            aliases: Vec::new(),
            // a legacy flat file has no `listed-variants`, so it advertises nothing (D87)
            listed_variants: Vec::new(),
            model: ModelIdentity {
                model_path: legacy.model_path,
                mmproj_path: legacy.mmproj_path,
                model_draft: legacy.model_draft,
                lora_path: legacy.lora_path,
                lora_scale: legacy.lora_scale,
            },
            // The legacy flat format predates the backend binding and therefore cannot name one. An
            // empty path fails validation with a message that says what to add — a legacy file is
            // readable but not servable, which is the honest outcome of "no default engine".
            backend: BackendConfig::LlamaCpp(LlamaCppBackendConfig {
                executable: PathBuf::new(),
                env: BTreeMap::new(),
            }),
            runtime: RuntimeParams {
                ctx_size: Some(legacy.max_ctx_size),
                slots: None,
                n_gpu_layers: legacy.n_gpu_layers,
                load_mode: legacy.load_mode,
                flash_attn: legacy.flash_attn,
                fit: legacy.fit,
                batch_size: legacy.batch_size,
                ubatch_size: legacy.ubatch_size,
                cache_type_k: legacy.cache_type_k,
                cache_type_v: legacy.cache_type_v,
                cache_ram: legacy.cache_ram,
                cache_reuse: legacy.cache_reuse,
                spec_type: legacy.spec_type,
                spec_draft_n_max: legacy.spec_draft_n_max,
                prio: legacy.prio,
                tensor_overrides: None,
                // the legacy (flat) format never carried MoE placement: it always meant "everything
                // the GPU can take", which is `cpu_moe: false`
                cpu_moe: false,
                moe_cache_mib: None,
                moe_cache_cpu_share: None,
                memory_gib: None,
                jinja: legacy.jinja,
                no_warmup: legacy.no_warmup,
                no_context_shift: legacy.no_context_shift,
                no_cont_batching: legacy.no_cont_batching,
                no_cache_prompt: legacy.no_cache_prompt,
                embeddings: legacy.embeddings,
            },
            request_defaults: RequestDefaults {
                temperature: legacy.temp,
                top_k: legacy.top_k,
                top_p: legacy.top_p,
                min_p: legacy.min_p,
                repeat_penalty: legacy.repeat_penalty,
                presence_penalty: legacy.presence_penalty,
                seed: legacy.seed,
                chat_template_kwargs: legacy.chat_template_kwargs,
                reasoning: legacy.reasoning,
                reasoning_effort: legacy.reasoning_effort,
                reasoning_budget: legacy.reasoning_budget,
            },
            // carried through so the published model list stays identical
            capabilities: Some(legacy.capabilities),
            vocab_type: Some(legacy.vocab_type),
        }
    }
}

/// The clamp notice is emitted from a poll loop, so remember what was already said.
fn warn_once_about_clamp(agent: &str, requested: u64, configured: u64) {
    use std::{
        collections::HashSet,
        sync::{Mutex, OnceLock},
    };

    static ALREADY_WARNED: OnceLock<Mutex<HashSet<(String, u64)>>> = OnceLock::new();
    let already_warned = ALREADY_WARNED.get_or_init(|| Mutex::new(HashSet::new()));

    if already_warned
        .lock()
        .expect("clamp-warning set must not be poisoned")
        .insert((agent.to_owned(), requested))
    {
        warn!(
            "agent '{agent}': requested ctx-size {requested} exceeds the configured maximum {configured} - clamping"
        );
    }
}

/// A profile configuration together with the metadata read from its weights.
#[derive(Debug, Clone)]
pub struct LoadedProfile {
    pub configuration: Profile,
    pub meta: GgufMeta,
}

impl LoadedProfile {
    pub fn ctx_size(&self) -> ContextSize {
        self.configuration.effective_ctx_size(&self.meta)
    }

    /// The `/v1/models` ids this profile advertises, in listing order.
    ///
    /// Each name the profile answers to (its own name first, then every alias) advertises exactly its
    /// own `listed-variants`: nothing by default (an absent key and `[]` mean the same thing, D87),
    /// otherwise `"<name>-<entry>"` in file order, except the entry `"bare"` which advertises the
    /// unsuffixed `<name>` itself. Duplicate spellings are dropped and an entry that does not parse
    /// as a variant is skipped (warned about at load).
    ///
    /// The advertised spelling is the operator's: a numeric entry stays numeric
    /// (`gemma-4-12b-it-262144`) rather than being re-rendered as a hint, so the list says what the
    /// file said. Listing never gates requests — an unadvertised variant is still served by id.
    pub fn advertised_model_ids(&self) -> Vec<String> {
        let mut ids = Vec::new();
        for (name, entries) in self.configuration.advertised_names() {
            for entry in entries {
                if entry == BARE_LISTED_VARIANT {
                    if !ids.contains(&name.to_string()) {
                        ids.push(name.to_string());
                    }
                    continue;
                }
                if ContextSizeAwareAlias::parse_variant(entry).is_err() {
                    continue;
                }
                let id = format!("{name}-{entry}");
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// The context size a request actually gets.
    ///
    /// The alias suffix *is* the transport for the context size: `…-max` asks for the model's
    /// maximum (262144), `…-32768` for a custom value, a bare name for the agent's configured
    /// maximum. Anything above the configured maximum is clamped to it - the configuration stays
    /// the authority, the alias can only ask for less.
    pub fn ctx_for(&self, requested: Option<ContextSize>) -> ContextSize {
        let configured = self.ctx_size();
        match requested {
            Some(requested) => {
                if Into::<u64>::into(&requested) > Into::<u64>::into(&configured) {
                    // called on every wait-loop iteration, so say it only once per name
                    warn_once_about_clamp(
                        &self.configuration.profile,
                        Into::<u64>::into(&requested),
                        Into::<u64>::into(&configured),
                    );
                    configured
                } else {
                    requested
                }
            }
            None => configured,
        }
    }
}

/// Reads every `*.json` in `dir`. Files whose weights (or projector) are missing, or whose
/// GGUF header cannot be read, are skipped with one warning line - an agent that cannot start
/// must never be advertised.
pub fn load_profiles(dir: &Path) -> Result<(Vec<LoadedProfile>, Vec<PathBuf>)> {
    let mut profiles = Vec::new();
    let mut json_files = Vec::new();

    let read_dir = dir.read_dir().map_err(Error::IoError)?;
    let mut paths: Vec<PathBuf> = read_dir
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && !is_archived_path(path)
                && path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase().ends_with(".json"))
                    .unwrap_or(false)
        })
        .collect();
    paths.sort();

    for path in paths {
        let mut configuration = match Profile::load_from_json_file(&path) {
            Ok(configuration) => configuration,
            Err(error) => {
                warn!("skipping {}: {error}", path.display());
                continue;
            }
        };

        // A1 (design §7): a profile *is* bound to a backend kind and that kind's configuration, so
        // its executable is validated here, once, exactly like the model path: it must exist, be a
        // file, be executable, and it is canonicalized so the process identity (and the KV header)
        // hash one string for the same binary. No default, no build-directory guess.
        let executable = configuration.backend.executable().to_path_buf();
        if executable.as_os_str().is_empty() {
            warn!(
                "skipping {}: no backend executable - add \"backend\": {{\"kind\": \"llama-cpp\", \"config\": {{\"executable\": \"<path to llama-server>\"}}}} (legacy flat files cannot name one)",
                path.display()
            );
            continue;
        }
        if !executable.is_file() {
            warn!(
                "skipping {}: backend executable '{}' is not a file",
                path.display(),
                executable.display()
            );
            continue;
        }
        if !is_executable_file(&executable) {
            warn!(
                "skipping {}: backend executable '{}' is not executable",
                path.display(),
                executable.display()
            );
            continue;
        }
        let executable = match std::fs::canonicalize(&executable) {
            Ok(canonical) => canonical,
            Err(error) => {
                warn!(
                    "skipping {}: cannot canonicalize backend executable '{}': {error}",
                    path.display(),
                    executable.display()
                );
                continue;
            }
        };
        configuration.backend.set_executable(executable);

        let model_path = Path::new(&configuration.model.model_path);
        if !model_path.is_file() {
            warn!(
                "skipping {}: model file '{}' not found",
                path.display(),
                configuration.model.model_path
            );
            continue;
        }
        // D41: the config key, the blob file name and the manifest all hash the model path,
        // and design §6/§8 require the *canonical* one — canonicalize once here, at load
        // time, so every downstream identity inherits the same string.
        let model_path = match std::fs::canonicalize(model_path) {
            Ok(canonical) => {
                if canonical.to_string_lossy() != configuration.model.model_path {
                    trace!(
                        "agent '{}': model path '{}' canonicalized to '{}'",
                        configuration.profile,
                        configuration.model.model_path,
                        canonical.display()
                    );
                }
                canonical
            }
            Err(error) => {
                warn!(
                    "skipping {}: model file '{}' no longer available: {error}",
                    path.display(),
                    configuration.model.model_path
                );
                continue;
            }
        };
        configuration.model.model_path = model_path.to_string_lossy().into_owned();

        if let Some(mmproj) = &configuration.model.mmproj_path
            && !Path::new(mmproj).is_file()
        {
            warn!(
                "skipping {}: mmproj file '{}' not found",
                path.display(),
                mmproj
            );
            continue;
        }

        if let Some(lora) = &configuration.model.lora_path
            && !Path::new(lora).is_file()
        {
            warn!(
                "skipping {}: lora file '{}' not found",
                path.display(),
                lora
            );
            continue;
        }

        let meta = match GgufMeta::read(&model_path) {
            Ok(meta) => meta,
            Err(error) => {
                warn!(
                    "skipping {}: cannot read gguf metadata of '{}': {error}",
                    path.display(),
                    configuration.model.model_path
                );
                continue;
            }
        };

        // loud feedback for a `listed-variants` typo, once at load; advertising skips bad entries
        configuration.warn_about_invalid_listed_variants(&path);
        json_files.push(path);
        profiles.push(LoadedProfile {
            configuration,
            meta,
        });
    }

    Ok((profiles, json_files))
}

/// Cached, process-wide lookup of the loaded profiles is deliberately *not* provided here:
/// the loader adapter owns the vector, so tests and the update tool can load a different
/// directory without fighting a global.

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp(name: &str, contents: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mai-agentcfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, contents).unwrap();
        path
    }

    /// A minimal GGUF file the header reader accepts: magic, version, no tensors, two
    /// metadata keys (the architecture and its context length).
    fn write_minimal_gguf(path: &Path) {
        let string = |s: &str| -> Vec<u8> {
            let mut v = (s.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(s.as_bytes());
            v
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // no tensors
        buf.extend_from_slice(&2u64.to_le_bytes()); // two metadata keys
        buf.extend(string("general.architecture"));
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend(string("test"));
        buf.extend(string("test.context_length"));
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&4096u64.to_le_bytes());
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn load_profiles_canonicalizes_the_model_path() {
        // D41: a symlink spelling and a `..` spelling of the same weights both load as the
        // canonical path, so the config key, the blob file name and the manifest all hash
        // one string for the same file
        let dir =
            std::env::temp_dir().join(format!("mai-agentcfg-canonical-{}", std::process::id()));
        let models = dir.join("canonical-models");
        std::fs::create_dir_all(&models).unwrap();

        let real = models.join("m.gguf");
        write_minimal_gguf(&real);

        let link = models.join("link.gguf");
        if link.exists() {
            std::fs::remove_file(&link).unwrap();
        }
        std::os::unix::fs::symlink("m.gguf", &link).unwrap();

        std::fs::write(
            dir.join("canonical-link.json"),
            format!(
                r#"{{ "profile": "canon-link", "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }}, "model": {{ "model-path": "{}" }} }}"#,
                link.display()
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("canonical-dotted.json"),
            format!(
                r#"{{ "profile": "canon-dotted", "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }}, "model": {{ "model-path": "{}" }} }}"#,
                models.join("../canonical-models/m.gguf").display()
            ),
        )
        .unwrap();

        let (profiles, _files) = load_profiles(&dir).unwrap();
        let canonical = std::fs::canonicalize(&real)
            .unwrap()
            .to_string_lossy()
            .to_string();
        for name in ["canon-link", "canon-dotted"] {
            let agent = profiles
                .iter()
                .find(|a| a.configuration.profile == name)
                .unwrap();
            assert_eq!(agent.configuration.model.model_path, canonical, "'{name}'");
        }
    }

    #[test]
    fn legacy_flat_file_is_split_into_sections() {
        let path = write_temp(
            "legacy.json",
            r#"{
                "alias": "legacy-agent",
                "model-path": "/nonexistent/model.gguf",
                "max-ctx-size": 32768,
                "vocab-type": 2, "n-vocab": 1, "n-ctx-train": 2,
                "n-embd": 3, "n-params": 4, "size": 5,
                "capabilities": ["completion"],
                "mmproj-path": "/nonexistent/mmproj.gguf",
                "n-gpu-layers": 99,
                "load-mode": "mmap",
                "cache-type-k": "q8_0",
                "temp": 0.3,
                "top-k": 20,
                "top-p": 0.95,
                "jinja": true
            }"#,
        );

        let config = Profile::load_from_json_file(&path).unwrap();
        assert_eq!(config.profile, "legacy-agent");
        assert_eq!(config.model.model_path, "/nonexistent/model.gguf");
        assert_eq!(
            config.model.mmproj_path.as_deref(),
            Some("/nonexistent/mmproj.gguf")
        );
        assert_eq!(config.runtime.ctx_size, Some(ContextSize::T32768));
        assert_eq!(config.runtime.n_gpu_layers, Some(99));
        assert_eq!(config.runtime.cache_type_k.as_deref(), Some("q8_0"));
        assert!(config.runtime.jinja);
        // sampling never belongs to the process identity
        assert_eq!(config.request_defaults.temperature, Some(0.3));
        assert_eq!(config.request_defaults.top_k, Some(20));
        assert_eq!(config.request_defaults.top_p, Some(0.95));
        // metadata is not carried over from the file, but the published capabilities are:
        // the legacy value wins over the derivation, exactly as before the migration
        assert_eq!(config.capabilities(), vec!["completion"]);
    }

    #[test]
    fn nested_file_is_read_directly() {
        let path = write_temp(
            "nested.json",
            r#"{
                "profile": "coder",
                "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } }, "model": { "model-path": "/nonexistent/m.gguf" },
                "runtime": { "ctx-size": 131072, "cache-type-k": "q8_0", "slots": 2 },
                "request-defaults": { "temperature": 1.0, "top_k": 20 }
            }"#,
        );

        let config = Profile::load_from_json_file(&path).unwrap();
        assert_eq!(config.profile, "coder");
        assert_eq!(config.runtime.ctx_size, Some(ContextSize::T131072));
        assert_eq!(config.runtime.slots, Some(2));
        assert_eq!(config.request_defaults.temperature, Some(1.0));
        assert_eq!(config.capabilities(), vec!["completion"]);
    }

    #[test]
    fn legacy_and_nested_forms_serve_identically() {
        let legacy = write_temp(
            "pair-legacy.json",
            r#"{
                "alias": "pair",
                "model-path": "/m.gguf",
                "mmproj-path": "/mm.gguf",
                "max-ctx-size": 131072,
                "n-gpu-layers": 99,
                "load-mode": "mmap",
                "cache-type-k": "q8_0",
                "temp": 0.3,
                "top-k": 20,
                "reasoning-effort": "high",
                "capabilities": ["completion", "multimodal"],
                "vocab-type": 2,
                "n-vocab": 1, "n-ctx-train": 2, "n-embd": 3, "n-params": 4, "size": 5
            }"#,
        );
        let nested = write_temp(
            "pair-nested.json",
            r#"{
                "profile": "pair",
                "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } }, "model": { "model-path": "/m.gguf", "mmproj-path": "/mm.gguf" },
                "runtime": { "ctx-size": 131072, "n-gpu-layers": 99, "load-mode": "mmap",
                             "cache-type-k": "q8_0" },
                "request-defaults": { "temperature": 0.3, "top-k": 20,
                                      "reasoning-effort": "high" },
                "capabilities": ["completion", "multimodal"],
                "vocab-type": 2
            }"#,
        );

        let a = Profile::load_from_json_file(&legacy).unwrap();
        let b = Profile::load_from_json_file(&nested).unwrap();

        assert_eq!(a.profile, b.profile);
        assert_eq!(a.model, b.model);
        assert_eq!(a.runtime, b.runtime);
        assert_eq!(a.request_defaults, b.request_defaults);
        assert_eq!(a.capabilities(), b.capabilities());
        assert_eq!(a.vocab_type, b.vocab_type);
    }

    #[test]
    fn explicit_capabilities_beat_the_derivation() {
        // kolibri-1 has no projector yet advertised multimodal; the override must be honoured so
        // that the published model list does not change
        let path = write_temp(
            "override.json",
            r#"{
                "profile": "no-projector",
                "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } }, "model": { "model-path": "/m.gguf" },
                "capabilities": ["completion", "multimodal"],
                "vocab-type": 3
            }"#,
        );
        let config = Profile::load_from_json_file(&path).unwrap();
        assert_eq!(config.capabilities(), vec!["completion", "multimodal"]);
        assert_eq!(config.vocab_type, Some(3));
    }

    #[test]
    fn alias_ctx_is_clamped_to_the_configured_maximum() {
        let configuration = Profile {
            profile: "x".into(),
            aliases: Vec::new(),
            listed_variants: Vec::new(),
            model: ModelIdentity {
                model_path: "/m".into(),
                mmproj_path: None,
                model_draft: None,
                lora_path: None,
                lora_scale: None,
            },
            backend: BackendConfig::LlamaCpp(LlamaCppBackendConfig {
                executable: PathBuf::from("/usr/bin/true"),
                env: BTreeMap::new(),
            }),

            runtime: RuntimeParams {
                ctx_size: Some(ContextSize::T131072),
                ..Default::default()
            },
            request_defaults: RequestDefaults::default(),
            capabilities: None,
            vocab_type: None,
        };
        let meta = GgufMeta {
            arch: "test".into(),
            n_layer: 1,
            n_ctx_train: 262144,
            n_embd: 1,
            n_vocab: 1,
            n_params: 1,
            size: 1,
            split_count: 1,
        };
        let agent = LoadedProfile {
            configuration,
            meta,
        };

        // bare name -> the configured maximum
        assert_eq!(agent.ctx_for(None), ContextSize::T131072);
        // a suffix may ask for less
        assert_eq!(
            agent.ctx_for(Some(ContextSize::T32768)),
            ContextSize::T32768
        );
        // but never for more than the configuration allows
        assert_eq!(
            agent.ctx_for(Some(ContextSize::T262144)),
            ContextSize::T131072
        );
    }

    #[test]
    fn ctx_is_capped_to_the_trained_context() {
        let config = Profile {
            profile: "x".into(),
            aliases: Vec::new(),
            listed_variants: Vec::new(),
            model: ModelIdentity {
                model_path: "/m".into(),
                mmproj_path: None,
                model_draft: None,
                lora_path: None,
                lora_scale: None,
            },
            backend: BackendConfig::LlamaCpp(LlamaCppBackendConfig {
                executable: PathBuf::from("/usr/bin/true"),
                env: BTreeMap::new(),
            }),

            runtime: RuntimeParams {
                ctx_size: Some(ContextSize::T262144),
                ..Default::default()
            },
            request_defaults: RequestDefaults::default(),
            capabilities: None,
            vocab_type: None,
        };
        let meta = GgufMeta {
            arch: "test".into(),
            n_layer: 1,
            n_ctx_train: 4096,
            n_embd: 1,
            n_vocab: 1,
            n_params: 1,
            size: 1,
            split_count: 1,
        };
        assert_eq!(config.effective_ctx_size(&meta), ContextSize::from(4096u64));
    }

    // ---------------------------------------------------------------- P5.3: aliases
    use super::{Profile, ProfileAlias, RequestDefaults};

    /// An alias may carry request-defaults: they apply *on top of* the agent's, field by field.
    fn two_name_agent() -> Profile {
        let json = r#"{
            "profile": "think",
            "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } }, "model": { "model-path": "/models/a.gguf" },
            "runtime": { "ctx-size": 262144, "load-mode": "mmap" },
            "request-defaults": { "temperature": 1.0, "top-p": 0.95, "presence-penalty": 0.0 },
            "aliases": [
                "think",
                { "name": "no-think", "request-defaults": { "temperature": 0.7, "presence-penalty": 1.5 } }
            ]
        }"#;
        serde_json::from_str(json).expect("the alias form parses")
    }

    #[test]
    fn a_plain_alias_is_just_another_name() {
        let agent = two_name_agent();
        assert!(agent.answers_to("think"));
        assert!(agent.answers_to("no-think"));
        assert!(!agent.answers_to("other"));
        // no overrides -> the agent's own defaults
        assert_eq!(agent.request_defaults_for("think"), agent.request_defaults);
        assert_eq!(
            agent.request_defaults_for("no-think-old"),
            agent.request_defaults
        );
    }

    #[test]
    fn an_alias_overrides_only_the_fields_it_sets() {
        let agent = two_name_agent();
        let merged = agent.request_defaults_for("no-think");
        assert_eq!(merged.temperature, Some(0.7), "overridden");
        assert_eq!(merged.presence_penalty, Some(1.5), "overridden");
        assert_eq!(merged.top_p, Some(0.95), "kept from the agent");
    }

    #[test]
    fn a_bare_string_alias_and_a_spec_alias_coexist() {
        let agent = two_name_agent();
        let names: Vec<&str> = agent.aliases.iter().map(ProfileAlias::name).collect();
        assert_eq!(names, ["think", "no-think"]);
    }

    // ---------------------------------------------------------------- listed-variants (2026-11-30)

    fn loaded(json: &str) -> LoadedProfile {
        LoadedProfile {
            configuration: serde_json::from_str(json).expect("profile parses"),
            meta: GgufMeta {
                arch: "test".into(),
                n_layer: 1,
                n_ctx_train: 262144,
                n_embd: 1,
                n_vocab: 1,
                n_params: 1,
                size: 1,
                split_count: 1,
            },
        }
    }

    fn profile_json(extra: &str) -> String {
        format!(
            r#"{{
                "profile": "gemma",
                "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }},
                "model": {{ "model-path": "/m.gguf" }},
                "runtime": {{ "ctx-size": 262144 }}{extra}
            }}"#
        )
    }

    /// A variant spelling is exactly a request-id suffix: hints and numbers parse, junk does not.
    #[test]
    fn variant_entries_parse_like_request_suffixes() {
        assert_eq!(
            ContextSizeAwareAlias::parse_variant("max").unwrap(),
            ContextSize::T262144
        );
        assert_eq!(
            ContextSizeAwareAlias::parse_variant("131072").unwrap(),
            ContextSize::Custom(131072)
        );
        assert_eq!(
            ContextSizeAwareAlias::parse_variant("small").unwrap(),
            ContextSize::T32768
        );
        assert!(
            ContextSizeAwareAlias::parse_variant("0").is_err(),
            "0 is not a variant"
        );
        assert!(ContextSizeAwareAlias::parse_variant("nonsense").is_err());
        assert!(ContextSizeAwareAlias::parse_variant("").is_err());
    }

    /// Nothing advertised by default: an absent key and an explicit `[]` are the same thing (D87),
    /// so a freshly written profile is silent until the operator lists what to publish.
    #[test]
    fn an_absent_or_empty_list_advertises_nothing() {
        assert!(loaded(&profile_json("")).advertised_model_ids().is_empty());
        assert!(
            loaded(&profile_json(r#", "listed-variants": []"#))
                .advertised_model_ids()
                .is_empty()
        );
    }

    /// Tolerance (D87): the key is optional. An absent key, an explicit `[]` and a missing alias key
    /// all deserialize to the same profile — nothing to publish, nothing to fix.
    #[test]
    fn the_key_is_optional_and_an_empty_list_is_the_same_as_absent() {
        let absent: Profile = serde_json::from_str(&profile_json("")).unwrap();
        let empty: Profile =
            serde_json::from_str(&profile_json(r#", "listed-variants": []"#)).unwrap();
        assert_eq!(absent, empty);
        assert!(absent.listed_variants.is_empty());

        let aliases: Profile = serde_json::from_str(&profile_json(
            r#", "aliases": ["plain", { "name": "object" }]"#,
        ))
        .unwrap();
        for alias in &aliases.aliases {
            assert!(alias.listed_variants().is_empty(), "{}", alias.name());
        }
    }

    /// The same holds for an alias: a name nobody listed is not published.
    #[test]
    fn an_unlisted_alias_advertises_nothing() {
        let agent = loaded(&profile_json(
            r#", "listed-variants": ["max"], "aliases": ["old-name"]"#,
        ));
        assert_eq!(agent.advertised_model_ids(), ["gemma-max"]);
    }

    /// A non-empty list advertises exactly the spellings the operator wrote, in order, spilling the
    /// numeric spelling literally instead of re-rendering it as a hint.
    #[test]
    fn a_list_advertises_exactly_what_was_written() {
        let agent = loaded(&profile_json(
            r#", "listed-variants": ["max", "131072", "small"]"#,
        ));
        assert_eq!(
            agent.advertised_model_ids(),
            ["gemma-max", "gemma-131072", "gemma-small"]
        );
    }

    /// Invalid entries are skipped (warned about at load), not advertised as broken ids.
    #[test]
    fn invalid_entries_are_skipped() {
        let agent = loaded(&profile_json(
            r#", "listed-variants": ["max", "0", "nonsense", "small"]"#,
        ));
        assert_eq!(agent.advertised_model_ids(), ["gemma-max", "gemma-small"]);
    }

    /// `bare` opts the unsuffixed name itself into the list, combinable with context-size variants
    /// and independently per alias.
    #[test]
    fn bare_entry_advertises_the_unsuffixed_name() {
        let agent = loaded(&profile_json(
            r#",
                "listed-variants": ["bare", "max"],
                "aliases": [
                    "plain",
                    { "name": "embed", "listed-variants": ["bare"] }
                ]"#,
        ));
        assert_eq!(
            agent.advertised_model_ids(),
            ["gemma", "gemma-max", "embed"]
        );
    }

    /// Each name is filtered on its own: the profile's list does not leak onto an alias, and an
    /// alias with `[]` is silent while the profile still advertises its own variants.
    #[test]
    fn aliases_are_filtered_independently() {
        let agent = loaded(&profile_json(
            r#",
                "listed-variants": ["max"],
                "aliases": [
                    { "name": "no-think", "listed-variants": [] },
                    { "name": "qlora", "listed-variants": ["max", "65536"] }
                ]"#,
        ));
        assert_eq!(
            agent.advertised_model_ids(),
            ["gemma-max", "qlora-max", "qlora-65536"]
        );
    }

    #[test]
    fn archived_files_are_ignored_everywhere() {
        let dir =
            std::env::temp_dir().join(format!("mai-agentcfg-archived-{}", std::process::id()));
        let archived = dir.join("archived");
        std::fs::create_dir_all(&archived).unwrap();
        let model = dir.join("m.gguf");
        write_minimal_gguf(&model);
        let body = |name: &str| {
            format!(
                r#"{{ "profile": "{name}", "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }}, "model": {{ "model-path": "{}" }} }}"#,
                model.display()
            )
        };
        std::fs::write(archived.join("archived-one.json"), body("archived-one")).unwrap();
        std::fs::write(dir.join("live-one.json"), body("live-one")).unwrap();

        // direct load of an archived path refuses
        assert!(Profile::load_from_json_file(&archived.join("archived-one.json")).is_err());

        // a directory scan skips the archived tree entirely
        let (profiles, _files) = load_profiles(&dir).unwrap();
        let names: Vec<_> = profiles
            .iter()
            .map(|p| p.configuration.profile.as_str())
            .collect();
        assert_eq!(names, vec!["live-one"]);
    }
}
