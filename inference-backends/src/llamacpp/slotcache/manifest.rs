//! The **manifest**, the **config key** and the blob **file naming** — the pure, I/O-free half
//! of the engine's slot-cache persistence (`docs/kv-cache-slots.md` §6-§8). Moved here from
//! `gw-server` by step B1: the identity of a blob is a property of the engine that wrote it.
//!
//! This module defines what a cache entry *is*; the store
//! ([`super::store`]) is the code that walks directories, locks,
//! deletes and (from 2.4) tells llama.cpp where to write blobs. Nothing here touches the filesystem:
//! the manifest is a serde struct, the key a hash, the names string helpers — all of it
//! testable without a disk.
//!
//! # Why the manifest exists
//!
//! A `.slot` blob is restorable or garbage depending on facts it does not carry: which llama.cpp
//! build wrote it, which model weights it belongs to, which ctx/KV configuration produced it.
//! Upstream validates a magic and a version and `GGML_ASSERT` is compiled out in Release builds,
//! so restoring a stale blob can silently corrupt the KV state — the sidecar manifest is what
//! lets the gateway (and only the gateway) decide *before* handing the file to llama.cpp.
//!
//! # Why `fnv` and not `DefaultHasher`
//!
//! The key must survive a toolchain update: `DefaultHasher` makes no stability promise across
//! Rust versions, so a compiler upgrade would orphan every cache on disk. FNV-1a/64 is a fixed
//! algorithm over fixed bytes — this function will return the same value forever, or it is a bug.

use crate::LlamaCppConfigArgs;
use serde::{Deserialize, Serialize};

/// The value of the manifest `format` field this build writes (§8). A manifest that parses but
/// carries a different number describes a layout this code does not understand: its blob is
/// deleted, never restored.
pub const KV_CACHE_MANIFEST_FORMAT: u64 = 1;

/// Extension of the blob files llama.cpp writes (`--slot-save-path` + this name).
pub const KV_CACHE_SLOT_EXTENSION: &str = ".slot";

/// Suffix of the sidecar that carries [`KvCacheManifest`] for one blob.
pub const KV_CACHE_MANIFEST_SUFFIX: &str = ".manifest.json";

/// The sidecar of one blob (§8). Field names are the JSON keys; restore is allowed only when
/// `format`, `llama_build`, `config_key`, `model_path`, `model_bytes`, `model_mtime_ns`,
/// `ctx_size`, `cache_type_k/v`, `flash_attn` and `lora_path` all match the configuration
/// being started —
/// the startup sweep (design §12) is the pre-spawn application of the same rules.
///
/// `profile` is **advisory**: it records which profile saved the blob, but the blob is found by
/// file name, and the sweep never deletes over a profile disagreement.
///
/// Every field is required on parse — a manifest missing a field is "unparseable" (§12) and
/// its blob goes with it, **except** `n_blob_bytes` (optional: `None` means the sidecar was
/// written before the length check existed, and the check is skipped for it). Fail-closed is
/// the only safe direction against a half-written sidecar.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvCacheManifest {
    /// layout version of this manifest, [`KV_CACHE_MANIFEST_FORMAT`] for what this build writes
    pub format: u64,
    /// llama.cpp build that saved the blob, in `llama_build_info()` form (`b<build>-<commit>`)
    pub llama_build: String,
    /// [`kv_cache_config_key`] of the configuration this blob belongs to
    pub config_key: String,
    /// url name of the profile that saved it — advisory only, see the struct doc
    pub profile: String,
    /// model file the blob belongs to, canonical path at save time (and the path the config key
    /// hashes)
    pub model_path: String,
    /// size of that model file at save time
    pub model_bytes: u64,
    /// mtime of that model file at save time, ns since the epoch
    pub model_mtime_ns: u64,
    /// effective ctx size the process ran with (the `-min`/`-max` alias value, not the request one)
    pub ctx_size: u64,
    /// `--cache-type-k` value, e.g. `q8_0`
    pub cache_type_k: String,
    /// `--cache-type-v` value
    pub cache_type_v: String,
    /// flash-attn state as started (`on` / `off`)
    pub flash_attn: String,
    /// LoRA adapter applied to the model at save time, empty when none — a LoRA changes the
    /// weights the KV belongs to, so it is part of the configuration identity
    #[serde(default)]
    pub lora_path: String,
    /// LoRA scale applied at save time (`--lora-scaled file:scale`), `None` means the default 1.0
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_scale: Option<f32>,
    /// tokens in the slot at save time
    pub n_tokens: u64,
    /// the blob file's byte length at save time (the save response's `n_bytes`) — checked
    /// against `metadata(blob).len()` by the sweep and the restore check; `None` means the
    /// sidecar was written before this check existed (check skipped)
    #[serde(default)]
    pub n_blob_bytes: Option<u64>,
    /// when the blob was written
    pub saved_at: chrono::DateTime<chrono::Utc>,
    /// last save **or restore** — the age rule measures use, not creation (§13)
    pub last_used_at: chrono::DateTime<chrono::Utc>,
}

impl KvCacheManifest {
    /// The LoRA half of the config identity carried by this manifest.
    pub fn lora_identity(&self) -> String {
        lora_identity(&self.lora_path, self.lora_scale)
    }

    /// The §8 manifest of one successful save: the §6 fields of `cfg` (the canonical model
    /// path, the effective ctx, the KV types and the flash-attn state — D41 guarantees
    /// `model_path` is the canonical string the config key hashes), the model file's size
    /// and mtime **at save time** (the caller stats it), and the token count the backend
    /// reported for the save, plus the blob's byte length (the save response's `n_bytes` —
    /// `file.tell()` of the main payload plus the two appendix writes, i.e. the final file
    /// size). `saved_at` and `last_used_at` are both `now` — a save is a
    /// use (§13).
    pub fn for_save(
        llama_build: &str,
        profile: &str,
        cfg: &LlamaCppConfigArgs,
        model_bytes: u64,
        model_mtime_ns: u64,
        n_tokens: u64,
        n_blob_bytes: u64,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Self {
        let (model_path, ctx_size, cache_type_k, cache_type_v, flash_attn, lora_identity) =
            kv_key_fields(cfg);
        Self {
            format: KV_CACHE_MANIFEST_FORMAT,
            llama_build: llama_build.to_owned(),
            config_key: kv_cache_config_key(
                &model_path,
                ctx_size,
                &cache_type_k,
                &cache_type_v,
                &flash_attn,
                &lora_identity,
            ),
            profile: profile.to_owned(),
            model_path,
            model_bytes,
            model_mtime_ns,
            ctx_size,
            cache_type_k,
            cache_type_v,
            flash_attn,
            lora_path: cfg.lora_path.clone().unwrap_or_default(),
            lora_scale: cfg.lora_scale,
            n_tokens,
            n_blob_bytes: Some(n_blob_bytes),
            saved_at: now,
            last_used_at: now,
        }
    }
}

/// The §6 fields of a resolved configuration, as the config key and the manifest carry
/// them: the canonical model path, the effective ctx (0 for an unset one), the KV cache
/// types and the flash-attn state (empty strings for unset optionals). One place, so
/// [`config_key_of`] and [`KvCacheManifest::for_save`] can never disagree.
fn kv_key_fields(args: &LlamaCppConfigArgs) -> (String, u64, String, String, String, String) {
    (
        args.model_path.clone(),
        args.ctx_size.as_ref().map(u64::from).unwrap_or(0),
        args.cache_type_k.clone().unwrap_or_default(),
        args.cache_type_v.clone().unwrap_or_default(),
        args.flash_attn
            .as_ref()
            .map(|value| -> String { value.clone().into() })
            .unwrap_or_default(),
        lora_identity(&args.lora_path.clone().unwrap_or_default(), args.lora_scale),
    )
}

/// The LoRA half of the config identity: the adapter path, plus its scale when it is not the
/// default 1.0. Base configurations (no LoRA) and default-scale LoRA configurations therefore hash
/// exactly as they did before, while a different strength is a different set of weights and gets
/// its own KV entry.
pub fn lora_identity(lora_path: &str, lora_scale: Option<f32>) -> String {
    if lora_path.is_empty() {
        return String::new();
    }
    match lora_scale {
        Some(scale) if scale != 1.0 => format!("{lora_path}\0scale={scale}"),
        _ => lora_path.to_owned(),
    }
}

/// The config key of one KV-cache entry (§6): FNV-1a/64 over
/// `model_path \0 ctx_size \0 cache_type_k \0 cache_type_v \0 flash_attn`
/// plus, when a LoRA is applied, `\0 lora_path` (and `\0scale=N` when the scale is not 1.0),
/// printed as 16 lowercase hex chars. A base configuration (no LoRA) hashes exactly as before the
/// LoRA field existed, and a default-scale LoRA matches the pre-scale key, so existing slot caches
/// stay valid.
///
/// * The parts are joined by a single NUL, no trailing separator.
/// * `model_path` is the **canonical** path string — the same string [`KvCacheManifest::model_path`]
///   carries, so re-hashing a manifest's own fields reproduces its `config_key` (that is what the
///   sweep's corruption rule checks).
/// * Deliberately **not** hashed: llama.cpp build, model size/mtime, mmproj, sampling, threads.
///   Those belong to the manifest — when they differ the file is stale *for the same key* and gets
///   deleted, instead of breeding one file per build.
pub fn kv_cache_config_key(
    model_path: &str,
    ctx_size: u64,
    cache_type_k: &str,
    cache_type_v: &str,
    flash_attn: &str,
    lora_path: &str,
) -> String {
    use std::hash::Hasher;
    let mut hasher = fnv::FnvHasher::default();
    for (index, part) in [
        model_path.as_bytes(),
        ctx_size.to_string().as_bytes(),
        cache_type_k.as_bytes(),
        cache_type_v.as_bytes(),
        flash_attn.as_bytes(),
    ]
    .iter()
    .enumerate()
    {
        if index > 0 {
            hasher.write(&[0u8]);
        }
        hasher.write(part);
    }
    if !lora_path.is_empty() {
        hasher.write(&[0u8]);
        hasher.write(lora_path.as_bytes());
    }
    format!("{:016x}", hasher.finish())
}

/// The config key ([`kv_cache_config_key`]) of a **resolved** configuration: its model path,
/// effective ctx size, KV cache types and flash-attn state — the fields of §6 as carried by the
/// loader's [`LlamaCppConfigArgs`]. Unset optional fields hash as empty (the loader fills them for
/// every alias; this only matters for hand-built configs in tests). The dirty flags and the
/// slot/manifest file names of phase 3 are keyed by this value.
pub fn config_key_of(args: &LlamaCppConfigArgs) -> String {
    let (model_path, ctx_size, cache_type_k, cache_type_v, flash_attn, lora_path) =
        kv_key_fields(args);
    kv_cache_config_key(
        &model_path,
        ctx_size,
        &cache_type_k,
        &cache_type_v,
        &flash_attn,
        &lora_path,
    )
}

/// The name a blob gets on disk: `<file_stem>__<config_key>.slot` (§7). `file_stem` must come
/// from `Slot::file_stem` — a constant, never from request data.
pub fn slot_file_name(file_stem: &str, config_key: &str) -> String {
    format!("{file_stem}__{config_key}{KV_CACHE_SLOT_EXTENSION}")
}

/// The sidecar name that belongs to a blob name: `X.slot` → `X.manifest.json`.
pub fn manifest_file_name(slot_file_name: &str) -> Option<String> {
    Some(format!(
        "{}{KV_CACHE_MANIFEST_SUFFIX}",
        slot_file_name.strip_suffix(KV_CACHE_SLOT_EXTENSION)?
    ))
}

/// The blob name a sidecar belongs to: `X.manifest.json` → `X.slot`.
pub fn slot_file_name_for_manifest(manifest_file_name: &str) -> Option<String> {
    Some(format!(
        "{}{KV_CACHE_SLOT_EXTENSION}",
        manifest_file_name.strip_suffix(KV_CACHE_MANIFEST_SUFFIX)?
    ))
}

/// True for `<16 lowercase hex>`, the shape [`kv_cache_config_key`] produces.
fn is_config_key(value: &str) -> bool {
    value.len() == 16
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Parse a blob name back into `(file_stem, config_key)`; `None` for anything that is not
/// `<stem>__<16 hex>.slot` with a non-empty stem and exactly one `__` separator. A name the
/// gateway would never write (`slot_file_name` is the only writer) is corrupt by construction.
pub fn parse_slot_file_name(name: &str) -> Option<(&str, &str)> {
    let inner = name.strip_suffix(KV_CACHE_SLOT_EXTENSION)?;
    let (stem, key) = inner.split_once("__")?;
    if stem.is_empty() || key.contains("__") || !is_config_key(key) {
        return None;
    }
    Some((stem, key))
}

#[cfg(test)]
mod manifest_tests {
    use super::*;

    /// Independent implementation of FNV-1a/64 (offset basis, prime, xor-then-multiply per byte)
    /// — the point is that the key is *this algorithm over these bytes*, not whatever the crate
    /// or the toolchain happens to do.
    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    fn key_of_path(model: &str) -> String {
        kv_cache_config_key(model, 4096, "q8_0", "q8_0", "on", "")
    }

    use crate::{ContextSize, OnOffAutoValue};

    fn args_with(
        ctx: Option<ContextSize>,
        k: Option<String>,
        v: Option<String>,
        fa: Option<OnOffAutoValue>,
    ) -> LlamaCppConfigArgs {
        LlamaCppConfigArgs {
            alias: "test".into(),
            executable: None,
            env: Default::default(),
            api_key: None,
            model_path: "/data0/models/m.gguf".into(),
            mmproj_path: None,
            model_draft: None,
            lora_path: None,
            lora_scale: None,
            prio: None,
            n_gpu_layers: None,
            jinja: false,
            ctx_size: ctx,
            load_mode: None,
            no_warmup: false,
            flash_attn: fa,
            fit: None,
            batch_size: None,
            ubatch_size: None,
            cache_type_v: v,
            cache_type_k: k,
            cache_ram: None,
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
            min_p: None,
            temp: None,
            repeat_penalty: None,
            presence_penalty: None,
            seed: None,
            top_k: None,
            top_p: None,
            chat_template_kwargs: None,
            reasoning: None,
            reasoning_budget: None,
            embeddings: false,
            no_cache_prompt: false,
            reasoning_effort: None,
        }
    }

    #[test]
    fn the_config_key_is_fnv1a64_over_the_nul_joined_fields() {
        let model = "/data0/models/UD-IQ4_XS-00001-of-00003.gguf";
        let expected = fnv1a64(format!("{model}\0{}\0q8_0\0q8_0\0on", 4096u64).as_bytes());
        assert_eq!(key_of_path(model), format!("{expected:016x}"));
        // a second, independent property of the shape: 16 lowercase hex chars, always
        let key = key_of_path("/any/path");
        assert_eq!(key.len(), 16, "{key}");
        assert_eq!(key.to_lowercase(), key, "never uppercase: {key}");
        assert!(key.bytes().all(|b| b.is_ascii_hexdigit()), "{key}");
    }

    #[test]
    fn the_config_key_is_stable_for_a_repeated_call() {
        assert_eq!(
            key_of_path("/data0/models/m.gguf"),
            key_of_path("/data0/models/m.gguf")
        );
    }

    #[test]
    fn every_hashed_input_moves_the_key() {
        let base = key_of_path("/m.gguf");
        assert_ne!(
            base,
            kv_cache_config_key("/other.gguf", 4096, "q8_0", "q8_0", "on", ""),
            "model path"
        );
        // ctx size is the *effective* one: a 32k and a 262k cache are different KV shapes (§6)
        assert_ne!(
            base,
            kv_cache_config_key("/m.gguf", 32768, "q8_0", "q8_0", "on", ""),
            "ctx size"
        );
        assert_ne!(
            base,
            kv_cache_config_key("/m.gguf", 4096, "f16", "q8_0", "on", ""),
            "cache type k"
        );
        assert_ne!(
            base,
            kv_cache_config_key("/m.gguf", 4096, "q8_0", "f16", "on", ""),
            "cache type v"
        );
        assert_ne!(
            base,
            kv_cache_config_key("/m.gguf", 4096, "q8_0", "q8_0", "off", ""),
            "flash attn"
        );
    }

    #[test]
    fn the_joined_fields_cannot_bleed_into_each_other() {
        // "a\0b" and "ab" with a shifted split — the NUL separator is what keeps these apart
        assert_ne!(
            kv_cache_config_key("/a", 1, "b", "q8_0", "on", ""),
            kv_cache_config_key("/a", 1, "bq8", "_0", "on", ""),
        );
    }

    #[test]
    fn a_lora_changes_the_key_only_when_present() {
        let base = kv_cache_config_key("/m.gguf", 262144, "q8_0", "q8_0", "on", "");
        assert_eq!(
            base,
            kv_cache_config_key("/m.gguf", 262144, "q8_0", "q8_0", "on", "")
        );
        assert_ne!(
            base,
            kv_cache_config_key("/m.gguf", 262144, "q8_0", "q8_0", "on", "/lora.gguf")
        );
        assert_ne!(
            kv_cache_config_key("/m.gguf", 262144, "q8_0", "q8_0", "on", "/a.gguf"),
            kv_cache_config_key("/m.gguf", 262144, "q8_0", "q8_0", "on", "/b.gguf")
        );
        let one = lora_identity("/lora.gguf", Some(1.0));
        assert_eq!(one, "/lora.gguf");
        assert_ne!(lora_identity("/lora.gguf", Some(1.1)), one);
        assert_ne!(
            lora_identity("/lora.gguf", Some(1.2)),
            lora_identity("/lora.gguf", Some(1.1))
        );
    }

    #[test]
    fn a_manifest_round_trips_through_json_with_the_documented_shape() {
        let saved_at = chrono::DateTime::parse_from_rfc3339("2026-10-23T05:12:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let last_used_at = chrono::DateTime::parse_from_rfc3339("2026-10-24T09:31:11Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let manifest = KvCacheManifest {
            format: KV_CACHE_MANIFEST_FORMAT,
            llama_build: "b11829-184f65360".into(),
            config_key: "3f9a1c77bd2e4a01".into(),
            profile: "default".into(),
            model_path: "/data0/models/UD-IQ4_XS-00001-of-00003.gguf".into(),
            model_bytes: 93682584224,
            model_mtime_ns: 1756425600000000000,
            ctx_size: 262144,
            cache_type_k: "q8_0".into(),
            cache_type_v: "q8_0".into(),
            flash_attn: "on".into(),
            lora_path: String::new(),
            lora_scale: None,
            n_tokens: 11842,
            n_blob_bytes: Some(5123480576),
            saved_at,
            last_used_at,
        };
        let json = serde_json::to_string(&manifest).unwrap();
        // the §8 shape: every field named, timestamps UTC with a Z
        for field in [
            "\"format\":1",
            "\"llama_build\":\"b11829-184f65360\"",
            "\"config_key\":\"3f9a1c77bd2e4a01\"",
            "\"profile\":\"default\"",
            "\"model_bytes\":93682584224",
            "\"ctx_size\":262144",
            "\"n_tokens\":11842",
            "\"n_blob_bytes\":5123480576",
            "\"lora_path\":\"\"",
        ] {
            assert!(json.contains(field), "{field} missing from {json}");
        }
        assert!(
            json.contains("\"saved_at\":\"2026-10-23T05:12:00"),
            "{json}"
        );
        assert!(
            json.contains("Z\"") || json.contains("+00:00"),
            "timestamps must be UTC: {json}"
        );
        assert_eq!(
            serde_json::from_str::<KvCacheManifest>(&json).unwrap(),
            manifest
        );
    }

    #[test]
    fn a_manifest_missing_any_field_is_unparseable_not_defaulted() {
        // fail-closed: the sweep must see a half-written sidecar as *bad*, not as "empty strings
        // are fine" — that is how the manifest-first write protocol survives a crash
        let complete = serde_json::json!({
            "format": 1,
            "llama_build": "b11829-184f65360",
            "config_key": "3f9a1c77bd2e4a01",
            "profile": "default",
            "model_path": "/m.gguf",
            "model_bytes": 1,
            "model_mtime_ns": 1,
            "ctx_size": 1,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "n_tokens": 1,
            "saved_at": "2026-10-23T05:12:00Z",
            "last_used_at": "2026-10-23T05:12:00Z"
        });
        assert!(serde_json::from_value::<KvCacheManifest>(complete.clone()).is_ok());
        for field in [
            "format",
            "config_key",
            "model_bytes",
            "ctx_size",
            "last_used_at",
        ] {
            let mut broken = complete.clone();
            broken.as_object_mut().unwrap().remove(field);
            assert!(
                serde_json::from_value::<KvCacheManifest>(broken).is_err(),
                "a manifest without '{field}' must not parse"
            );
        }
        // `n_blob_bytes` is the one documented exception: absent (a sidecar written before
        // the check existed) it defaults to `None` and the check is skipped
        let mut with_len = complete.clone();
        with_len["n_blob_bytes"] = serde_json::json!(4096);
        let parsed: KvCacheManifest = serde_json::from_value(with_len.clone()).unwrap();
        assert_eq!(parsed.n_blob_bytes, Some(4096));
        with_len.as_object_mut().unwrap().remove("n_blob_bytes");
        let parsed: KvCacheManifest = serde_json::from_value(with_len).unwrap();
        assert_eq!(parsed.n_blob_bytes, None, "absent length defaults to None");
        // a garbage timestamp is unparseable too — no silent epoch fallback
        let mut broken = complete.clone();
        broken["last_used_at"] = serde_json::json!("yesterday");
        assert!(serde_json::from_value::<KvCacheManifest>(broken).is_err());
        // unknown extra fields are tolerated (a format bump is what guards the layout, not serde)
        let mut extra = complete.clone();
        extra["who_written_by_a_newer_gateway"] = serde_json::json!(true);
        assert!(serde_json::from_value::<KvCacheManifest>(extra).is_ok());
    }

    #[test]
    fn file_names_follow_the_stem_double_underscore_key_shape() {
        assert_eq!(
            slot_file_name("p0", "3f9a1c77bd2e4a01"),
            "p0__3f9a1c77bd2e4a01.slot"
        );
        assert_eq!(
            manifest_file_name("p0__3f9a1c77bd2e4a01.slot").as_deref(),
            Some("p0__3f9a1c77bd2e4a01.manifest.json")
        );
        assert_eq!(
            slot_file_name_for_manifest("p0__3f9a1c77bd2e4a01.manifest.json").as_deref(),
            Some("p0__3f9a1c77bd2e4a01.slot")
        );
    }

    #[test]
    fn config_key_of_hashes_the_resolved_fields_exactly_like_kv_cache_config_key() {
        let full = args_with(
            Some(ContextSize::T262144),
            Some("q8_0".into()),
            Some("q8_0".into()),
            Some(OnOffAutoValue::On),
        );
        assert_eq!(
            config_key_of(&full),
            kv_cache_config_key("/data0/models/m.gguf", 262144, "q8_0", "q8_0", "on", "")
        );
        // the fields outside §6 must not move the key: the group key and the KV key are
        // deliberately different identities (one restarts the process, the other names the blob)
        let mut sampling_changed = full.clone();
        sampling_changed.temp = Some(1.0);
        sampling_changed.seed = Some(42);
        assert_eq!(config_key_of(&sampling_changed), config_key_of(&full));
        // but every §6 field does
        let different_ctx = args_with(
            Some(ContextSize::T32768),
            Some("q8_0".into()),
            Some("q8_0".into()),
            Some(OnOffAutoValue::On),
        );
        assert_ne!(config_key_of(&different_ctx), config_key_of(&full));
        let no_flash_attn = args_with(
            Some(ContextSize::T262144),
            Some("q8_0".into()),
            Some("q8_0".into()),
            None,
        );
        assert_ne!(config_key_of(&no_flash_attn), config_key_of(&full));
    }

    #[test]
    fn two_spellings_of_the_same_file_hash_to_the_same_config_key() {
        // D41: `load_profiles` (`staticmodelconfig`) canonicalizes `model_path` at load time, so
        // a `..` spelling and a direct spelling converge on one string before it is hashed
        let dir = std::env::temp_dir().join(format!("mai-kvkey-canonical-{}", std::process::id()));
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let real = dir.join("m.gguf");
        std::fs::write(&real, b"").unwrap();

        let plain = std::fs::canonicalize(&real).unwrap();
        let via_dots = std::fs::canonicalize(dir.join("sub/../m.gguf")).unwrap();
        assert_eq!(plain, via_dots);

        let make = |path: std::path::PathBuf| LlamaCppConfigArgs {
            model_path: path.to_string_lossy().into_owned(),
            ..args_with(
                Some(ContextSize::T262144),
                Some("q8_0".into()),
                Some("q8_0".into()),
                Some(OnOffAutoValue::On),
            )
        };
        let a = make(plain);
        let b = make(via_dots);
        assert_eq!(config_key_of(&a), config_key_of(&b));
        assert_eq!(
            config_key_of(&a),
            kv_cache_config_key(&a.model_path, 262144, "q8_0", "q8_0", "on", "")
        );
    }

    #[test]
    fn for_save_builds_the_manifest_from_the_cfg_fields_and_the_save_facts() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-01T10:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let cfg = args_with(
            Some(ContextSize::T262144),
            Some("q8_0".into()),
            Some("q8_0".into()),
            Some(OnOffAutoValue::On),
        );
        let manifest = KvCacheManifest::for_save(
            "b11829-184f65360",
            "slot-1",
            &cfg,
            1234,
            5678,
            4096,
            5123480576,
            now,
        );
        assert_eq!(manifest.format, KV_CACHE_MANIFEST_FORMAT);
        assert_eq!(manifest.llama_build, "b11829-184f65360");
        assert_eq!(manifest.profile, "slot-1");
        assert_eq!(manifest.model_path, "/data0/models/m.gguf");
        assert_eq!(manifest.model_bytes, 1234);
        assert_eq!(manifest.model_mtime_ns, 5678);
        assert_eq!(manifest.ctx_size, 262144);
        assert_eq!(manifest.cache_type_k, "q8_0");
        assert_eq!(manifest.cache_type_v, "q8_0");
        assert_eq!(manifest.flash_attn, "on");
        assert_eq!(manifest.n_tokens, 4096);
        assert_eq!(manifest.n_blob_bytes, Some(5123480576));
        assert_eq!(manifest.saved_at, now);
        assert_eq!(manifest.last_used_at, now, "a save is a use (§13)");
        // the config key is exactly the key of the resolved configuration, and re-hashing
        // the manifest's own fields reproduces it (the sweep's corruption rule relies on
        // this property of every manifest this code writes)
        assert_eq!(manifest.config_key, config_key_of(&cfg));
        assert_eq!(
            manifest.config_key,
            kv_cache_config_key(
                &manifest.model_path,
                manifest.ctx_size,
                &manifest.cache_type_k,
                &manifest.cache_type_v,
                &manifest.flash_attn,
                &manifest.lora_identity(),
            )
        );
    }

    #[test]
    fn blob_name_parsing_accepts_only_what_the_gateway_writes() {
        assert_eq!(
            parse_slot_file_name("p0__3f9a1c77bd2e4a01.slot"),
            Some(("p0", "3f9a1c77bd2e4a01"))
        );
        assert_eq!(
            parse_slot_file_name("p12__0000000000000000.slot"),
            Some(("p12", "0000000000000000"))
        );
        for name in [
            "p0__3f9a1c77bd2e4a0.slot",       // 15 hex chars
            "p0__3f9a1c77bd2e4a0aa.slot",     // 17 hex chars
            "p0__3F9A1C77BD2E4A01.slot",      // uppercase never written
            "p0__3f9a1c77bd2e4g01.slot",      // not hex
            "__3f9a1c77bd2e4a01.slot",        // empty stem
            "p0__3f9a1c77bd2e4a01.slot.slot", // wrong extension position
            "p0_3f9a1c77bd2e4a01.slot",       // single underscore
            "p0__a__3f9a1c77bd2e4a01.slot",   // second separator
            "p0__3f9a1c77bd2e4a01",           // no extension
            "3f9a1c77bd2e4a01.slot",          // no separator at all
            ".slot",                          // nothing
        ] {
            assert_eq!(parse_slot_file_name(name), None, "'{name}' must not parse");
        }
    }
}
