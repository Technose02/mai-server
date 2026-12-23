//! One running engine's persistence, seen from the engine's side.
//!
//! Step **B1** of the backend-abstraction design: the gateway supplies `(slot, alias)` and the
//! policy numbers, and this type decides *which file*, *whether* that state may be restored,
//! *when* it is written and *what* is written next to it. The protocol is the same one phase 3
//! built under the gateway's roof (`docs/kv-cache-slots.md` §8/§12/§13); what moved is the owner.
//!
//! # The four rules this type is built around
//!
//! * **manifest first** (§8): the previous header is removed *before* the save POST, so an
//!   interrupted save leaves a manifest-less blob (sweep rule 1), never a blob its header
//!   misdescribes; the header is only written after the blob's length is checked against what the
//!   backend reported.
//! * **a clean slot is never written** (§13): the token count last persisted (or restored) is
//!   remembered per `(slot, config key)`; the same count again means nothing changed → no write.
//!   That is what protects the SSD from a switch loop.
//! * **`min_tokens`** (§15): a context shorter than the policy's floor is not worth a 0.5-16 GiB
//!   file.
//! * **no wall-clock timeouts** (D20): `KvSlotClient` has none, and a 16 GiB save may take
//!   minutes.
//!
//! Everything here is driven by the *slot index* (0…9) — gw-server's `Slot` type is a gateway
//! concept and never crosses into this crate.

use super::client::KvSlotClient;
use super::manifest::{config_key_of, slot_file_name};
use super::store::{
    KvCacheStore, ManifestCheck, check_manifest_for_restore, delete_blob_and_manifest,
    enforce_budget, pre_save_space_ok, remove_manifest_if_present, statfs, write_manifest_atomic,
};
use crate::LlamaCppConfigArgs;
use std::collections::HashMap;
use std::os::unix::ffi::OsStrExt;
use std::sync::{Arc, Mutex};
use tracing::{info, trace, warn};

/// What a save wrote, for whoever keeps the engine's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedSlot {
    pub n_tokens: u64,
    pub n_bytes: u64,
}

/// What a restore read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoredSlot {
    pub n_tokens: u64,
    pub n_bytes: u64,
}

/// The engine's view of one cache directory: the store it owns, the wire to its own child, the
/// policy numbers the gateway handed it, and what it last persisted.
pub struct LlamaCppSlotCache {
    store: Arc<KvCacheStore>,
    client: Arc<KvSlotClient>,
    /// every binary the catalogue can spawn with its llama.cpp build (A2c) — a header of any of
    /// them is usable, and the header of a save names *this configuration's* binary
    builds: Vec<(String, String)>,
    /// contexts shorter than this are never persisted (`--kv-cache-min-tokens`)
    min_tokens: usize,
    /// the post-save eviction budget (`--kv-cache-max-gb`)
    max_gb: u64,
    /// the configuration of the process this cache belongs to: set when a start is issued and
    /// **kept** after a stop, because the pre-stop save (graceful shutdown, the SD borrow) runs
    /// once the child is already gone
    running: Mutex<Option<Arc<LlamaCppConfigArgs>>>,
    /// the token count already on disk per (slot index, config key) — see "a clean slot is never
    /// written" above
    persisted: Mutex<HashMap<(u8, String), u64>>,
}

impl LlamaCppSlotCache {
    pub fn new(
        store: Arc<KvCacheStore>,
        client: Arc<KvSlotClient>,
        builds: Vec<(String, String)>,
        min_tokens: usize,
        max_gb: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            store,
            client,
            builds,
            min_tokens,
            max_gb,
            running: Mutex::new(None),
            persisted: Mutex::new(HashMap::new()),
        })
    }

    /// The directory this cache owns — what the child gets as `--slot-save-path`.
    pub fn dir(&self) -> &std::path::Path {
        self.store.dir()
    }

    /// Remember the configuration of a process that has just been started (or is being started).
    /// Replaces whatever ran before: the cache always describes the *current* process.
    pub fn note_running(&self, cfg: Arc<LlamaCppConfigArgs>) {
        *self.running.lock().unwrap() = Some(cfg);
    }

    /// The configuration this cache would save/restore for — `None` before the first start of this
    /// run.
    pub fn running(&self) -> Option<Arc<LlamaCppConfigArgs>> {
        self.running.lock().unwrap().clone()
    }

    /// Bytes this engine occupies on disk (`*.slot` files only — headers are noise).
    pub fn usage(&self) -> u64 {
        let mut total = 0u64;
        let Ok(entries) = std::fs::read_dir(self.store.dir()) else {
            return 0;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name
                .as_bytes()
                .ends_with(super::manifest::KV_CACHE_SLOT_EXTENSION.as_bytes())
            {
                total += entry.metadata().map(|meta| meta.len()).unwrap_or(0);
            }
        }
        total
    }

    /// The engine's view of slot 0: `(n_prompt_tokens, is_processing)`. `None` when the backend
    /// cannot be asked (it is stopped, or the endpoint is unavailable) — the gateway's KV-loss
    /// diagnostic then simply does not fire for that request.
    pub async fn slot_state(&self, _slot_index: u8) -> Option<(u64, bool)> {
        let slots = self.client.get_slots().await.ok()?;
        let slot = slots.iter().find(|slot| slot.id == 0)?;
        Some((slot.n_prompt_tokens, slot.is_processing))
    }

    /// Persist the context of `slot_index` **now**. `None` = nothing was written: nothing to save,
    /// a gate refused, or the write failed — the reason is already in the log (the engine says it,
    /// because the engine owns the decision).
    pub async fn save(&self, slot_index: u8) -> Option<SavedSlot> {
        let Some(cfg) = self.running() else {
            trace!("kv-save: this engine has no running configuration - no-op");
            return None;
        };
        let config_key = config_key_of(&cfg);
        let stem = slot_stem(slot_index);
        let filename = slot_file_name(&stem, &config_key);

        // the slot table as of *now* decides the min-tokens gate and the clean check (§15, §13)
        let slots = match self.client.get_slots().await {
            Ok(slots) => slots,
            Err(error) => {
                warn!(
                    "kv-save: GET /slots unavailable ({error}) - skipping the save for ({stem}, {config_key})"
                );
                return None;
            }
        };
        let Some(slot) = slots.iter().find(|slot| slot.id == 0) else {
            warn!(
                "kv-save: no slot 0 in the slot table - skipping the save for ({stem}, {config_key})"
            );
            return None;
        };
        if slot.n_prompt_tokens < self.min_tokens as u64 {
            trace!(
                "kv-save: slot 0 holds {} tokens (< {} min) for ({stem}, {config_key}) - not persisted",
                slot.n_prompt_tokens, self.min_tokens
            );
            return None;
        }
        if self.is_persisted(slot_index, &config_key, slot.n_prompt_tokens) {
            // a clean slot is never written (§13) — the main protection against SSD wear
            trace!(
                "kv-save: ({stem}, {config_key}) holds the {} tokens already on disk - no-op",
                slot.n_prompt_tokens
            );
            return None;
        }

        // the §13 pre-save gate: a **fresh** statfs decides (never the startup number) —
        // never start a multi-GiB write the disk cannot finish
        let dir = self.store.dir();
        match statfs(dir) {
            Ok(report) if pre_save_space_ok(&report) => {}
            Ok(report) => {
                warn!(
                    "kv-save: only {} bytes free for the cache ({} minimum) - skipping the save for ({stem}, {config_key})",
                    report.available_for_cache_bytes(),
                    super::store::MIN_FREE_BEFORE_SAVE_BYTES
                );
                return None;
            }
            Err(error) => {
                warn!(
                    "kv-save: cannot measure the store filesystem ({error}) - skipping the save for ({stem}, {config_key})"
                );
                return None;
            }
        }

        // §8 step 1 (3.6): the previous header goes **before** the save, so a save that dies
        // midway leaves a manifest-less blob (sweep rule 1). A failed removal aborts the save:
        // keeping an old header next to a blob this run is about to overwrite is exactly the
        // state §8 must not create.
        if let Err(error) = remove_manifest_if_present(dir, &filename) {
            warn!(
                "kv-save: cannot remove the previous manifest for '{filename}' ({error}) - skipping the save, the previous pair is kept"
            );
            return None;
        }
        let result = match self.client.save(0, &filename).await {
            Ok(result) => result,
            Err(error) => {
                warn!(
                    "kv-save: save of '{filename}' failed ({error}) - the request is unaffected; the previous header was removed before the save, so if the backend wrote anything the blob is now without a manifest (sweep rule 1)"
                );
                return None;
            }
        };
        // §8 step 3 (3.6): stat the blob and require the length the backend reported — a save that
        // returned success but whose file does not match is not describable by an honest header, so
        // it is left manifest-less (the old one is already gone)
        let blob_len = match std::fs::metadata(dir.join(&filename)) {
            Ok(meta) => meta.len(),
            Err(error) => {
                warn!(
                    "kv-save: blob '{filename}' cannot be stat'd after the save ({error}) - the manifest is skipped"
                );
                return None;
            }
        };
        if blob_len != result.n_bytes {
            warn!(
                "kv-save: blob '{filename}' is {} bytes, the backend reported {} - the manifest is skipped, the blob is not restorable until a later save replaces it (sweep rule 1)",
                blob_len, result.n_bytes
            );
            return None;
        }
        match self.write_save_manifest(&cfg, slot_index, &filename, result.n_tokens, result.n_bytes)
        {
            Ok(()) => {
                self.mark_persisted(slot_index, &config_key, result.n_tokens);
                info!(
                    "kv-save: wrote {} tokens ({} bytes) to '{filename}' (+ manifest) for ({stem}, {config_key})",
                    result.n_tokens, result.n_bytes
                );
                self.enforce_budget(&filename);
                Some(SavedSlot {
                    n_tokens: result.n_tokens,
                    n_bytes: result.n_bytes,
                })
            }
            Err(reason) => {
                warn!(
                    "kv-save: manifest for '{filename}' not written ({reason}) - the blob is not restorable until a later save replaces it"
                );
                None
            }
        }
    }

    /// Restore the blob of `slot_index` into slot 0. `None` = nothing restored: no blob for this
    /// configuration, a header that does not match it (the pair is deleted — it can never be
    /// restored), an unverifiable build (nothing is deleted: keeping beats deleting what cannot be
    /// matched), or a failed restore. Every outcome is logged here.
    pub async fn restore(&self, slot_index: u8) -> Option<RestoredSlot> {
        let Some(cfg) = self.running() else {
            trace!("kv-restore: this engine has no running configuration - no-op");
            return None;
        };
        let config_key = config_key_of(&cfg);
        let stem = slot_stem(slot_index);
        let dir = self.store.dir();
        let filename = slot_file_name(&stem, &config_key);
        if !dir.join(&filename).is_file() {
            trace!(
                "kv-restore: no blob '{filename}' for ({stem}, {config_key}) - proceeding with an empty slot"
            );
            return None;
        }
        // 3.3b: a header match is what makes a restore *safe*, not just possible
        let known_builds: Vec<String> =
            self.builds.iter().map(|(_, build)| build.clone()).collect();
        let manifest = match check_manifest_for_restore(dir, &filename, &known_builds, &cfg) {
            Ok(ManifestCheck::Restorable(manifest)) => manifest,
            Ok(ManifestCheck::Rejected(reason)) => {
                warn!(
                    "kv-restore: manifest for '{filename}' rejected ({reason}) - deleting blob + manifest, proceeding with an empty slot"
                );
                if let Err(error) = delete_blob_and_manifest(dir, &filename) {
                    warn!("kv-restore: could not delete '{filename}' and its manifest ({error})");
                }
                return None;
            }
            Ok(ManifestCheck::UnverifiableBuild(reason)) => {
                warn!("kv-restore: {reason} - proceeding with an empty slot");
                return None;
            }
            Err(error) => {
                warn!(
                    "kv-restore: could not check the manifest for '{filename}' ({error}) - proceeding with an empty slot, nothing deleted"
                );
                return None;
            }
        };
        match self.client.restore(0, &filename).await {
            Ok(result) => {
                // §13: a successful restore is a use — `last_used_at` is refreshed and the header
                // rewritten atomically (the 3.4 eviction keys off it)
                let mut manifest = manifest;
                manifest.last_used_at = chrono::Utc::now();
                if let Err(error) = write_manifest_atomic(dir, &filename, &manifest) {
                    warn!(
                        "kv-restore: could not refresh the manifest for '{filename}' ({error}) - the restore itself succeeded"
                    );
                }
                // the restored count is what is on disk now: a later save of an unchanged context
                // is a no-op (that is the gateway's old "the dirty flag is cleared")
                self.mark_persisted(slot_index, &config_key, result.n_tokens);
                info!(
                    "kv-restore: restored {} tokens ({} bytes) from '{filename}' for ({stem}, {config_key})",
                    result.n_tokens, result.n_bytes
                );
                Some(RestoredSlot {
                    n_tokens: result.n_tokens,
                    n_bytes: result.n_bytes,
                })
            }
            Err(error) => {
                warn!(
                    "kv-restore: restore of '{filename}' failed ({error}) - proceeding with an empty slot"
                );
                None
            }
        }
    }

    /// The §8 header of one successful save: the configuration's identity fields plus the facts
    /// about the weights **at save time** and the blob's length. `Err(reason)` — the header is
    /// skipped on purpose, never guessed at — when this run has no known build identity, the model
    /// file cannot be stat'd, or the write itself fails; the blob is then left without a header,
    /// which the sweep deletes at the next start.
    fn write_save_manifest(
        &self,
        cfg: &LlamaCppConfigArgs,
        slot_index: u8,
        filename: &str,
        n_tokens: u64,
        n_blob_bytes: u64,
    ) -> Result<(), String> {
        // the build of *this configuration's* binary (falls back to the first pinned one)
        let llama_build = self
            .builds
            .iter()
            .find(|(exe, _)| cfg.executable.as_deref() == Some(exe.as_str()))
            .map(|(_, build)| build.clone())
            .or_else(|| self.builds.first().map(|(_, build)| build.clone()));
        let Some(llama_build) = llama_build else {
            return Err(
                "this run could not read the llama.cpp build - the manifest is skipped".to_owned(),
            );
        };
        let model = std::fs::metadata(&cfg.model_path).map_err(|error| {
            format!(
                "model file '{}' cannot be stat'd ({error}) - the manifest is skipped",
                cfg.model_path
            )
        })?;
        let model_mtime_ns = model
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos() as u64)
            .ok_or_else(|| {
                format!(
                    "model file '{}' has no readable mtime - the manifest is skipped",
                    cfg.model_path
                )
            })?;
        let manifest = super::manifest::KvCacheManifest::for_save(
            &llama_build,
            &slot_stem(slot_index),
            cfg,
            model.len(),
            model_mtime_ns,
            n_tokens,
            n_blob_bytes,
            chrono::Utc::now(),
        );
        write_manifest_atomic(self.store.dir(), filename, &manifest)
            .map_err(|error| format!("cannot write the manifest ({error})"))?;
        Ok(())
    }

    /// The §13 post-save budget pass: while the directory total is over the fs-bound budget, the
    /// oldest entry (never the one just written) goes.
    fn enforce_budget(&self, just_written: &str) {
        match enforce_budget(self.store.dir(), self.max_gb, just_written) {
            Ok(report) => {
                for deletion in &report.deleted {
                    info!(
                        "kv-budget: evicted '{}' (profile {}, {} tokens, last used {} ago, {})",
                        deletion.file_name,
                        deletion.profile.as_deref().unwrap_or("unknown"),
                        deletion
                            .n_tokens
                            .map(|tokens| tokens.to_string())
                            .unwrap_or_else(|| "?".to_owned()),
                        deletion.display_age(chrono::Utc::now()),
                        deletion.display_size()
                    );
                }
                if !report.deleted.is_empty() {
                    info!("{}", report.summary_line());
                }
            }
            Err(error) => {
                warn!(
                    "kv-save: budget pass after saving '{just_written}' failed ({error}) - the save itself succeeded, the next save tries again"
                );
            }
        }
    }

    fn is_persisted(&self, slot_index: u8, config_key: &str, n_tokens: u64) -> bool {
        self.persisted
            .lock()
            .unwrap()
            .get(&(slot_index, config_key.to_owned()))
            .is_some_and(|persisted| *persisted == n_tokens)
    }

    fn mark_persisted(&self, slot_index: u8, config_key: &str, n_tokens: u64) {
        self.persisted
            .lock()
            .unwrap()
            .insert((slot_index, config_key.to_owned()), n_tokens);
    }
}

/// The file stem of one slot: `p0`…`p9`, the convention the on-disk names have always used
/// (`<stem>__<config key>.slot`). The gateway's `Slot` type spells the same thing; this crate only
/// needs the number.
pub fn slot_stem(slot_index: u8) -> String {
    format!("p{slot_index}")
}
#[cfg(test)]
mod cache_tests {
    //! The engine's save/restore protocol against a stub of llama.cpp's slot endpoints: the same
    //! shapes `client.rs` verifies, plus the file side — a save must leave a blob **and** a header
    //! that agrees with it, a clean slot must not be written at all, and a restore that cannot be
    //! trusted must delete the pair rather than hand it to the backend.

    use super::*;
    use crate::llamacpp::slotcache::manifest::{KvCacheManifest, manifest_file_name};
    use crate::{ContextSize, OnOffAutoValue};
    use http_body_util::{BodyExt, Full};
    use hyper::{
        Request, Response,
        body::{Bytes, Incoming},
        server::conn::http1,
        service,
    };
    use hyper_util::rt::TokioIo;
    use serde_json::json;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Stub {
        port: u16,
        /// every request, as `METHOD uri` — the order is the protocol
        requests: Arc<Mutex<Vec<String>>>,
        /// what `GET /slots` reports as `n_prompt_tokens`
        tokens: Arc<AtomicU64>,
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after 1970")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("llama-slotcache-{tag}-{unique}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// A model file that exists with a readable mtime — the header describes it.
    fn model_file(dir: &Path) -> PathBuf {
        let path = dir.join("m.gguf");
        std::fs::write(&path, vec![0u8; 4096]).expect("model file");
        path
    }

    fn cfg(model: &Path) -> Arc<LlamaCppConfigArgs> {
        Arc::new(LlamaCppConfigArgs {
            alias: "test-model".into(),
            executable: Some("/x/llama-server".into()),
            env: Default::default(),
            api_key: None,
            model_path: model.to_string_lossy().into_owned(),
            mmproj_path: None,
            model_draft: None,
            lora_path: None,
            lora_scale: None,
            prio: None,
            n_gpu_layers: None,
            jinja: false,
            ctx_size: Some(ContextSize::from(4096)),
            load_mode: None,
            no_warmup: false,
            flash_attn: Some(OnOffAutoValue::On),
            fit: None,
            batch_size: None,
            ubatch_size: None,
            cache_type_v: Some("q8_0".into()),
            cache_type_k: Some("q8_0".into()),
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
        })
    }

    /// The stub child: `n_prompt_tokens` from `tokens`, a save that really writes a blob of
    /// `blob_bytes` bytes into `save_dir`, and the two canned answers.
    async fn start_stub(save_dir: PathBuf, tokens: u64, blob_bytes: u64) -> Stub {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tokens = Arc::new(AtomicU64::new(tokens));
        let (server_requests, server_tokens) = (requests.clone(), tokens.clone());

        tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = listener.accept().await else {
                    break;
                };
                let (requests, tokens) = (server_requests.clone(), server_tokens.clone());
                let save_dir = save_dir.clone();
                tokio::spawn(async move {
                    let service = service::service_fn(move |req: Request<Incoming>| {
                        let (requests, tokens, save_dir) =
                            (requests.clone(), tokens.clone(), save_dir.clone());
                        async move {
                            let method = req.method().to_string();
                            let path = req.uri().path().to_owned();
                            let query = req.uri().query().unwrap_or_default().to_owned();
                            let uri = if query.is_empty() {
                                path.clone()
                            } else {
                                format!("{path}?{query}")
                            };
                            let body = req.into_body().collect().await.unwrap().to_bytes();
                            requests.lock().unwrap().push(format!("{method} {uri}"));

                            let payload = if method == "GET" && path == "/slots" {
                                json!([{
                                    "id": 0,
                                    "n_ctx": 4096,
                                    "is_processing": false,
                                    "n_prompt_tokens": tokens.load(Ordering::SeqCst),
                                }])
                            } else if method == "POST" && path == "/slots/0" {
                                let filename = serde_json::from_slice::<serde_json::Value>(&body)
                                    .ok()
                                    .and_then(|value| {
                                        value.get("filename")?.as_str().map(str::to_owned)
                                    })
                                    .unwrap_or_else(|| "unknown".to_owned());
                                let n = tokens.load(Ordering::SeqCst);
                                if query.contains("action=save") {
                                    std::fs::write(
                                        save_dir.join(&filename),
                                        vec![0u8; blob_bytes as usize],
                                    )
                                    .unwrap();
                                    json!({
                                        "id_slot": 0,
                                        "filename": filename,
                                        "n_saved": n,
                                        "n_written": blob_bytes,
                                    })
                                } else {
                                    json!({
                                        "id_slot": 0,
                                        "filename": filename,
                                        "n_restored": n,
                                        "n_read": blob_bytes,
                                    })
                                }
                            } else {
                                json!({"code": 501, "message": "no slots action"})
                            };
                            let mut response =
                                Response::new(Full::new(Bytes::from(payload.to_string())));
                            *response.status_mut() = hyper::StatusCode::OK;
                            Ok::<_, std::convert::Infallible>(response)
                        }
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(tcp), service)
                        .await;
                });
            }
        });

        Stub {
            port,
            requests,
            tokens,
        }
    }

    struct Fixture {
        cache: Arc<LlamaCppSlotCache>,
        store_dir: PathBuf,
        stub: Stub,
        model: PathBuf,
        _root: PathBuf,
    }

    async fn fixture(tag: &str, tokens: u64, blob_bytes: u64) -> Fixture {
        let root = temp_dir(tag);
        let store_dir = root.join("llama-cpp");
        let model = model_file(&root);
        let stub = start_stub(store_dir.clone(), tokens, blob_bytes).await;
        let store = Arc::new(KvCacheStore::open(&store_dir).expect("store"));
        let client = KvSlotClient::create_adapter(stub.port, None);
        let cache = LlamaCppSlotCache::new(
            store,
            client,
            vec![("/x/llama-server".to_owned(), "b12557-b94959a64".to_owned())],
            2048,
            64,
        );
        cache.note_running(cfg(&model));
        Fixture {
            cache,
            store_dir,
            stub,
            model,
            _root: root,
        }
    }

    impl Fixture {
        fn key(&self) -> String {
            config_key_of(&self.cache.running().expect("a running configuration"))
        }
        fn blob(&self) -> PathBuf {
            self.store_dir.join(slot_file_name("p1", &self.key()))
        }
        fn header(&self) -> PathBuf {
            let name = slot_file_name("p1", &self.key());
            self.store_dir
                .join(manifest_file_name(&name).expect("a blob name"))
        }
    }

    #[tokio::test]
    async fn a_save_writes_the_blob_and_its_header_and_a_second_save_is_a_no_op() {
        let fixture = fixture("save", 4096, 2048).await;
        let saved = fixture.cache.save(1).await.expect("a first save writes");
        assert_eq!(saved.n_tokens, 4096);
        assert_eq!(saved.n_bytes, 2048);
        assert_eq!(std::fs::metadata(fixture.blob()).unwrap().len(), 2048);
        let header: KvCacheManifest =
            serde_json::from_slice(&std::fs::read(fixture.header()).unwrap()).unwrap();
        assert_eq!(header.n_tokens, 4096);
        assert_eq!(header.n_blob_bytes, Some(2048));
        assert_eq!(header.llama_build, "b12557-b94959a64");
        assert_eq!(
            header.profile, "p1",
            "the header names the slot it belongs to"
        );
        assert_eq!(header.config_key, fixture.key());

        // the same token count is already on disk: nothing is written (§13)
        let before = fixture.stub.requests.lock().unwrap().len();
        assert_eq!(fixture.cache.save(1).await, None);
        assert_eq!(
            fixture.stub.requests.lock().unwrap().len(),
            before + 1,
            "only the GET /slots that proved nothing changed"
        );

        // a longer context is written again
        fixture.stub.tokens.store(5000, Ordering::SeqCst);
        assert!(fixture.cache.save(1).await.is_some());
        let _ = std::fs::remove_dir_all(&fixture._root);
    }

    #[tokio::test]
    async fn a_context_below_min_tokens_is_never_written() {
        let fixture = fixture("min", 100, 64).await;
        assert_eq!(fixture.cache.save(1).await, None);
        assert!(!fixture.blob().exists());
        // and the backend was never asked to save
        assert!(
            !fixture
                .stub
                .requests
                .lock()
                .unwrap()
                .iter()
                .any(|request| request.contains("action=save"))
        );
        let _ = std::fs::remove_dir_all(&fixture._root);
    }

    #[tokio::test]
    async fn a_header_that_disagrees_with_its_blob_is_refused_and_deleted() {
        // §8/§3.6: an interrupted save leaves a short blob under a still-valid-looking header.
        // The restore side is the only thing that can see it, and it must not hand it over.
        let fixture = fixture("short", 4096, 2048).await;
        fixture.cache.save(1).await.expect("a save");
        let name = slot_file_name("p1", &fixture.key());
        let mut manifest: KvCacheManifest =
            serde_json::from_slice(&std::fs::read(fixture.header()).unwrap()).unwrap();
        manifest.n_blob_bytes = Some(999);
        write_manifest_atomic(&fixture.store_dir, &name, &manifest).unwrap();

        assert_eq!(fixture.cache.restore(1).await, None);
        assert!(!fixture.blob().exists(), "a rejected pair is deleted");
        assert!(!fixture.header().exists());
        assert!(
            !fixture
                .stub
                .requests
                .lock()
                .unwrap()
                .iter()
                .any(|request| request.contains("action=restore")),
            "the backend is never asked to load a blob the header does not describe"
        );
        let _ = std::fs::remove_dir_all(&fixture._root);
    }

    #[tokio::test]
    async fn a_restore_brings_the_context_back_and_a_save_of_it_is_then_a_no_op() {
        let fixture = fixture("restore", 4096, 2048).await;
        fixture.cache.save(1).await.expect("a save to restore from");
        let restored = fixture
            .cache
            .restore(1)
            .await
            .expect("the blob is restorable");
        assert_eq!(restored.n_tokens, 4096);
        assert_eq!(restored.n_bytes, 2048);
        // §13: a successful restore is a use
        let header: KvCacheManifest =
            serde_json::from_slice(&std::fs::read(fixture.header()).unwrap()).unwrap();
        assert!(header.last_used_at >= header.saved_at);
        // and the restored context is what is on disk: saving it again writes nothing
        assert_eq!(fixture.cache.save(1).await, None);
        let _ = std::fs::remove_dir_all(&fixture._root);
    }

    #[tokio::test]
    async fn a_restore_of_a_foreign_build_or_unknown_blob_deletes_or_keeps_as_documented() {
        let fixture = fixture("reject", 4096, 2048).await;
        // no blob at all: nothing happens, nothing is deleted
        assert_eq!(fixture.cache.restore(1).await, None);

        // a blob whose header names another build: refused **and** deleted
        fixture.cache.save(1).await.expect("a save");
        let name = slot_file_name("p1", &fixture.key());
        let model = std::fs::metadata(&fixture.model).unwrap();
        let mtime = model
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let mut header = KvCacheManifest::for_save(
            "b99999-000000000",
            "p1",
            &fixture.cache.running().unwrap(),
            model.len(),
            mtime,
            4096,
            2048,
            chrono::Utc::now(),
        );
        header.config_key = fixture.key();
        write_manifest_atomic(&fixture.store_dir, &name, &header).unwrap();
        assert_eq!(fixture.cache.restore(1).await, None);
        assert!(!fixture.blob().exists(), "a rejected pair is deleted");
        let _ = std::fs::remove_dir_all(&fixture._root);
    }

    #[tokio::test]
    async fn an_unverifiable_build_deletes_nothing() {
        // this run could not read any build: the header cannot be checked, so it is kept
        let root = temp_dir("unverifiable");
        let store_dir = root.join("llama-cpp");
        let model = model_file(&root);
        let stub = start_stub(store_dir.clone(), 4096, 2048).await;
        let store = Arc::new(KvCacheStore::open(&store_dir).expect("store"));
        let client = KvSlotClient::create_adapter(stub.port, None);
        let cache = LlamaCppSlotCache::new(store, client, Vec::new(), 2048, 64);
        cache.note_running(cfg(&model));

        let name = slot_file_name("p1", &config_key_of(&cache.running().unwrap()));
        let meta = std::fs::metadata(&model).unwrap();
        let manifest = KvCacheManifest::for_save(
            "b12557-b94959a64",
            "p1",
            &cache.running().unwrap(),
            meta.len(),
            meta.modified()
                .unwrap()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64,
            4096,
            2048,
            chrono::Utc::now(),
        );
        write_manifest_atomic(&store_dir, &name, &manifest).unwrap();
        std::fs::write(store_dir.join(&name), vec![0u8; 2048]).unwrap();

        assert_eq!(cache.restore(1).await, None);
        assert!(
            store_dir.join(&name).exists(),
            "an unverifiable build keeps the blob: keeping beats deleting what cannot be matched"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn without_a_running_configuration_nothing_happens() {
        let root = temp_dir("norun");
        let store_dir = root.join("llama-cpp");
        let stub = start_stub(store_dir.clone(), 4096, 2048).await;
        let store = Arc::new(KvCacheStore::open(&store_dir).expect("store"));
        let client = KvSlotClient::create_adapter(stub.port, None);
        let cache = LlamaCppSlotCache::new(store, client, Vec::new(), 2048, 64);
        assert_eq!(cache.save(1).await, None);
        assert_eq!(cache.restore(1).await, None);
        assert!(stub.requests.lock().unwrap().is_empty(), "not even a query");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn usage_counts_the_blobs_not_the_headers() {
        let fixture = fixture("usage", 4096, 2048).await;
        assert_eq!(fixture.cache.usage(), 0);
        fixture.cache.save(1).await.expect("a save");
        assert_eq!(fixture.cache.usage(), 2048);
        let _ = std::fs::remove_dir_all(&fixture._root);
    }
}
