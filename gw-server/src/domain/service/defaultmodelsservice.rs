use crate::domain::ports::{
    ActivationError, LlamaCppControllerOutPort, ModelLoaderOutPort, ModelsServiceInPort,
    PoolBorrow, RequestCancel,
};
use crate::domain::slot::Slot;
use async_trait::async_trait;
use inference_backends::{
    ContextSize, LlamaCppConfigArgs, LlamaCppProcessState, LlamaCppRunConfig,
    llamacpp::slotcache::{KvCacheManifest, KvSlotClient, SlotInfo, config_key_of, slot_file_name},
};
use staticmodelconfig::{ContextSizeAwareAlias, ModelList};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};
use tracing::{error, info, trace, warn};

/// The KV-cache identity state of the single LLM slot (design §9, §13), kept next to the
/// process state. **3.2d acts on it**: the §9 case table in
/// `ensure_requested_languagemodel_is_served` reads these to save/restore:
///
/// * `current_slot` — the profile whose context the running slot holds (`None` until the
///   first served request records one).
/// * `last_known_cfg` — the configuration of a backend the process state no longer carries:
///   set when a model switch is about to stop the running backend, cleared once a requested
///   configuration is served again.
/// * `dirty` — a flag per `(profile, config_key)`, starting `false` (§13): set when a chat
///   request is forwarded to the slot, cleared on a successful save (3.2). A clean slot is
///   never written — the main protection against SSD wear.
/// * `last_n_prompt_tokens` — the slot's `n_prompt_tokens` as last observed per
///   `(profile, config_key)` (C1b, 2026-10-29): a decrease between observations is a WARN —
///   a divergence (`seq_rm`) or an eviction discarded the prefix since the last request.
#[derive(Debug, Default)]
pub struct KvSlotState {
    pub current_slot: Option<Slot>,
    pub last_known_cfg: Option<Arc<LlamaCppConfigArgs>>,
    pub dirty: HashMap<(Slot, String), bool>,
    pub last_n_prompt_tokens: HashMap<(Slot, String), u64>,
    /// The alias the **chat route** converses with (D44). `None` until the first chat request,
    /// which resolves to `DEFAULT_LLM`. Only the chat route writes it; API routes read it as
    /// their model-less fallback and never touch it (D45) — that is why the running process no
    /// longer selects the model for a model-less request.
    pub chat_model_alias: Option<String>,
}

impl KvSlotState {
    /// The profile whose context the running slot holds, from the moment its configuration is
    /// served.
    fn set_current_slot(&mut self, profile: Slot) {
        self.current_slot = Some(profile);
    }

    /// Record the alias the chat route served (`None` never happens: the route resolves a value
    /// before it activates, so a successful activation always has one).
    fn set_chat_model_alias(&mut self, alias: String) {
        self.chat_model_alias = Some(alias);
    }

    /// Drop a tracked alias that no longer resolves (agent file removed/renamed): without this a
    /// deleted agent would pin every model-less chat request to `503` with no escape but a
    /// hand-typed `/model` (P5.2, validation-on-read).
    fn forget_chat_model_alias(&mut self) {
        self.chat_model_alias = None;
    }

    /// A model switch is about to stop the running backend, after which the process state no
    /// longer carries its configuration — remember it for the pre-stop save (design §9).
    fn remember_config(&mut self, config: Arc<LlamaCppConfigArgs>) {
        self.last_known_cfg = Some(config);
    }

    /// The requested configuration is served again: the process state carries it, so the
    /// remembered one is dropped.
    fn forget_config(&mut self) {
        self.last_known_cfg = None;
    }

    /// A chat request was forwarded to the slot under this profile and configuration key
    /// (§13). Idempotent — repeating requests keep the flag set until a save clears it (3.2).
    fn mark_dirty(&mut self, profile: Slot, config_key: &str) {
        self.dirty.insert((profile, config_key.to_owned()), true);
    }

    /// The slot's context left with the backend: a stop that already saved it (the SD borrow, P6.1) or
    /// a plain stop. There is no running configuration to remember and no profile whose context the
    /// slot holds, so a later request reloads and restores the blob from disk instead of re-saving a
    /// stale claim (D51 item 5, “clear the claims on the stop”).
    fn clear_claims(&mut self) {
        self.current_slot = None;
        self.last_known_cfg = None;
    }
}

pub struct DefaultModelsService {
    llamacpp_languagemodel_controller: Arc<dyn LlamaCppControllerOutPort>,
    llamacpp_embeddingmodel_controller: Arc<dyn LlamaCppControllerOutPort>,
    model_loader: Arc<dyn ModelLoaderOutPort>,
    parallel: u8,
    threads: i8,
    threads_batch: i8,
    environment_args: Arc<HashMap<String, String>>,
    cached_model_list: OnceLock<Arc<ModelList>>,
    /// the KV-cache identity state (design §9, §13); 3.1 records, 3.2 acts on it
    kv_state: Arc<std::sync::Mutex<KvSlotState>>,
    /// the slot client for `GET /slots` (C1b observation, 3.2 save/restore) — `None` when
    /// persistence is off for this run (`slot_save_path: None`, D30)
    kv_slot_client: Option<Arc<KvSlotClient>>,
    /// whether KV-cache persistence is enabled for this run (`slot_save_path: Some`, D30):
    /// `false` makes `save_kv`/`restore_kv` no-ops (3.2c)
    kv_persistence_enabled: bool,
    /// the canonical KV-cache directory (D30): `restore_kv` only hands a blob to the backend
    /// when this directory actually contains it (3.2c)
    kv_store_dir: Option<PathBuf>,
    /// contexts shorter than this many tokens are never persisted (`KvCacheConfig.min_tokens`)
    kv_min_tokens: usize,
    /// the `--kv-cache-max-gb` flag as configured (3.4): the post-save eviction works against
    /// `effective_budget_gib(max_gb)` of a **fresh** statfs, never this number alone
    kv_max_gb: u64,
    /// the identity of the llama.cpp build this run spawns (`b<build>-<commit>`), the
    /// manifest's `llama_build` field (3.3a) — `None` when the binary did not answer
    /// `--version`, in which case no manifest is written (never guessed at)
    /// `(executable, build identity)` for every binary this run can spawn. A save records the build
    /// of the binary the configuration names; a restore accepts any build in this list (A2c).
    kv_llama_builds: Vec<(String, String)>,
    /// the activation lock for the single LLM slot (D40): switch detection, the wait for the
    /// wanted configuration and the KV-state update run under it, so concurrent requests for
    /// different models serialize on the one slot instead of cancelling each other's loads
    activation_lock: Arc<tokio::sync::Mutex<()>>,
    /// Serializes *chat* resolution + activation + record (P5.2). The chat route is the only
    /// writer of `chat_model_alias`, so this lock is what makes "tracked alias" and "served
    /// configuration" impossible to desynchronize between two concurrent chat requests. It is
    /// always taken *before* `activation_lock` (never the other way round), so no cycle.
    chat_lock: Arc<tokio::sync::Mutex<()>>,
}

/// P5.6: the on-disk form of the tracked chat model (`<kv-dir>/chat_model.json`).
#[derive(serde::Serialize, serde::Deserialize)]
struct ChatModelFile {
    alias: String,
}

impl DefaultModelsService {
    /// P5.6: the on-disk form of the tracked chat model. It lives in the KV store directory
    /// under a name the §12 sweep structurally ignores — the sweep matches only `*.slot` /
    /// `*.manifest.json` (byte-level suffixes), never `chat_model.json`.
    const CHAT_MODEL_FILE: &'static str = "chat_model.json";

    /// P5.6: the tracked chat model survives a restart. Only a name that **still resolves** is
    /// adopted: a file left behind by a renamed/retired agent must not pin the fallback — it is
    /// left in place and overwritten by the first successful chat activation.
    pub async fn restore_persisted_chat_model(&self) {
        let Some(dir) = self
            .kv_store_dir
            .as_ref()
            .filter(|_| self.kv_persistence_enabled)
        else {
            return;
        };
        let path = dir.join(Self::CHAT_MODEL_FILE);
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(_) => return,
        };
        let alias: String = match serde_json::from_str::<ChatModelFile>(&raw) {
            Ok(file) => file.alias,
            Err(_) => {
                warn!("persisted chat model file is not valid - ignoring it");
                return;
            }
        };
        if self
            .model_loader
            .get_model_configuration(&alias)
            .await
            .is_ok()
        {
            self.kv_state
                .lock()
                .unwrap()
                .set_chat_model_alias(alias.clone());
            info!("chat model restored from the persisted state: '{alias}'");
        } else {
            warn!("persisted chat model '{alias}' no longer resolves - starting from the default");
        }
    }

    /// P5.6: write the tracked chat model so the next start restores it. tmp + rename, the same
    /// durability pattern as the manifest sidecar. A failed write loses persistence for this
    /// activation only — the in-memory state is already set.
    fn persist_chat_model(&self, alias: &str) {
        let Some(dir) = self
            .kv_store_dir
            .as_ref()
            .filter(|_| self.kv_persistence_enabled)
        else {
            return;
        };
        let path = dir.join(Self::CHAT_MODEL_FILE);
        let tmp = dir.join(format!("{}.tmp", Self::CHAT_MODEL_FILE));
        match serde_json::to_vec_pretty(&ChatModelFile {
            alias: alias.to_owned(),
        }) {
            Ok(bytes) => {
                if let Err(e) =
                    std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, &path))
                {
                    warn!("persisted chat model not written: {e}");
                }
            }
            Err(e) => warn!("persisted chat model not serialized: {e}"),
        }
    }

    /// P5.6: the tracked alias is gone (it no longer resolves) — the file must not outlive it,
    /// or the next start would warn about a name this start already gave up.
    fn forget_persisted_chat_model(&self) {
        let Some(dir) = self
            .kv_store_dir
            .as_ref()
            .filter(|_| self.kv_persistence_enabled)
        else {
            return;
        };
        let _ = std::fs::remove_file(dir.join(Self::CHAT_MODEL_FILE));
    }

    /// Stops a running embeddings backend so an LLM request gets the whole pool (D65).
    ///
    /// Called from the LLM activation path *before* anything is started, which is the only order that
    /// matters: the memory guard evaluates `MemAvailable` at spawn time, so an embeddings backend that
    /// is torn down later would have been paid for twice (once in its own footprint, once in the
    /// guard's shortfall). `Starting`/`Running` are stopped; `Stopped`/`Stopping` are left alone — a
    /// stop of a stop is noise, and `Stopping` means someone else already decided.
    async fn stop_embeddings_for_llm(&self) {
        let state = self
            .llamacpp_embeddingmodel_controller
            .get_llamacpp_state()
            .await;
        if matches!(
            state,
            LlamaCppProcessState::Running(_) | LlamaCppProcessState::Starting(_)
        ) {
            info!(
                "stopping the embeddings backend before the LLM request - embeddings never share the pool with a prompt"
            );
            self.llamacpp_embeddingmodel_controller
                .stop_llamacpp_process()
                .await;
        }
    }

    pub fn create_service(
        llamacpp_languagemodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        llamacpp_embeddingmodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        model_loader: Arc<dyn ModelLoaderOutPort>,
        parallel: u8,
        threads: i8,
        threads_batch: i8,
        environment_args: HashMap<String, String>,
        kv_slot_client: Option<Arc<KvSlotClient>>,
        kv_persistence_enabled: bool,
        kv_store_dir: Option<PathBuf>,
        kv_min_tokens: usize,
        kv_max_gb: u64,
        kv_llama_builds: Vec<(String, String)>,
    ) -> Arc<DefaultModelsService> {
        Arc::new(Self {
            llamacpp_languagemodel_controller,
            llamacpp_embeddingmodel_controller,
            model_loader,
            parallel,
            threads,
            threads_batch,
            environment_args: Arc::new(environment_args),
            cached_model_list: OnceLock::new(),
            kv_state: Arc::new(std::sync::Mutex::new(KvSlotState::default())),
            kv_slot_client,
            kv_persistence_enabled,
            kv_store_dir,
            kv_min_tokens,
            kv_max_gb,
            kv_llama_builds,
            activation_lock: Arc::new(tokio::sync::Mutex::new(())),
            chat_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// The chat model as it stands, validated (P5.2). Does **not** take `chat_lock`: the write
    /// path (`ensure_chat_model_is_served`) holds it and calls this, so taking it here would
    /// deadlock. Everything else may call it freely.
    async fn resolve_chat_model(&self) -> String {
        let tracked = { self.kv_state.lock().unwrap().chat_model_alias.clone() };
        if let Some(alias) = tracked {
            if self
                .model_loader
                .get_model_configuration(&alias)
                .await
                .is_ok()
            {
                return alias;
            }
            warn!(
                "tracked chat model '{alias}' no longer resolves (agent removed or renamed) - dropping it and falling back to the default"
            );
            self.kv_state.lock().unwrap().forget_chat_model_alias();
            self.forget_persisted_chat_model();
        }
        self.get_default_languagemodel_alias()
    }

    fn create_run_config_from_args_and_current_state(
        &self,
        llamacpp_config_args: Arc<LlamaCppConfigArgs>,
    ) -> LlamaCppRunConfig {
        // A2: the deployment's environment first, the profile's `backend.config.env` over it key by
        // key. The child therefore inherits everything the gateway has, plus whatever this one
        // configuration needs (e.g. a device pin), without a merge policy anywhere else.
        let mut env = (*self.environment_args).clone();
        for (key, value) in &llamacpp_config_args.env {
            env.insert(key.clone(), value.clone());
        }
        LlamaCppRunConfig {
            args_handle: llamacpp_config_args.clone(),
            env_handle: std::sync::Arc::new(env),
            parallel: self.parallel,
            threads: self.threads,
            threads_batch: self.threads_batch,
        }
    }

    /// Waits until `controller` serves exactly the configuration that `requested_model` resolves
    /// to.
    ///
    /// Deliberately **no wall-clock timeout**: loading a 90 GB model, prefilling a 200 k prompt
    /// and decoding may take as long as they take. The loop only gives up when something is
    /// actually broken - the name cannot be resolved, or the backend dies over and over for it
    /// (D20). D40 adds two exits on top: the state serves a *different* configuration (this
    /// request was re-targeted by a newer start - latest-wins, it bails instead of fighting),
    /// and the client's request was cancelled (`cancel`).
    async fn wait_until_served(
        &self,
        controller: &Arc<dyn LlamaCppControllerOutPort>,
        label: &str,
        requested_model: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        // a backend that dies this often in a row for the same target is broken, not slow
        const MAX_CONSECUTIVE_DEATHS: u32 = 4;
        const PROGRESS_LOG_INTERVAL: Duration = Duration::from_secs(10);
        const POLL_INTERVAL: Duration = Duration::from_millis(500);

        let start_time = std::time::Instant::now();
        let mut last_progress = start_time;
        let mut issued_start = false;
        let mut consecutive_deaths = 0_u32;

        loop {
            // D40: the client's request went away - the activation is no longer needed
            if cancel.is_cancelled() {
                warn!(
                    "waiting for {label} backend '{requested_model}' aborted - the client request was cancelled"
                );
                return Err(ActivationError::Failed);
            }

            let wanted = match self
                .model_loader
                .get_model_configuration(requested_model)
                .await
            {
                Ok(llamacpp_config_args) => {
                    self.create_run_config_from_args_and_current_state(llamacpp_config_args)
                }
                Err(()) => {
                    error!("could not retrieve a configuration for model '{requested_model}'");
                    return Err(ActivationError::Failed);
                }
            };

            let state = controller.get_llamacpp_state().await;

            // D68: a **deliberate refusal** is not a crash. A *structural* one (the shape that loses
            // the device, a declaration below the weights, a port that is taken) will refuse again
            // identically, so stop on the first one and carry its reason out to the client. A
            // *transient* one — `MemAvailable` short right after the previous backend was killed, whose
            // ~29 GiB are still being handed back to the kernel (measured: 83 ms later the number is
            // 29 GiB higher) — is retried within the same budget as a crash spiral, and the client gets
            // the reason if it stays refused.
            let mut refused_retryably = false;
            if let Some((refused_config, reason, retryable)) = controller.read_refusal().await
                && refused_config == wanted
            {
                if !retryable {
                    error!(
                        "{label} backend for '{requested_model}' refused to start - not retrying: {reason}"
                    );
                    return Err(ActivationError::Refused(reason));
                }
                consecutive_deaths += 1;
                if consecutive_deaths >= MAX_CONSECUTIVE_DEATHS {
                    error!(
                        "{label} backend for '{requested_model}' refused to start {consecutive_deaths} times in a row - giving up: {reason}"
                    );
                    return Err(ActivationError::Refused(reason));
                }
                info!(
                    "{label} backend for '{requested_model}' refused for now ({consecutive_deaths}/{MAX_CONSECUTIVE_DEATHS}), retrying: {reason}"
                );
                refused_retryably = true;
            }

            // Readiness is decided by the *process configuration*, never by the alias string:
            // two names can share one process (thinking variants, bare name vs `-max`, …). Since D75
            // that is a group-key comparison, so a name whose alias differs from the running one is
            // served without a reload instead of waiting for a restart that would never match.
            if let LlamaCppProcessState::Running(running_config) = &state
                && running_config.args_handle.group_key() == wanted.args_handle.group_key()
            {
                if running_config.args_handle.alias != wanted.args_handle.alias {
                    info!(
                        "backend serves '{}' already - '{}' is the same configuration group, no restart",
                        running_config.args_handle.alias, wanted.args_handle.alias
                    );
                }
                return Ok(());
            }

            // D40: a newer start re-targeted this slot while this request was waiting - the
            // state now serves a *different* configuration. The later request owns the slot
            // (latest-wins); re-issuing this start would cancel its load, so this request
            // bails and the client may retry against the current configuration.
            if issued_start {
                if let LlamaCppProcessState::Running(running) = &state
                    && running.args_handle.group_key() != wanted.args_handle.group_key()
                {
                    warn!(
                        "{label} backend for '{requested_model}' was re-targeted to '{}' while this request was waiting - bailing (latest-wins)",
                        running.args_handle.alias
                    );
                    return Err(ActivationError::Failed);
                }
            }

            // the crash-spiral guard: a retryable refusal already counted this attempt above
            if issued_start && matches!(&state, LlamaCppProcessState::Stopped) && !refused_retryably
            {
                consecutive_deaths += 1;
                if consecutive_deaths >= MAX_CONSECUTIVE_DEATHS {
                    error!(
                        "{label} backend for '{requested_model}' died {consecutive_deaths} times in a row - giving up"
                    );
                    return Err(ActivationError::Failed);
                }
                warn!(
                    "{label} backend for '{requested_model}' died, restarting ({consecutive_deaths}/{MAX_CONSECUTIVE_DEATHS})"
                );
            }

            if last_progress.elapsed() >= PROGRESS_LOG_INTERVAL {
                info!(
                    "waiting for {label} backend '{requested_model}' for {}s (state: {state:?})",
                    start_time.elapsed().as_secs()
                );
                last_progress = std::time::Instant::now();
            }

            controller.start_llamacpp_process(wanted).await;
            issued_start = true;
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// Saves the slot's KV blob for `(profile, cfg)` (design §9, phase 3.2c; called from the
    /// §9 case table in 3.2d). A no-op when persistence is disabled for this
    /// run (D30), `profile` is `None`, the `(profile, config key)` dirty flag is not set
    /// (a clean slot is never written — the main protection against SSD wear), or the slot
    /// holds fewer than `min_tokens` tokens. The slot table is read with `GET /slots` right
    /// before deciding; an unavailable endpoint skips the save (log once, §15). The blob is
    /// `slot_file_name(stem, key)` in the backend's save directory, `id_slot` always 0.
    /// No wall-clock timeouts (D20): the client has none. §8 write protocol (3.6): the
    /// previous sidecar is deleted **before** the save, so an interrupted save leaves a
    /// manifest-less blob (sweep rule 1), never a blob its sidecar misdescribes; after a
    /// successful save the blob is stat'd and its length must equal the response's
    /// `n_bytes` before the manifest is written. On success the dirty flag is cleared; on
    /// failure the request is unaffected and the flag stays set (a failed save has already
    /// removed the sidecar — if the backend wrote anything, the blob is now manifest-less).
    async fn save_kv(&self, profile: Option<Slot>, cfg: &Arc<LlamaCppConfigArgs>) {
        if !self.kv_persistence_enabled {
            trace!("kv-save: persistence disabled for this run - no-op");
            return;
        }
        let Some(profile) = profile else {
            trace!("kv-save: no profile to save for - no-op");
            return;
        };
        let Some(client) = &self.kv_slot_client else {
            // `enabled` implies the client exists (D30) — defensive no-op either way
            trace!("kv-save: no slot client - no-op");
            return;
        };
        let Some(store_dir) = &self.kv_store_dir else {
            // `enabled` implies the directory exists (D30) — defensive no-op either way
            trace!("kv-save: no store directory - no-op");
            return;
        };
        let config_key = config_key_of(cfg);
        {
            let kv_state = self.kv_state.lock().unwrap();
            if !kv_state
                .dirty
                .get(&(profile, config_key.clone()))
                .copied()
                .unwrap_or(false)
            {
                // a clean slot is never written (§13)
                trace!("kv-save: ('{profile}', {config_key}) is not dirty - no-op");
                return;
            }
        }
        // the slot table as of *now* decides the min-tokens gate (§15)
        let slots = match client.get_slots().await {
            Ok(slots) => slots,
            Err(error) => {
                warn!(
                    "kv-save: GET /slots unavailable ({error}) - skipping the save for ('{profile}', {config_key})"
                );
                return;
            }
        };
        let Some(slot) = slots.iter().find(|s| s.id == 0) else {
            warn!(
                "kv-save: no slot 0 in the slot table - skipping the save for ('{profile}', {config_key})"
            );
            return;
        };
        if slot.n_prompt_tokens < self.kv_min_tokens as u64 {
            trace!(
                "kv-save: slot 0 holds {} tokens (< {} min) for ('{profile}', {config_key}) - not persisted",
                slot.n_prompt_tokens, self.kv_min_tokens
            );
            return;
        }
        // the §13 pre-save gate: a **fresh** statfs decides (never the startup number) —
        // never start a multi-GiB write the disk cannot finish
        match inference_backends::llamacpp::slotcache::statfs(store_dir) {
            Ok(report) if inference_backends::llamacpp::slotcache::pre_save_space_ok(&report) => {}
            Ok(report) => {
                warn!(
                    "kv-save: only {} bytes free for the cache ({} minimum) - skipping the save for ('{profile}', {config_key})",
                    report.available_for_cache_bytes(),
                    inference_backends::llamacpp::slotcache::MIN_FREE_BEFORE_SAVE_BYTES
                );
                return;
            }
            Err(error) => {
                warn!(
                    "kv-save: cannot measure the store filesystem ({error}) - skipping the save for ('{profile}', {config_key})"
                );
                return;
            }
        }
        let filename = slot_file_name(profile.file_stem(), &config_key);
        // §8 step 1 (3.6): the previous sidecar goes **before** the save, so a save that
        // dies midway leaves a manifest-less blob (sweep rule 1) — never a partial blob
        // under the previous, still-valid-looking manifest. A failed removal aborts the
        // save: keeping an old sidecar next to a blob this run is about to overwrite is
        // exactly the state §8 must not create.
        if let Err(error) = inference_backends::llamacpp::slotcache::remove_manifest_if_present(
            store_dir, &filename,
        ) {
            warn!(
                "kv-save: cannot remove the previous manifest for '{filename}' ({error}) - skipping the save, the previous pair is kept, the dirty flag stays set"
            );
            return;
        }
        match client.save(0, &filename).await {
            Ok(result) => {
                // §8 step 3 (3.6): stat the blob and require the length the backend reported —
                // a save that returned success but whose file does not match is not
                // describable by an honest manifest, so it is left manifest-less (the sidecar
                // is already gone) and the dirty flag stays set until a later save replaces
                // the blob (sweep rule 1)
                let blob_len = match std::fs::metadata(store_dir.join(&filename)) {
                    Ok(meta) => meta.len(),
                    Err(error) => {
                        warn!(
                            "kv-save: blob '{filename}' cannot be stat'd after the save ({error}) - the manifest is skipped, the dirty flag stays set"
                        );
                        return;
                    }
                };
                if blob_len != result.n_bytes {
                    warn!(
                        "kv-save: blob '{filename}' is {} bytes, the backend reported {} - the manifest is skipped, the blob is not restorable until a later save replaces it (sweep rule 1), the dirty flag stays set",
                        blob_len, result.n_bytes
                    );
                    return;
                }
                // §8 write protocol: the fresh manifest lands via `.tmp` + `rename` (atomic).
                // A save that succeeded but cannot be described by a manifest is not
                // restorable (sweep rule 1), so the dirty flag stays set until a later save
                // can replace the blob.
                match self.write_save_manifest(
                    profile,
                    &filename,
                    cfg,
                    result.n_tokens,
                    result.n_bytes,
                ) {
                    Ok(()) => {
                        self.kv_state
                            .lock()
                            .unwrap()
                            .dirty
                            .insert((profile, config_key.clone()), false);
                        info!(
                            "kv-save: wrote {} tokens ({} bytes) to '{filename}' (+ manifest) for ('{profile}', {config_key}) - the dirty flag is cleared",
                            result.n_tokens, result.n_bytes
                        );
                        // the §13 post-save budget pass: while the directory total is over the
                        // fs-bound budget, the oldest entry (never the one just written) goes
                        match inference_backends::llamacpp::slotcache::enforce_budget(
                            store_dir,
                            self.kv_max_gb,
                            &filename,
                        ) {
                            Ok(report) => {
                                for deletion in &report.deleted {
                                    info!(
                                        "kv-budget: evicted '{}' (profile {}, {} tokens, last used {} ago, {})",
                                        deletion.file_name,
                                        deletion.profile.as_deref().unwrap_or("unknown"),
                                        deletion
                                            .n_tokens
                                            .map(|t| t.to_string())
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
                                    "kv-save: budget pass after saving '{filename}' failed ({error}) - the save itself succeeded, the next save tries again"
                                );
                            }
                        }
                    }
                    Err(reason) => {
                        warn!(
                            "kv-save: manifest for '{filename}' not written ({reason}) - the blob is not restorable until a later save replaces it, the dirty flag stays set"
                        );
                    }
                }
            }
            Err(error) => {
                warn!(
                    "kv-save: save of '{filename}' failed ({error}) - the request is unaffected; the previous sidecar was removed before the save, so if the backend wrote anything the blob is now without a manifest (sweep rule 1), the dirty flag stays set"
                );
            }
        }
    }

    /// Saves the running slot's context before the backends are stopped (design §14, 3.5).
    /// Called from the `/stop` short-circuit *before* the two manager stops, so a manual
    /// stop does not silently drop the current context. Under the 3.2b activation lock:
    /// the process state is read, and for a `Running`/`Starting` configuration the slot is
    /// handed to `save_kv(current_slot, cfg)` — inheriting the 3.2c no-op branches
    /// (persistence off, no profile, clean slot, below `min_tokens`). `Stopped`/nothing
    /// known → no-op. Best-effort: a failed save logs inside `save_kv` and the stop
    /// proceeds.
    async fn save_current_before_stop_impl(&self) {
        let _activation = self.activation_lock.lock().await;
        let state = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await;
        let cfg = match &state {
            LlamaCppProcessState::Running(cfg) | LlamaCppProcessState::Starting(cfg) => {
                cfg.args_handle.clone()
            }
            _ => {
                trace!("kv-stop: the LLM slot is not running - nothing to save");
                return;
            }
        };
        let profile = self.kv_state.lock().unwrap().current_slot;
        self.save_kv(profile, &cfg).await;
    }

    /// The §8 write protocol after a successful save (3.3a, reordered in 3.6): stat the model
    /// file and write the fresh manifest to `<sidecar>.tmp` then `rename` it into place
    /// (atomic on the store filesystem). The previous sidecar was already removed **before**
    /// the save by `save_kv` (step 1 — a half-written blob must never have a manifest). The
    /// manifest records the blob's length (`n_blob_bytes`, the response's `n_bytes`).
    /// `Err(reason)` — the manifest is skipped on purpose, never guessed at — when this run
    /// has no known build identity, the model file cannot be stat'd, or the write itself
    /// fails; the blob is then left without a manifest, which the sweep deletes at the next
    /// start.
    fn write_save_manifest(
        &self,
        profile: Slot,
        filename: &str,
        cfg: &LlamaCppConfigArgs,
        n_tokens: u64,
        n_blob_bytes: u64,
    ) -> Result<(), String> {
        let Some(store_dir) = &self.kv_store_dir else {
            return Err("no store directory for this run".to_owned());
        };
        // the build of *this configuration's* binary (falls back to the first known one)
        let llama_build = self
            .kv_llama_builds
            .iter()
            .find(|(exe, _)| cfg.executable.as_deref() == Some(exe.as_str()))
            .map(|(_, build)| build.clone())
            .or_else(|| self.kv_llama_builds.first().map(|(_, b)| b.clone()));
        let Some(llama_build) = llama_build else {
            return Err(
                "this run could not read the llama.cpp build - the manifest is skipped".to_owned(),
            );
        };
        // the manifest is honest about the weights at save time
        let model = std::fs::metadata(&cfg.model_path).map_err(|error| {
            format!(
                "model file '{}' cannot be stat'd ({error}) - the manifest is skipped",
                cfg.model_path
            )
        })?;
        let model_mtime_ns = model
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .ok_or_else(|| {
                format!(
                    "model file '{}' has no readable mtime - the manifest is skipped",
                    cfg.model_path
                )
            })?;
        let manifest = KvCacheManifest::for_save(
            &llama_build,
            profile.url_name(),
            cfg,
            model.len(),
            model_mtime_ns,
            n_tokens,
            n_blob_bytes,
            chrono::Utc::now(),
        );
        inference_backends::llamacpp::slotcache::write_manifest_atomic(
            store_dir, filename, &manifest,
        )
        .map_err(|error| format!("cannot write the manifest ({error})"))?;
        Ok(())
    }

    /// Restores the blob `<stem>__<key>.slot` into slot 0 for `(profile, cfg)` (design §9,
    /// phase 3.2c; called from the §9 case table in 3.2d). A no-op when
    /// persistence is disabled for this run (D30) or the canonical directory holds no blob
    /// for this `(profile, config key)` — a first-use profile simply proceeds with an empty
    /// slot. 3.3b: a present blob is restored only when its manifest matches the
    /// configuration being restored — missing/corrupt/mismatched logs, deletes blob +
    /// manifest and proceeds empty (design §9); an unverifiable build skips without
    /// deleting. A successful restore refreshes `last_used_at` and rewrites the sidecar
    /// atomically (§13; the 3.4 eviction keys off it) — a failed restore is not a use.
    /// `id_slot` is always 0. No wall-clock timeouts (D20): the client has none.
    async fn restore_kv(&self, profile: Slot, cfg: &Arc<LlamaCppConfigArgs>) {
        if !self.kv_persistence_enabled {
            trace!("kv-restore: persistence disabled for this run - no-op");
            return;
        }
        let Some(client) = &self.kv_slot_client else {
            // `enabled` implies the client exists (D30) — defensive no-op either way
            trace!("kv-restore: no slot client - no-op");
            return;
        };
        let Some(store_dir) = &self.kv_store_dir else {
            trace!("kv-restore: no store directory - no-op");
            return;
        };
        let config_key = config_key_of(cfg);
        let filename = slot_file_name(profile.file_stem(), &config_key);
        if !store_dir.join(&filename).is_file() {
            trace!(
                "kv-restore: no blob '{filename}' for ('{profile}', {config_key}) - proceeding with an empty slot"
            );
            return;
        }
        // 3.3b: a manifest match is what makes a restore *safe*, not just possible
        let manifest = match inference_backends::llamacpp::slotcache::check_manifest_for_restore(
            store_dir,
            &filename,
            &self
                .kv_llama_builds
                .iter()
                .map(|(_, b)| b.clone())
                .collect::<Vec<_>>(),
            cfg,
        ) {
            Ok(inference_backends::llamacpp::slotcache::ManifestCheck::Restorable(manifest)) => {
                manifest
            }
            Ok(inference_backends::llamacpp::slotcache::ManifestCheck::Rejected(reason)) => {
                warn!(
                    "kv-restore: manifest for '{filename}' rejected ({reason}) - deleting blob + manifest, proceeding with an empty slot"
                );
                if let Err(error) =
                    inference_backends::llamacpp::slotcache::delete_blob_and_manifest(
                        store_dir, &filename,
                    )
                {
                    warn!("kv-restore: could not delete '{filename}' and its manifest ({error})");
                }
                return;
            }
            Ok(inference_backends::llamacpp::slotcache::ManifestCheck::UnverifiableBuild(
                reason,
            )) => {
                warn!("kv-restore: {reason} - proceeding with an empty slot");
                return;
            }
            Err(error) => {
                warn!(
                    "kv-restore: could not check the manifest for '{filename}' ({error}) - proceeding with an empty slot, nothing deleted"
                );
                return;
            }
        };
        match client.restore(0, &filename).await {
            Ok(result) => {
                // §13: a successful restore is a use — `last_used_at` is refreshed and the
                // sidecar rewritten atomically (the 3.4 eviction keys off it)
                let mut manifest = manifest;
                manifest.last_used_at = chrono::Utc::now();
                if let Err(error) = inference_backends::llamacpp::slotcache::write_manifest_atomic(
                    store_dir, &filename, &manifest,
                ) {
                    warn!(
                        "kv-restore: could not refresh the manifest for '{filename}' ({error}) - the restore itself succeeded"
                    );
                }
                info!(
                    "kv-restore: restored {} tokens ({} bytes) from '{filename}' for ('{profile}', {config_key})",
                    result.n_tokens, result.n_bytes
                );
            }
            Err(error) => {
                warn!(
                    "kv-restore: restore of '{filename}' failed ({error}) - proceeding with an empty slot"
                );
            }
        }
    }
}

#[async_trait]
impl ModelsServiceInPort for DefaultModelsService {
    async fn ensure_any_languagemodel_is_served(
        &self,
        profile: Slot,
        default_model_alias: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        match self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await
        {
            // Anything running - or on its way - is good enough. Starting the default model here
            // would kill a model that is still loading, which is exactly how two concurrent
            // requests used to end up restarting each other.
            LlamaCppProcessState::Running(_)
            | LlamaCppProcessState::Starting(_)
            | LlamaCppProcessState::Stopping(..) => Ok(()),
            LlamaCppProcessState::Stopped => {
                self.ensure_requested_languagemodel_is_served(profile, default_model_alias, cancel)
                    .await
            }
        }
    }

    async fn ensure_requested_languagemodel_is_served(
        &self,
        profile: Slot,
        requested_model: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        // D65: an embeddings backend must never be resident while an LLM request is processed. The
        // stop happens *here*, before the activation lock and therefore before the memory guard in
        // `run_backend_process` reads meminfo — otherwise the ~3 GiB (and its device buffers) would
        // still be counted against the LLM it is being vacated for. Deliberate stop: it is a plain
        // `stop_llamacpp_process`, so nothing restarts it; only a real embeddings request does, through
        // `ensure_requested_embeddingmodel_is_served`.
        self.stop_embeddings_for_llm().await;

        // phase 3: the request's profile and the configuration it resolves to drive the
        // KV-cache identity state — `current_slot`, `last_known_cfg` and the per-(profile,
        // config key) dirty flags (design §9, §13). 3.2d: the §9 case table — the matching
        // configuration does a save + restore of the profile's blob (no restart), a switch
        // saves the running configuration *before* the stop and restores after the wait.
        let wanted_cfg = self
            .model_loader
            .get_model_configuration(requested_model)
            .await
            .map_err(|()| {
                error!("could not retrieve a configuration for model '{requested_model}'");
                ActivationError::Failed
            })?;
        let config_key = config_key_of(&wanted_cfg);

        // D40: the activation block — switch detection, the wait for the wanted
        // configuration and the KV-state update — runs under the one activation lock, so
        // concurrent requests for different models serialize on the single LLM slot.
        // No deadline (D20): the lock is held as long as the load takes.
        {
            let _activation = self.activation_lock.lock().await;

            // design §9 case table, under the one activation lock (D40):
            let state = self
                .llamacpp_languagemodel_controller
                .get_llamacpp_state()
                .await;

            // **D75: the process identity is the group key, not the whole config.** `group_key`
            // deliberately excludes `--alias`/`--api-key` (D56) — two names for one configuration are
            // one process. Comparing the full struct instead made a name change (`gemma-4x` vs
            // `gemma-4x-thinking`, aliases of one agent with different payload defaults) look like a
            // model switch: measured 2026-11-16, three names of one group produced three
            // `spawning llama-server` and two kills. The alias is *not* part of the KV identity either
            // (`config_key_of` hashes model path, ctx, cache types, flash-attn), so nothing is lost by
            // serving the second name from the running process.
            if let LlamaCppProcessState::Running(running) = &state
                && running.args_handle.group_key() == wanted_cfg.group_key()
            {
                if running.args_handle.alias != wanted_cfg.alias {
                    info!(
                        "alias switch without a restart: '{}' is served by the running process for '{}' (same configuration group)",
                        wanted_cfg.alias, running.args_handle.alias
                    );
                }
                let (current_slot, same_profile) = {
                    let kv_state = self.kv_state.lock().unwrap();
                    (
                        kv_state.current_slot,
                        kv_state.current_slot == Some(profile),
                    )
                };
                if !same_profile {
                    // save the outgoing profile's context, then install the requested one
                    self.save_kv(current_slot, &running.args_handle).await;
                    self.restore_kv(profile, &running.args_handle).await;
                    self.kv_state.lock().unwrap().set_current_slot(profile);
                }
            } else {
                // a model switch is about to stop the running backend, after which the
                // process state no longer carries its configuration — remember it (design
                // §9: the pre-stop save needs it). Reaching this branch means the group keys differ
                // (an alias-only change returns above, D75).
                if let LlamaCppProcessState::Running(running) = &state
                    && running.args_handle.group_key() != wanted_cfg.group_key()
                {
                    let mut kv_state = self.kv_state.lock().unwrap();
                    kv_state.remember_config(running.args_handle.clone());
                    trace!(
                        "kv-state: model switch away from '{}' - remembering the running configuration",
                        running.args_handle.alias
                    );
                    // ctx-size variants of the same model are different processes: this switch
                    // is a kill + reload with the slot's KV lost, while the operator's mental
                    // model is "same model, different context" (KV-LOSS-FINDINGS C5) — say so.
                    if let Some((old_ctx, new_ctx)) =
                        ctx_variant_switch(&running.args_handle, &wanted_cfg)
                    {
                        warn!(
                            "cache-invalidating switch: '{}' -> '{}' (ctx {old_ctx} -> {new_ctx}): same model, different context size - full reload, the slot's KV is lost",
                            running.args_handle.alias, wanted_cfg.alias
                        );
                    }
                }

                // the pre-stop save (design §9): the running profile's context is written
                // *before* the stop inside the wait, using the configuration the process
                // state no longer carries
                let (save_profile, save_cfg) = {
                    let kv_state = self.kv_state.lock().unwrap();
                    (kv_state.current_slot, kv_state.last_known_cfg.clone())
                };
                if let (Some(save_profile), Some(save_cfg)) = (save_profile, save_cfg) {
                    self.save_kv(Some(save_profile), &save_cfg).await;
                }

                trace!("ensuring profile '{profile}' serves '{requested_model}'");
                self.wait_until_served(
                    &self.llamacpp_languagemodel_controller,
                    "languagemodel",
                    requested_model,
                    cancel,
                )
                .await?;

                // the wanted configuration is served — install the requested profile's context
                self.restore_kv(profile, &wanted_cfg).await;

                let mut kv_state = self.kv_state.lock().unwrap();
                kv_state.set_current_slot(profile);
                kv_state.forget_config();
            }

            // a chat request is about to be forwarded to the slot (the caller only forwards
            // on Ok) — the profile's context for this configuration is dirty from now on
            // (§13)
            self.kv_state
                .lock()
                .unwrap()
                .mark_dirty(profile, &config_key);
        }

        // C1b (2026-10-29): make KV loss on the one slot visible. The slot table as of *now*
        // is the state left behind by the previous request, so a shrunken `n_prompt_tokens`
        // names the loss that happened since the last observation, and a busy slot means a
        // second client queued on the one slot while this request was being admitted.
        if let Some(client) = &self.kv_slot_client {
            match client.get_slots().await {
                Ok(slots) => {
                    if let Some(slot) = slots.iter().find(|s| s.id == 0) {
                        let (busy, shrank) = observe_slot(
                            &mut self.kv_state.lock().unwrap(),
                            profile,
                            &config_key,
                            slot,
                        );
                        if busy {
                            warn!(
                                "slot 0 is processing while a new chat request starts for profile '{profile}' - a second client queued on the one slot; interleaved conversations discard each other's KV prefix"
                            );
                        }
                        if let Some((prev, now)) = shrank {
                            warn!(
                                "KV prefix for ('{profile}', config key {config_key}) shrank {prev} -> {now} tokens - a divergence (or eviction) discarded the cache since the last request"
                            );
                        }
                    }
                }
                Err(error) => {
                    trace!("kv-observation: GET /slots unavailable ({error}) - skipping this one")
                }
            }
        }
        Ok(())
    }

    async fn get_running_languagemodel_alias(&self) -> Option<String> {
        if let LlamaCppProcessState::Running(llamacpp_run_config) = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await
        {
            Some(llamacpp_run_config.args_handle.alias.clone())
        } else {
            None
        }
    }

    async fn get_request_defaults(
        &self,
        requested_model: &str,
    ) -> Option<inference_backends::LlamaCppRequestDefaults> {
        self.model_loader
            .get_model_configuration(requested_model)
            .await
            .ok()
            .map(|args| args.request_defaults())
    }

    fn get_default_languagemodel_alias(&self) -> String {
        let default_chat_llm = std::env::var(crate::DEFAULT_LLM_ENV)
            .ok()
            .unwrap_or(crate::DEFAULT_LLM.into());
        info!("default llm for chat is '{default_chat_llm}'");

        default_chat_llm
    }

    async fn ensure_chat_model_is_served(
        &self,
        command_alias: Option<String>,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<String, ActivationError> {
        // Resolve -> activate -> record under one lock. Only the chat route writes the tracked
        // alias, so this lock is exactly what keeps "tracked" and "served" in step (P5.2).
        let _chat = self.chat_lock.lock().await;
        let alias = match command_alias {
            Some(command) => command,
            None => self.resolve_chat_model().await,
        };
        self.ensure_requested_languagemodel_is_served(Slot::default_slot(), &alias, cancel)
            .await?;
        self.kv_state
            .lock()
            .unwrap()
            .set_chat_model_alias(alias.clone());
        self.persist_chat_model(&alias);
        info!("chat model is '{alias}'");
        Ok(alias)
    }

    async fn ensure_api_model_is_served(
        &self,
        profile: Slot,
        alias: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        if profile.is_default() {
            // cannot happen through a URL (the default profile has no segment); stated here so a
            // future caller does not turn the chat profile into an API target by accident
            warn!("API route resolved to the chat profile - serving '{alias}' there anyway");
        }
        // never records: an API request must not change what the chat converses with (D45)
        self.ensure_requested_languagemodel_is_served(profile, alias, cancel)
            .await
    }

    async fn current_chat_model(&self) -> String {
        self.resolve_chat_model().await
    }

    fn is_kv_persistence_enabled(&self) -> bool {
        self.kv_persistence_enabled
    }

    /// **P6.1 / D51 — the SD borrow.** `lock_owned` on purpose: the guard travels into the render's
    /// response body (`PoolBorrow`), because `process_prompt` returns while the job is still streaming
    /// (§29b) and a handler-scoped guard would be gone before the first image step.
    ///
    /// Order matters: save → stop both → clear the claims. The save must happen while the process is
    /// still running (it is the only place that knows the configuration the slot holds), and `save_kv`
    /// deliberately does **not** take the activation lock — this method already holds it, and tokio's
    /// mutex is not reentrant.
    async fn borrow_pool_for_render(&self) -> Result<PoolBorrow, ActivationError> {
        let guard = self.activation_lock.clone().lock_owned().await;

        let state = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await;
        let running_cfg = match &state {
            LlamaCppProcessState::Running(cfg) | LlamaCppProcessState::Starting(cfg) => {
                Some(cfg.args_handle.clone())
            }
            _ => None,
        };
        match running_cfg {
            Some(cfg) => {
                let profile = self.kv_state.lock().unwrap().current_slot;
                match profile {
                    Some(profile) => {
                        info!(
                            "stable diffusion borrows the pool: saving profile '{profile}' ('{}') before the stop - a later chat request restores it",
                            cfg.alias
                        );
                        self.save_kv(Some(profile), &cfg).await;
                    }
                    // no profile claimed the slot (nothing was conversed with since the last stop):
                    // there is no context to lose, and nothing to invent
                    None => trace!(
                        "stable diffusion borrows the pool: '{}' runs without a claimed profile - nothing to save",
                        cfg.alias
                    ),
                }
            }
            None => {
                trace!("stable diffusion borrows the pool: no LLM is running - nothing to save")
            }
        }

        // both backends release the pool (D48/D51): `sd-cli` needs all of it
        self.llamacpp_languagemodel_controller
            .stop_llamacpp_process()
            .await;
        self.llamacpp_embeddingmodel_controller
            .stop_llamacpp_process()
            .await;

        // the slot holds nothing now; the restore is lazy (the §9 case table reads the blob)
        self.kv_state.lock().unwrap().clear_claims();
        info!(
            "stable diffusion has the pool - the next chat request reloads the model and restores its context"
        );
        Ok(PoolBorrow::new(guard))
    }

    async fn ensure_requested_embeddingmodel_is_served(
        &self,
        requested_model: &str,
        cancel: &Arc<dyn RequestCancel>,
    ) -> Result<(), ActivationError> {
        self.wait_until_served(
            &self.llamacpp_embeddingmodel_controller,
            "embeddingmodel",
            requested_model,
            cancel,
        )
        .await
    }

    /// Saves the running slot's context before the backends are stopped (design §14, 3.5):
    /// the `/stop` short-circuit calls this *before* stopping both managers, so a manual
    /// stop does not silently drop the current context. Best-effort — a failed save logs
    /// and the stop proceeds.
    async fn save_current_before_stop(&self) {
        self.save_current_before_stop_impl().await
    }

    fn get_default_embeddingmodel_alias(&self) -> String {
        // D79's sibling: env-else-constant, so a deployment can point the box at another embeddings
        // agent without a rebuild (the alias must exist in the catalogue either way)
        std::env::var(crate::DEFAULT_EMBEDDINGS_ENV)
            .ok()
            .filter(|alias| !alias.trim().is_empty())
            .unwrap_or(crate::DEFAULT_EMBEDDINGS.into())
    }

    fn get_models(&self) -> Arc<ModelList> {
        let handle = self.cached_model_list.get_or_init(|| {
            let loaded_agents = self.model_loader.get_loaded_profiles();
            let mut model_list = ModelList::with_capacity(loaded_agents.len());

            for agent in loaded_agents.iter() {
                let max_ctx_size = agent.ctx_size();
                let capabilities = agent.configuration.capabilities();
                // every name the profile answers to (its own + aliases, P5.3) is advertised with the
                // same context-size suffixes, so `/v1/models` keeps listing every id a client may send
                let mut names = vec![agent.configuration.profile.clone()];
                names.extend(
                    agent
                        .configuration
                        .aliases
                        .iter()
                        .map(|alias| alias.name().to_owned()),
                );
                'inner: for ctx_size in [
                    ContextSize::T8192,
                    ContextSize::T16384,
                    ContextSize::T32768,
                    ContextSize::T65536,
                    ContextSize::T131072,
                    ContextSize::T262144,
                ] {
                    if ctx_size > max_ctx_size {
                        break 'inner;
                    }
                    for name in &names {
                        let caa = ContextSizeAwareAlias::from((name.clone(), ctx_size));
                        trace!("adding model '{}' to list", caa.alias());
                        model_list.add_agent(
                            caa.alias(),
                            capabilities.clone(),
                            &agent.meta,
                            agent.configuration.vocab_type.unwrap_or(0),
                        );
                    }
                }
            }

            Arc::new(model_list)
        });
        handle.clone()
    }

    fn get_model_names(&self) -> String {
        self.get_models().names()
    }
}

/// `(busy, shrank)` for one slot-table entry: `busy` is the slot's `is_processing` at this
/// observation (a second client on the one slot — a **bool**, not a count), `shrank` is
/// `(prev, now)` when the tracked `(profile, config_key)` prefix got shorter since the last
/// observation (a divergence / `seq_rm` discarded it). The current value is recorded either
/// way (KV-LOSS-FINDINGS C1b, D38's sibling decision of 2026-10-28).
fn observe_slot(
    kv_state: &mut KvSlotState,
    profile: Slot,
    config_key: &str,
    slot: &SlotInfo,
) -> (bool, Option<(u64, u64)>) {
    let mut shrank = None;
    if let Some(prev) = kv_state
        .last_n_prompt_tokens
        .get(&(profile, config_key.to_owned()))
    {
        if slot.n_prompt_tokens < *prev {
            shrank = Some((*prev, slot.n_prompt_tokens));
        }
    }
    kv_state
        .last_n_prompt_tokens
        .insert((profile, config_key.to_owned()), slot.n_prompt_tokens);
    (slot.is_processing, shrank)
}

/// `(old ctx, new ctx)` when `running` and `wanted` are context-size variants of the *same*
/// model — a kill + reload with the slot's KV lost, not a profile- or sampling-level switch
/// (KV-LOSS-FINDINGS C5, D38). Anything else (different model, unchanged ctx, missing ctx) is
/// not a ctx-variant switch.
fn ctx_variant_switch(
    running: &LlamaCppConfigArgs,
    wanted: &LlamaCppConfigArgs,
) -> Option<(u64, u64)> {
    if running.model_path != wanted.model_path {
        return None;
    }
    let (Some(old), Some(new)) = (running.ctx_size, wanted.ctx_size) else {
        return None;
    };
    (old != new).then(|| (u64::from(&old), u64::from(&new)))
}

#[cfg(test)]
mod kv_state_tests {
    use super::*;
    use crate::domain::ports::NeverCancelled;
    use inference_backends::{ContextSize, OnOffAutoValue};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// D65: an embeddings backend is never resident while an LLM request is processed.
    ///
    /// The stop has to happen *before* the LLM is started, because the memory guard reads meminfo at
    /// spawn time — an embeddings backend torn down later would still be counted against the model it
    /// is being vacated for. And it must be a *deliberate* stop: nothing may restart the embeddings
    /// backend on its own, only a real embeddings request (`ensure_requested_embeddingmodel_is_served`).
    #[tokio::test]
    async fn an_llm_activation_stops_the_embeddings_backend_and_never_restarts_it() {
        let cancel: Arc<dyn RequestCancel> = Arc::new(NeverCancelled);
        let emb_state = Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
            run_config(&test_args("bge-m3", "/models/bge.gguf", ContextSize::T8192)),
        )));
        let emb = TestController::new(emb_state.clone(), None, false);
        let emb_starts = emb.starts.clone();

        let model = temp_model_file("d65", 4096);
        let cfg = test_args_with_model("modelA", &model, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg),
            ))),
            Some(kv.clone()),
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg.clone())]),
        });
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv,
            KvSlotClient::create_adapter(1, None),
            temp_store_dir("d65"),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        service
            .ensure_requested_languagemodel_is_served(Slot::default_slot(), "modelA", &cancel)
            .await
            .expect("the LLM is already running, so this must succeed");

        assert!(
            matches!(*emb_state.lock().unwrap(), LlamaCppProcessState::Stopped),
            "the embeddings backend must be stopped once an LLM request is processed"
        );
        assert_eq!(
            emb_starts.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "nothing may start the embeddings backend on its own - only an embeddings request does"
        );

        // a second LLM request does not resurrect it either
        service
            .ensure_requested_languagemodel_is_served(Slot::default_slot(), "modelA", &cancel)
            .await
            .expect("still served");
        assert_eq!(emb_starts.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// ... and the lazy path still works: a real embeddings request starts it.
    #[tokio::test]
    async fn an_embeddings_request_still_starts_the_backend_lazily() {
        let cancel: Arc<dyn RequestCancel> = Arc::new(NeverCancelled);
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let emb_starts = emb.starts.clone();
        // the embeddings model must resolve, or there is nothing to start
        let emb_cfg = test_args("bge-m3", "/models/bge.gguf", ContextSize::T8192);
        let service = build_persisted_service(
            TestController::new(
                Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
                None,
                false,
            ),
            emb,
            Arc::new(TestLoader {
                configs: HashMap::from([("bge-m3".to_owned(), emb_cfg)]),
            }),
            Arc::new(std::sync::Mutex::new(KvSlotState::default())),
            KvSlotClient::create_adapter(1, None),
            temp_store_dir("d65lazy"),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        service
            .ensure_requested_embeddingmodel_is_served("bge-m3", &cancel)
            .await
            .ok();

        assert!(
            emb_starts.load(std::sync::atomic::Ordering::SeqCst) >= 1,
            "an embeddings request must load it on demand"
        );
    }

    /// A [`LlamaCppConfigArgs`] with only the identifying fields set — enough for the state
    /// transitions, which only ever look at `group_key` / `config_key_of`.
    fn test_args(alias: &str, model: &str, ctx: ContextSize) -> Arc<LlamaCppConfigArgs> {
        test_args_with_model(alias, &PathBuf::from(model), ctx)
    }

    /// The same, with the model given as a path — 3.3a's manifest tests need a model file
    /// that actually exists (the manifest is honest about its size and mtime).
    fn test_args_with_model(
        alias: &str,
        model: &std::path::Path,
        ctx: ContextSize,
    ) -> Arc<LlamaCppConfigArgs> {
        Arc::new(LlamaCppConfigArgs {
            alias: alias.into(),
            executable: None,
            env: Default::default(),
            api_key: None,
            model_path: model.to_string_lossy().into_owned(),
            mmproj_path: None,
            model_draft: None,
            prio: None,
            n_gpu_layers: None,
            jinja: false,
            ctx_size: Some(ctx),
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

    fn run_config(args: &Arc<LlamaCppConfigArgs>) -> LlamaCppRunConfig {
        LlamaCppRunConfig {
            args_handle: args.clone(),
            env_handle: Arc::new(HashMap::new()),
            parallel: 1,
            threads: 1,
            threads_batch: 1,
        }
    }

    struct TestLoader {
        configs: HashMap<String, Arc<LlamaCppConfigArgs>>,
    }

    #[async_trait]
    impl ModelLoaderOutPort for TestLoader {
        fn get_loaded_profiles(&self) -> Vec<staticmodelconfig::LoadedProfile> {
            Vec::new()
        }
        async fn get_model_configuration(
            &self,
            alias: &str,
        ) -> Result<Arc<LlamaCppConfigArgs>, ()> {
            self.configs.get(alias).cloned().ok_or(())
        }
    }

    #[derive(Clone)]
    struct TestController {
        state: Arc<std::sync::Mutex<LlamaCppProcessState>>,
        starts: Arc<AtomicUsize>,
        /// the shared kv state — `start_llamacpp_process` snapshots `last_known_cfg` from it,
        /// so a test can observe the value *at the moment the switch's start is issued*
        kv: Option<Arc<std::sync::Mutex<KvSlotState>>>,
        last_known_at_start: Arc<std::sync::Mutex<Option<Arc<LlamaCppConfigArgs>>>>,
        /// the last refusal `(config, reason, retryable)` — see `refuse`
        refusal: Arc<std::sync::Mutex<Option<(LlamaCppRunConfig, String, bool)>>>,
        /// `true` = a start leaves the state `Stopped` (the backend dies on every attempt)
        die: bool,
        /// `true` = a start leaves the state `Starting` (the load never finishes — for the
        /// client-disconnect exit of D40, which is the only thing that can end the wait)
        stuck: bool,
        /// when set, a start leaves the state `Running` *this* configuration (a newer
        /// request re-targeted the slot — for D40's re-target exit)
        force: Option<Arc<LlamaCppConfigArgs>>,
        /// when set, the backend **refuses** starts with `(reason, retryable)` (D68): the state goes
        /// `Stopped` and the waiter either bails at once (structural) or retries within its budget
        /// (transient)
        refuse: Option<(String, bool)>,
        /// how many starts the scripted refusal still applies to (`usize::MAX` = for ever)
        refusals_left: Arc<std::sync::Mutex<usize>>,
    }

    impl TestController {
        fn new(
            state: Arc<std::sync::Mutex<LlamaCppProcessState>>,
            kv: Option<Arc<std::sync::Mutex<KvSlotState>>>,
            die: bool,
        ) -> Arc<Self> {
            Arc::new(Self {
                state,
                starts: Arc::new(AtomicUsize::new(0)),
                kv,
                last_known_at_start: Arc::new(std::sync::Mutex::new(None)),
                refusal: Arc::new(std::sync::Mutex::new(None)),
                refusals_left: Arc::new(std::sync::Mutex::new(0)),
                die,
                stuck: false,
                force: None,
                refuse: None,
            })
        }

        /// the backend refuses every start with `reason` (D68, structural)
        fn refusing(controller: Arc<Self>, reason: &str) -> Arc<Self> {
            Arc::new(Self {
                refuse: Some((reason.to_owned(), false)),
                refusals_left: Arc::new(std::sync::Mutex::new(usize::MAX)),
                ..(*controller).clone()
            })
        }

        /// the backend refuses the first `times` starts as *transient* (D68) — a memory shortfall
        /// that resolves by itself — and then serves normally
        fn refusing_transiently(controller: Arc<Self>, reason: &str, times: usize) -> Arc<Self> {
            Arc::new(Self {
                refuse: Some((reason.to_owned(), true)),
                refusals_left: Arc::new(std::sync::Mutex::new(times)),
                ..(*controller).clone()
            })
        }

        /// a start never finishes (D40's client-disconnect exit)
        fn stuck(controller: Arc<Self>) -> Arc<Self> {
            Arc::new(Self {
                stuck: true,
                ..(*controller).clone()
            })
        }

        /// a start leaves the slot serving `cfg` instead of the requested one (D40's
        /// re-target exit)
        fn force(controller: Arc<Self>, cfg: Arc<LlamaCppConfigArgs>) -> Arc<Self> {
            Arc::new(Self {
                force: Some(cfg),
                ..(*controller).clone()
            })
        }
    }

    #[async_trait]
    impl LlamaCppControllerOutPort for TestController {
        async fn get_llamacpp_state(&self) -> LlamaCppProcessState {
            self.state.lock().unwrap().clone()
        }
        async fn start_llamacpp_process(
            &self,
            llamacpp_config: LlamaCppRunConfig,
        ) -> LlamaCppProcessState {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if let Some((reason, retryable)) = &self.refuse {
                let mut left = self.refusals_left.lock().unwrap();
                if *left > 0 {
                    if *left != usize::MAX {
                        *left -= 1;
                    }
                    // D68: nothing was spawned; the refusal is what the waiter reads
                    *self.refusal.lock().unwrap() =
                        Some((llamacpp_config.clone(), reason.clone(), *retryable));
                    *self.state.lock().unwrap() = LlamaCppProcessState::Stopped;
                    return LlamaCppProcessState::Stopped;
                }
            }
            if let Some(kv) = &self.kv {
                *self.last_known_at_start.lock().unwrap() =
                    kv.lock().unwrap().last_known_cfg.clone();
            }
            let new_state = if self.die {
                LlamaCppProcessState::Stopped
            } else if self.stuck {
                LlamaCppProcessState::Starting(llamacpp_config)
            } else if let Some(forced) = &self.force {
                LlamaCppProcessState::Running(run_config(forced))
            } else {
                LlamaCppProcessState::Running(llamacpp_config)
            };
            *self.state.lock().unwrap() = new_state.clone();
            new_state
        }
        async fn stop_llamacpp_process(&self) {
            *self.state.lock().unwrap() = LlamaCppProcessState::Stopped;
        }
        async fn read_refusal(&self) -> Option<(LlamaCppRunConfig, String, bool)> {
            // mirrors the real controller: a refusal describes one attempt, so it is taken
            self.refusal.lock().unwrap().take()
        }
    }

    fn build_service(
        llm: Arc<TestController>,
        emb: Arc<TestController>,
        loader: Arc<TestLoader>,
        kv: Arc<std::sync::Mutex<KvSlotState>>,
        kv_slot_client: Option<Arc<KvSlotClient>>,
    ) -> DefaultModelsService {
        DefaultModelsService {
            llamacpp_languagemodel_controller: llm,
            llamacpp_embeddingmodel_controller: emb,
            model_loader: loader,
            parallel: 1,
            threads: 1,
            threads_batch: 1,
            environment_args: Arc::new(HashMap::new()),
            cached_model_list: OnceLock::new(),
            kv_state: kv,
            kv_slot_client,
            // persistence off: the C1b observation uses the client directly, and 3.2c's
            // `save_kv`/`restore_kv` no-op on this flag
            kv_persistence_enabled: false,
            kv_store_dir: None,
            kv_min_tokens: 2048,
            kv_max_gb: 64,
            kv_llama_builds: Vec::new(),
            activation_lock: Arc::new(tokio::sync::Mutex::new(())),
            chat_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// 3.2c: a service with persistence **enabled** (D30): the slot client, the canonical
    /// store directory the blobs live in and the min-tokens gate.
    fn build_persisted_service(
        llm: Arc<TestController>,
        emb: Arc<TestController>,
        loader: Arc<TestLoader>,
        kv: Arc<std::sync::Mutex<KvSlotState>>,
        kv_slot_client: Arc<KvSlotClient>,
        kv_store_dir: PathBuf,
        kv_min_tokens: usize,
        kv_max_gb: u64,
        kv_llama_builds: Vec<(String, String)>,
    ) -> DefaultModelsService {
        DefaultModelsService {
            llamacpp_languagemodel_controller: llm,
            llamacpp_embeddingmodel_controller: emb,
            model_loader: loader,
            parallel: 1,
            threads: 1,
            threads_batch: 1,
            environment_args: Arc::new(HashMap::new()),
            cached_model_list: OnceLock::new(),
            kv_state: kv,
            kv_slot_client: Some(kv_slot_client),
            kv_persistence_enabled: true,
            kv_store_dir: Some(kv_store_dir),
            kv_min_tokens,
            kv_max_gb,
            kv_llama_builds,
            activation_lock: Arc::new(tokio::sync::Mutex::new(())),
            chat_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// D40: a cancellation signal that never fires — the test default for the new
    /// `cancel` parameter (the gateway's own startup callers use the same one).
    fn no_cancel() -> Arc<dyn RequestCancel> {
        Arc::new(NeverCancelled)
    }

    /// D40: a cancellation signal a test can flip while the wait loop runs.
    struct AtomicCancel(Arc<AtomicBool>);

    impl RequestCancel for AtomicCancel {
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }

    fn service_with(
        initial_state: LlamaCppProcessState,
        configs: HashMap<String, Arc<LlamaCppConfigArgs>>,
        die: bool,
    ) -> (
        DefaultModelsService,
        Arc<TestController>,
        Arc<std::sync::Mutex<KvSlotState>>,
    ) {
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(initial_state)),
            Some(kv.clone()),
            die,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader { configs });
        let service = build_service(llm.clone(), emb, loader, kv.clone(), None);
        (service, llm, kv)
    }

    fn profile(name: &str) -> Slot {
        Slot::from_url_segment(name).expect("test profile must be defined")
    }

    #[test]
    fn a_fresh_kv_state_records_nothing() {
        let kv = KvSlotState::default();
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, None);
        assert!(kv.dirty.is_empty());
    }

    /// §20a pinned: `ensure_any` on a live backend neither forwards a chat request nor touches
    /// the KV state.
    #[tokio::test]
    async fn ensure_any_on_a_running_backend_records_nothing() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );

        service
            .ensure_any_languagemodel_is_served(profile("slot-1"), "modelA", &no_cancel())
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, None, "no chat request was forwarded");
        assert_eq!(kv.last_known_cfg, None);
        assert!(kv.dirty.is_empty());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    /// §20a pinned: the claim is about the *early-return* states. With nothing running,
    /// `ensure_any` delegates to `ensure_requested…`, which **does** record the profile and mark
    /// it dirty — the chat-UI document load claims the (empty by construction) slot for its
    /// profile. §15's `n_prompt_tokens` guard hides this for the dirty flag; `current_slot`
    /// is not covered by any guard, which is why it is pinned here for 3.2.
    #[tokio::test]
    async fn ensure_any_on_a_stopped_backend_records_the_profile_and_marks_it_dirty() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Stopped,
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );
        let slot1 = profile("slot-1");

        service
            .ensure_any_languagemodel_is_served(slot1, "modelA", &no_cancel())
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(slot1));
        assert_eq!(
            kv.dirty.get(&(slot1, config_key_of(&cfg_a))),
            Some(&true),
            "the delegation lands in ensure_requested - that path marks dirty"
        );
        // the wait loop started the stopped backend once
        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_served_request_records_the_profile_and_marks_its_config_dirty() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );

        let default = profile("default");
        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(default));
        assert_eq!(kv.last_known_cfg, None);
        assert_eq!(
            kv.dirty.get(&(default, config_key_of(&cfg_a).to_owned())),
            Some(&true)
        );
        // the matching configuration was already running — no start was issued
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn two_profiles_on_one_running_model_keep_their_own_dirty_flags() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );
        let key = config_key_of(&cfg_a);

        for name in ["default", "slot-1"] {
            let p = profile(name);
            service
                .ensure_requested_languagemodel_is_served(p, "modelA", &no_cancel())
                .await
                .unwrap();
        }

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(profile("slot-1")));
        assert_eq!(
            kv.dirty.get(&(profile("default"), key.clone())),
            Some(&true)
        );
        assert_eq!(kv.dirty.get(&(profile("slot-1"), key)), Some(&true));
        // a profile-only switch performs no restart — the whole point of the design
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_model_switch_remembers_the_running_config_at_start_and_forgets_it_after() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelB", "/m/b.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
            false,
        );
        let slot1 = profile("slot-1");

        service
            .ensure_requested_languagemodel_is_served(slot1, "modelB", &no_cancel())
            .await
            .unwrap();

        // at the moment the switch's start was issued, the running configuration was
        // remembered — the process state stopped carrying it
        let at_start = llm.last_known_at_start.lock().unwrap().clone();
        assert_eq!(at_start, Some(cfg_a.clone()));

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(slot1));
        assert_eq!(
            kv.last_known_cfg, None,
            "served again - the state carries it"
        );
        assert_eq!(
            kv.dirty.get(&(slot1, config_key_of(&cfg_b).to_owned())),
            Some(&true)
        );
        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_unknown_model_changes_nothing() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );

        assert!(
            service
                .ensure_requested_languagemodel_is_served(profile("default"), "nope", &no_cancel())
                .await
                .is_err()
        );

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, None);
        assert!(kv.dirty.is_empty());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn ctx_variant_switch_detects_only_same_model_ctx_changes() {
        let a = test_args("modelA-max", "/m/a.gguf", ContextSize::T262144);
        let large = test_args("modelA-large", "/m/a.gguf", ContextSize::T131072);

        assert_eq!(ctx_variant_switch(&a, &large), Some((262144, 131072)));

        // unchanged ctx, other field differs → not a ctx-variant switch
        let mut other = (*a).clone();
        other.cache_type_k = Some("f16".into());
        assert_eq!(ctx_variant_switch(&a, &other), None);

        // different model → not a ctx-variant switch
        let b = test_args("modelB", "/m/b.gguf", ContextSize::T131072);
        assert_eq!(ctx_variant_switch(&a, &b), None);

        // missing ctx → not a ctx-variant switch
        let mut no_ctx = (*a).clone();
        no_ctx.ctx_size = None;
        assert_eq!(ctx_variant_switch(&a, &no_ctx), None);
    }

    /// `X-max` → `X-large` is a kill + reload: exactly one start, the old configuration
    /// remembered at the moment the start is issued (KV-LOSS-FINDINGS C5).
    #[tokio::test]
    async fn a_ctx_variant_switch_is_one_start_with_the_old_config_remembered() {
        let cfg_max = test_args("modelA-max", "/m/a.gguf", ContextSize::T262144);
        let cfg_large = test_args("modelA-large", "/m/a.gguf", ContextSize::T131072);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_max)),
            HashMap::from([
                ("modelA-max".to_owned(), cfg_max.clone()),
                ("modelA-large".to_owned(), cfg_large.clone()),
            ]),
            false,
        );

        service
            .ensure_requested_languagemodel_is_served(
                profile("default"),
                "modelA-large",
                &no_cancel(),
            )
            .await
            .unwrap();

        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
        let at_start = llm.last_known_at_start.lock().unwrap().clone();
        assert_eq!(at_start, Some(cfg_max.clone()));
        let kv = kv.lock().unwrap();
        assert_eq!(
            kv.last_known_cfg, None,
            "served again - the state carries it"
        );
    }

    #[tokio::test]
    async fn a_dead_backend_keeps_the_last_known_config() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelB", "/m/b.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
            true,
        );

        // 4 consecutive deaths give up (D20: no wall-clock timeout)
        assert!(
            service
                .ensure_requested_languagemodel_is_served(profile("slot-1"), "modelB", &no_cancel())
                .await
                .is_err()
        );

        let kv = kv.lock().unwrap();
        // the switch never completed: the old configuration is remembered, no profile is
        // current, nothing was marked dirty for the failed target
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, Some(cfg_a.clone()));
        assert!(kv.dirty.is_empty());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 4);
    }

    /// D40: two concurrent requests for *different* models serialize on the one activation
    /// lock — neither wedges behind the other, and the slot ends on the later configuration
    /// (latest-wins: the second request's first loop iteration re-targets the backend).
    #[tokio::test]
    async fn concurrent_differing_starts_do_not_wedge_behind_each_other() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelB", "/m/b.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
        });
        let service = Arc::new(build_service(llm.clone(), emb, loader, kv.clone(), None));

        let s1 = service.clone();
        let s2 = service.clone();
        let t1 = tokio::spawn(async move {
            s1.ensure_requested_languagemodel_is_served(profile("default"), "modelA", &no_cancel())
                .await
        });
        let t2 = tokio::spawn(async move {
            s2.ensure_requested_languagemodel_is_served(profile("slot-1"), "modelB", &no_cancel())
                .await
        });

        let (r1, r2) = tokio::join!(t1, t2);
        assert!(r1.unwrap().is_ok());
        assert!(r2.unwrap().is_ok());

        // latest-wins: the slot ends on the later request's configuration, and its profile
        // is the one recorded
        if let LlamaCppProcessState::Running(running) = llm.get_llamacpp_state().await {
            assert_eq!(running.args_handle.group_key(), cfg_b.group_key());
        } else {
            panic!("expected the slot to be Running")
        }
        assert_eq!(kv.lock().unwrap().current_slot, Some(profile("slot-1")));
    }

    /// D40: while this request was waiting, a newer start re-targeted the slot to a
    /// *different* configuration — it bails (Err) after exactly one start, without
    /// fighting the newer request, and records no state for the lost request.
    #[tokio::test]
    async fn a_retargeted_request_bails_after_one_start() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelB", "/m/b.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::force(
            TestController::new(
                Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
                Some(kv.clone()),
                false,
            ),
            cfg_b.clone(),
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
        });
        let service = build_service(llm.clone(), emb, loader, kv.clone(), None);

        assert!(
            service
                .ensure_requested_languagemodel_is_served(
                    profile("default"),
                    "modelA",
                    &no_cancel()
                )
                .await
                .is_err()
        );

        // one start, then the re-target exit — no re-issue, no fight
        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, None);
        assert!(kv.dirty.is_empty());
    }

    /// D40: the client's request was cancelled — the wait loop bails on the next iteration,
    /// no deadline involved (D20). A load that would otherwise never finish ends with it.
    #[tokio::test]
    async fn a_cancelled_request_aborts_the_wait() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        // the load never finishes: only the cancellation can end this wait
        let llm = TestController::stuck(TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            Some(kv.clone()),
            false,
        ));
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let service = Arc::new(build_service(llm.clone(), emb, loader, kv.clone(), None));

        let flag = Arc::new(AtomicBool::new(false));
        let cancel: Arc<dyn RequestCancel> = Arc::new(AtomicCancel(flag.clone()));
        let service2 = service.clone();
        let task = tokio::spawn(async move {
            service2
                .ensure_requested_languagemodel_is_served(profile("default"), "modelA", &cancel)
                .await
        });

        // let the loop issue a start, then cancel the client's request
        tokio::time::sleep(Duration::from_millis(200)).await;
        flag.store(true, Ordering::SeqCst);
        assert!(task.await.unwrap().is_err());

        // it was waiting (at least one start) and recorded no state on the way out
        assert!(llm.starts.load(Ordering::SeqCst) > 0);
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, None);
        assert!(kv.dirty.is_empty());
    }

    /// C1b: the observation decision is pure — a first sighting records a baseline, a
    /// decrease is reported as `(prev, now)`, an increase is not, and `busy` is the slot's
    /// `is_processing` bool. Each `(profile, config key)` tracks independently.
    #[test]
    fn observe_slot_records_the_baseline_and_detects_a_shrink() {
        use inference_backends::llamacpp::slotcache::SlotInfo;

        let mut kv = KvSlotState::default();
        let slot = SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 1000,
        };

        assert_eq!(
            observe_slot(&mut kv, profile("default"), "key", &slot),
            (false, None)
        );
        assert_eq!(
            kv.last_n_prompt_tokens
                .get(&(profile("default"), "key".to_owned())),
            Some(&1000)
        );

        let mut shrunken = slot.clone();
        shrunken.n_prompt_tokens = 500;
        assert_eq!(
            observe_slot(&mut kv, profile("default"), "key", &shrunken),
            (false, Some((1000, 500)))
        );

        let mut grown = slot.clone();
        grown.n_prompt_tokens = 2000;
        assert_eq!(
            observe_slot(&mut kv, profile("default"), "key", &grown),
            (false, None)
        );
        assert_eq!(
            kv.last_n_prompt_tokens
                .get(&(profile("default"), "key".to_owned())),
            Some(&2000)
        );

        // busy is a plain bool, and it reports alongside a shrink
        let mut busy = slot.clone();
        busy.is_processing = true;
        assert_eq!(
            observe_slot(&mut kv, profile("default"), "key", &busy),
            (true, Some((2000, 1000)))
        );

        // a different (profile, key) starts from its own baseline
        let fresh = SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 10,
        };
        assert_eq!(
            observe_slot(&mut kv, profile("slot-1"), "key", &fresh),
            (false, None)
        );
    }

    // --- C1b service-level: the stub slot server and its security config -------------

    struct NoSecurityConfig;
    impl crate::model::SecurityConfig for NoSecurityConfig {
        fn get_apikey(&self) -> Option<std::borrow::Cow<'_, str>> {
            None
        }
    }

    /// A `GET /slots` stub on a random localhost port serving one controllable slot.
    async fn spawn_stub_slots_server(
        slot: Arc<std::sync::Mutex<inference_backends::llamacpp::slotcache::SlotInfo>>,
    ) -> u16 {
        use inference_backends::llamacpp::slotcache::SlotInfo;

        #[derive(Clone)]
        struct StubState(Arc<std::sync::Mutex<SlotInfo>>);

        async fn stub_get_slots(
            axum::extract::State(state): axum::extract::State<StubState>,
        ) -> axum::response::Json<serde_json::Value> {
            let slot = state.0.lock().unwrap().clone();
            axum::response::Json(serde_json::json!([
                { "id": slot.id, "is_processing": slot.is_processing, "n_prompt_tokens": slot.n_prompt_tokens }
            ]))
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub slot server");
        let port = listener.local_addr().expect("stub addr").port();
        tokio::spawn(async move {
            let app = axum::Router::new()
                .route("/slots", axum::routing::get(stub_get_slots))
                .with_state(StubState(slot));
            axum::serve(listener, app).await.expect("stub slot server");
        });
        port
    }

    /// C1b: a served chat request observes the slot and tracks `n_prompt_tokens` per
    /// `(profile, config key)` — the value recorded after the second request is the state
    /// the stub left behind in between (a shrunken prefix, i.e. the WARN case).
    #[tokio::test]
    async fn a_served_request_observes_the_slot_and_tracks_n_prompt_tokens() {
        use inference_backends::llamacpp::slotcache::SlotInfo;

        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 1000,
        }));
        let port = spawn_stub_slots_server(stub.clone()).await;
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_service(llm.clone(), emb, loader, kv.clone(), Some(client));
        let key = config_key_of(&cfg_a);
        let default = profile("default");

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            kv.lock()
                .unwrap()
                .last_n_prompt_tokens
                .get(&(default, key.clone())),
            Some(&1000)
        );

        // the previous request's prefix shrank in between (divergence / eviction)
        stub.lock().unwrap().n_prompt_tokens = 500;
        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            kv.lock().unwrap().last_n_prompt_tokens.get(&(default, key)),
            Some(&500)
        );
    }

    /// C1b: an unavailable `GET /slots` skips the observation — the request still succeeds
    /// and no baseline is recorded (the next live observation starts fresh).
    #[tokio::test]
    async fn an_unavailable_slots_endpoint_skips_the_observation() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        // port 1: nothing listens there
        let client = KvSlotClient::create_adapter(1, None);
        let service = build_service(llm, emb, loader, kv.clone(), Some(client));

        service
            .ensure_requested_languagemodel_is_served(profile("default"), "modelA", &no_cancel())
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert!(
            kv.last_n_prompt_tokens.is_empty(),
            "no observation was made"
        );
        assert_eq!(kv.current_slot, Some(profile("default")));
    }

    // --- 3.2c `save_kv` / `restore_kv`: the controllable stub slot server ------------

    /// 3.2c: a controllable stub of the llama-server slot endpoints on a random localhost
    /// port (the 2.5 `127.0.0.1:0` pattern): `GET /slots` serves one controllable slot, and
    /// `POST /slots/0?action=save|restore` answers 200 with the canned upstream payloads —
    /// 400 while the matching `fail_*` flag is set. Every POST is recorded with its body.
    struct StubSlotBackend {
        slot: Arc<std::sync::Mutex<SlotInfo>>,
        fail_save: Arc<AtomicBool>,
        fail_restore: Arc<AtomicBool>,
        /// `(action, body)` for every POST in arrival order
        posts: Arc<std::sync::Mutex<Vec<(String, String)>>>,
    }

    impl Clone for StubSlotBackend {
        fn clone(&self) -> Self {
            Self {
                slot: self.slot.clone(),
                fail_save: self.fail_save.clone(),
                fail_restore: self.fail_restore.clone(),
                posts: self.posts.clone(),
            }
        }
    }

    async fn spawn_stub_slot_server(backend: StubSlotBackend) -> u16 {
        async fn stub_get_slots(
            axum::extract::State(backend): axum::extract::State<StubSlotBackend>,
        ) -> axum::response::Json<serde_json::Value> {
            let slot = backend.slot.lock().unwrap().clone();
            axum::response::Json(serde_json::json!([
                { "id": slot.id, "is_processing": slot.is_processing, "n_prompt_tokens": slot.n_prompt_tokens }
            ]))
        }

        async fn stub_action(
            axum::extract::State(backend): axum::extract::State<StubSlotBackend>,
            axum::extract::Query(query): axum::extract::Query<HashMap<String, String>>,
            body: axum::body::Bytes,
        ) -> axum::response::Response {
            let action = query.get("action").cloned().unwrap_or_default();
            backend
                .posts
                .lock()
                .unwrap()
                .push((action.clone(), String::from_utf8_lossy(&body).into_owned()));
            let (status, payload) = match (action.as_str(), backend.slot.lock().unwrap().id) {
                ("save", 0) if !backend.fail_save.load(Ordering::SeqCst) => (
                    200,
                    r#"{"id_slot": 0, "filename": "", "n_saved": 1000, "n_written": 4096, "timings": {"save_ms": 1.0}}"#,
                ),
                ("restore", 0) if !backend.fail_restore.load(Ordering::SeqCst) => (
                    200,
                    r#"{"id_slot": 0, "filename": "", "n_restored": 1000, "n_read": 4096, "timings": {"restore_ms": 1.0}}"#,
                ),
                _ => (
                    400,
                    r#"{"code": 400, "message": "stub failure", "type": "bad_request"}"#,
                ),
            };
            let mut response = axum::response::Response::new(axum::body::Body::from(payload));
            *response.status_mut() = axum::http::StatusCode::try_from(status).unwrap();
            response.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static("application/json"),
            );
            response
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub slot server");
        let port = listener.local_addr().expect("stub addr").port();
        tokio::spawn(async move {
            let app = axum::Router::new()
                .route("/slots", axum::routing::get(stub_get_slots))
                .route("/slots/{id}", axum::routing::post(stub_action))
                .with_state(backend);
            axum::serve(listener, app).await.expect("stub slot server");
        });
        port
    }

    /// A fresh canonical store directory for one test (empty by construction).
    fn temp_store_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mai-kvsavelore-{label}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The stub answers every successful save with `n_written: 4096`, so a test whose save
    /// reaches the manifest path plants a 4096-byte blob at the name the service will post
    /// (§8 step 3, 3.6: the save-time stat compares it against the response's `n_bytes`).
    fn plant_stub_blob(dir: &std::path::Path, filename: &str) -> PathBuf {
        let blob = dir.join(filename);
        std::fs::write(&blob, vec![b'k'; 4096]).unwrap();
        blob
    }

    /// A small fake model file, outside the store directory (like a real GGUF is). 3.3a's
    /// manifest is honest about its size and mtime, so it must exist. Created once per
    /// process: tests run in parallel and share the file, so rewriting it would bump the
    /// mtime out from under a sibling test's manifest.
    ///
    /// "Once" has to be enforced, not assumed. The guard here used to be `if !model.exists()`,
    /// which is a check-then-write: with the default thread count every test starts at the same
    /// moment, several of them saw "absent", truncated the same path, and a sibling's
    /// `plant_valid_entry`/restore check (`std::fs::metadata`: length + mtime) could read the
    /// half-written file — **the pre-existing `kv_state_tests` parallel flake** (1–2 failures in
    /// ~3 runs, never with `--test-threads=1`; reproduced 4/6 before this fix, 0/10 after). The
    /// map holds a lock across the write, so a concurrent caller waits for a complete file
    /// instead of racing it.
    fn temp_model_file(label: &str, bytes: usize) -> PathBuf {
        use std::{
            collections::HashMap,
            sync::{Mutex, OnceLock},
        };

        static FILES: OnceLock<Mutex<HashMap<(String, usize), PathBuf>>> = OnceLock::new();
        let mut files = FILES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        files
            .entry((label.to_owned(), bytes))
            .or_insert_with(|| {
                let model = std::env::temp_dir().join(format!(
                    "mai-kvsavelore-{label}-{}-model.gguf",
                    std::process::id()
                ));
                std::fs::write(&model, vec![b'm'; bytes]).unwrap();
                model
            })
            .clone()
    }

    /// The build identity the persisted test services run with (3.3a/3.3b).
    const TEST_BUILD: &str = "b11829-184f65360";

    /// 3.3b: a valid blob + sidecar pair for `cfg` under `stem` in `dir` — the manifest is
    /// honest about the model file `cfg` points at (which the 3.3a/3.3b services create),
    /// so the restore-time check passes every field.
    fn plant_valid_entry(
        dir: &std::path::Path,
        stem: &str,
        cfg: &LlamaCppConfigArgs,
        build: &str,
    ) -> (PathBuf, PathBuf) {
        let model = std::fs::metadata(&cfg.model_path).unwrap();
        let mtime_ns = model
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let manifest = KvCacheManifest::for_save(
            build,
            Slot::default_slot().url_name(),
            cfg,
            model.len(),
            mtime_ns,
            1000,
            4,
            chrono::Utc::now(),
        );
        let name = slot_file_name(stem, &config_key_of(cfg));
        let blob = dir.join(&name);
        std::fs::write(&blob, b"blob").unwrap();
        let sidecar =
            inference_backends::llamacpp::slotcache::write_manifest_atomic(dir, &name, &manifest)
                .unwrap();
        (blob, sidecar)
    }

    /// A persisted service wired to the controllable stub, with `cfg_a` running and the
    /// `(profile, cfg_a)` dirty flag **not** set — the common setup of the 3.2c tests.
    /// Returns the store directory the service was built with, so a test can place a
    /// blob in it.
    fn persisted_stub_service(
        port: u16,
        store_dir: PathBuf,
        min_tokens: usize,
        max_gb: u64,
    ) -> (
        DefaultModelsService,
        Arc<std::sync::Mutex<KvSlotState>>,
        Arc<LlamaCppConfigArgs>,
        PathBuf,
    ) {
        // 3.3a: the manifest is honest about the model file, so it must exist
        let model = temp_model_file("persisted", 4096);
        let cfg_a = test_args_with_model("modelA", &model, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        (
            build_persisted_service(
                llm,
                emb,
                loader,
                kv.clone(),
                client,
                store_dir.clone(),
                min_tokens,
                max_gb,
                // 3.3a: this run knows its build identity, so the manifest is written
                vec![("/usr/bin/true".to_owned(), "b11829-184f65360".to_owned())],
            ),
            kv,
            cfg_a,
            store_dir,
        )
    }

    /// 3.2c no-op: persistence disabled for this run — no HTTP, the dirty flag survives.
    #[tokio::test]
    async fn save_kv_is_a_no_op_when_persistence_is_disabled() {
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub,
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: Arc::new(std::sync::Mutex::new(Vec::new())),
        })
        .await;
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        // enabled = false, like `build_service` for every pre-3.2c test
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_service(llm, emb, loader, kv.clone(), Some(client));

        service.save_kv(Some(default), &cfg_a).await;

        assert!(
            service
                .kv_slot_client
                .as_ref()
                .unwrap()
                .get_slots()
                .await
                .is_ok()
        ); // the stub is live — the no-op was the flag, not the wire
        // no save was attempted and the dirty flag survived
        let kv = kv.lock().unwrap();
        assert_eq!(kv.dirty.get(&(default, config_key_of(&cfg_a))), Some(&true));
    }

    /// 3.2c no-op: `profile` is `None` — nothing to save for, no HTTP.
    #[tokio::test]
    async fn save_kv_is_a_no_op_without_a_profile() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("nop"), 2048, 64);

        service.save_kv(None, &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty());
    }

    /// 3.2c no-op: the `(profile, key)` dirty flag is not set — a clean slot is never
    /// written (§13), and the decision happens before any HTTP.
    #[tokio::test]
    async fn save_kv_is_a_no_op_on_a_clean_slot() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("clean"), 2048, 64);
        let default = profile("default");
        // the flag starts `false` — no `mark_dirty` this time

        service.save_kv(Some(default), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty());
        assert!(kv.lock().unwrap().dirty.is_empty());
    }

    /// 3.2c no-op: the slot holds fewer than `min_tokens` tokens — `GET /slots` was made
    /// (the gate needs it) but no save was attempted.
    #[tokio::test]
    async fn save_kv_is_a_no_op_below_min_tokens() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 1000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("min"), 2048, 64);
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));

        service.save_kv(Some(default), &cfg_a).await;

        assert!(
            posts.lock().unwrap().is_empty(),
            "the GET decided it, not a save"
        );
        assert_eq!(
            kv.lock()
                .unwrap()
                .dirty
                .get(&(default, config_key_of(&cfg_a))),
            Some(&true),
            "still dirty - the next, larger context is still savable"
        );
    }

    /// 3.2c no-op: `GET /slots` is unavailable — the save is skipped (log once, §15) and
    /// the dirty flag survives for a later attempt.
    #[tokio::test]
    async fn save_kv_skips_when_the_slots_endpoint_is_unavailable() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        // port 1: nothing listens there
        let client = KvSlotClient::create_adapter(1, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv.clone(),
            client,
            temp_store_dir("unavail"),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), "b11829-184f65360".to_owned())],
        );

        service.save_kv(Some(default), &cfg_a).await;

        assert_eq!(
            kv.lock()
                .unwrap()
                .dirty
                .get(&(default, config_key_of(&cfg_a))),
            Some(&true),
            "skipped, not cleared"
        );
    }

    /// 3.2c success: the save POSTs the right blob name to slot 0 and clears the dirty flag.
    #[tokio::test]
    async fn a_successful_save_posts_the_blob_name_and_clears_the_dirty_flag() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("ok"), 2048, 64);
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_kv(Some(default), &cfg_a).await;

        let key = config_key_of(&cfg_a);
        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].0, "save");
        assert_eq!(
            posts[0].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p0", &key))
        );
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&false),
            "cleared on success"
        );
    }

    /// 3.2c failure: a failed save keeps the dirty flag (and the previous blob state) —
    /// the request is unaffected.
    #[tokio::test]
    async fn a_failed_save_keeps_the_dirty_flag() {
        let fail_save = Arc::new(AtomicBool::new(true));
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: fail_save.clone(),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("fail"), 2048, 64);
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));

        service.save_kv(Some(default), &cfg_a).await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "the save was attempted");
        assert_eq!(
            kv.lock()
                .unwrap()
                .dirty
                .get(&(default, config_key_of(&cfg_a))),
            Some(&true),
            "kept on failure"
        );
    }

    // --- 3.3a: the §8 manifest write in `save_kv` --------------------------------

    /// The store directory a 3.3a test's service was built with, resolved from the
    /// returned tuple (named for the assertion sites).
    ///
    /// The §8 manifest next to a successfully saved blob: every field honest — the
    /// build identity, the config key of the resolved cfg, the profile url name,
    /// the model file's size and mtime at save time, the §6 fields, the token count
    /// the backend reported — and no `.tmp` leftover.
    #[tokio::test]
    async fn a_successful_save_writes_the_manifest_next_to_the_blob() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("manifest"), 2048, 64);
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_kv(Some(default), &cfg_a).await;

        let key = config_key_of(&cfg_a);
        let sidecar_name = format!("p0__{key}.manifest.json");
        let sidecar = dir.join(&sidecar_name);
        assert!(sidecar.is_file(), "the sidecar was written");
        assert!(
            !dir.join(format!("{sidecar_name}.tmp")).exists(),
            "no .tmp leftover"
        );
        let manifest: KvCacheManifest =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(
            manifest.format,
            inference_backends::llamacpp::slotcache::KV_CACHE_MANIFEST_FORMAT
        );
        assert_eq!(manifest.llama_build, "b11829-184f65360");
        assert_eq!(manifest.config_key, key);
        assert_eq!(manifest.profile, "default");
        // honest about the weights at save time
        let model = std::fs::metadata(&cfg_a.model_path).unwrap();
        assert_eq!(manifest.model_path, cfg_a.model_path);
        assert_eq!(manifest.model_bytes, model.len());
        let mtime_ns = model
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        assert_eq!(manifest.model_mtime_ns, mtime_ns);
        // the §6 fields of the resolved configuration
        assert_eq!(manifest.ctx_size, 262144);
        assert_eq!(manifest.cache_type_k, "q8_0");
        assert_eq!(manifest.cache_type_v, "q8_0");
        assert_eq!(manifest.flash_attn, "on");
        // the token count and the blob length the stub backend reported for the save
        assert_eq!(manifest.n_tokens, 1000);
        assert_eq!(manifest.n_blob_bytes, Some(4096), "the response's n_bytes");
        assert!(manifest.saved_at <= chrono::Utc::now());
        assert_eq!(manifest.last_used_at, manifest.saved_at, "a save is a use");
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&false),
            "cleared with the manifest"
        );
    }

    /// §8 step 1 + 3 together: a successful save **replaces** the previous sidecar of
    /// the same blob (an older save's `n_tokens` must not survive a newer save).
    #[tokio::test]
    async fn a_save_replaces_the_previous_manifest_of_the_same_blob() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("replace-manifest"), 2048, 64);
        let default = profile("default");
        let key = config_key_of(&cfg_a);
        // an older sidecar for the same blob, as a previous run left it
        let old_sidecar = KvCacheManifest {
            n_tokens: 42,
            saved_at: chrono::Utc::now() - chrono::Duration::hours(24),
            ..KvCacheManifest::for_save(
                "b11829-184f65360",
                default.url_name(),
                &cfg_a,
                1,
                1,
                42,
                4096,
                chrono::Utc::now(),
            )
        };
        inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &dir,
            &slot_file_name("p0", &key),
            &old_sidecar,
        )
        .unwrap();
        plant_stub_blob(&dir, &slot_file_name("p0", &key));
        kv.lock().unwrap().mark_dirty(default, &key);

        service.save_kv(Some(default), &cfg_a).await;

        let landed: KvCacheManifest = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("p0__{key}.manifest.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(landed.n_tokens, 1000, "the rename replaced the old sidecar");
        assert_eq!(kv.lock().unwrap().dirty.get(&(default, key)), Some(&false));
    }

    /// 3.6 (the P3.3 review's F1): the sidecar is removed **before** the save, so a failed
    /// save leaves the blob without a manifest (sweep rule 1 at the next start) — never a
    /// partial blob under the previous, still-valid-looking sidecar. The dirty flag stays
    /// set for a later save to replace the blob.
    #[tokio::test]
    async fn a_failed_save_leaves_the_blob_without_a_manifest() {
        let fail_save = Arc::new(AtomicBool::new(true));
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: fail_save.clone(),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("failed-save-manifest"), 2048, 64);
        let default = profile("default");
        let key = config_key_of(&cfg_a);
        let previous = KvCacheManifest::for_save(
            "b11829-184f65360",
            default.url_name(),
            &cfg_a,
            1,
            1,
            42,
            4096,
            chrono::Utc::now(),
        );
        let sidecar = inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &dir,
            &slot_file_name("p0", &key),
            &previous,
        )
        .unwrap();
        plant_stub_blob(&dir, &slot_file_name("p0", &key));
        kv.lock().unwrap().mark_dirty(default, &key);

        service.save_kv(Some(default), &cfg_a).await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "the save was attempted");
        assert!(!sidecar.exists(), "the sidecar went before the save");
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&true),
            "kept on failure - the blob is not restorable without a manifest"
        );
    }

    /// No known build identity: the manifest is skipped (never guessed at), and — 3.6, the
    /// P3.3 review's F2 — the sidecar was already removed **before** the save, so a
    /// re-save over an existing entry leaves a manifest-less blob (sweep rule 1), never a
    /// sidecar vouching for a build this run never observed. The dirty flag stays set for
    /// a later save to replace the blob.
    #[tokio::test]
    async fn a_save_without_a_known_build_writes_no_manifest() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let store_dir = temp_store_dir("no-build");
        let model = temp_model_file("no-build", 4096);
        let cfg_a = test_args_with_model("modelA", &model, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv.clone(),
            client,
            store_dir.clone(),
            2048,
            64,
            Vec::new(), // no build identity known for this run
        );
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        // a previous sidecar for the same blob, as an earlier run left it (the F2 shape)
        let key = config_key_of(&cfg_a);
        let previous = KvCacheManifest::for_save(
            "b11829-184f65360",
            default.url_name(),
            &cfg_a,
            1,
            1,
            42,
            4096,
            chrono::Utc::now(),
        );
        let sidecar = inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &store_dir,
            &slot_file_name("p0", &key),
            &previous,
        )
        .unwrap();
        plant_stub_blob(&store_dir, &slot_file_name("p0", &key));

        service.save_kv(Some(default), &cfg_a).await;

        assert_eq!(posts.lock().unwrap().len(), 1, "the save itself succeeded");
        assert!(
            !sidecar.exists(),
            "the previous sidecar went before the save"
        );
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&true),
            "kept - the blob is not restorable without a manifest"
        );
    }

    /// The model file is gone (deleted while the backend ran): the manifest cannot be
    /// honest, so it is skipped and the dirty flag stays set.
    #[tokio::test]
    async fn a_save_with_a_gone_model_file_writes_no_manifest() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let store_dir = temp_store_dir("gone-model");
        // the model path exists in the config but not on disk
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv.clone(),
            client,
            store_dir.clone(),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), "b11829-184f65360".to_owned())],
        );
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        // a previous sidecar for the same blob: the gone-model skip must not leave it
        // standing next to a blob this run just overwrote
        let key = config_key_of(&cfg_a);
        let previous = KvCacheManifest::for_save(
            "b11829-184f65360",
            default.url_name(),
            &cfg_a,
            1,
            1,
            42,
            4096,
            chrono::Utc::now(),
        );
        let sidecar = inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &store_dir,
            &slot_file_name("p0", &key),
            &previous,
        )
        .unwrap();
        plant_stub_blob(&store_dir, &slot_file_name("p0", &key));

        service.save_kv(Some(default), &cfg_a).await;

        assert_eq!(posts.lock().unwrap().len(), 1, "the save itself succeeded");
        assert!(
            !sidecar.exists(),
            "the previous sidecar went before the save"
        );
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&true),
            "kept - the manifest cannot be honest about a gone file"
        );
    }

    /// 3.6: a save that returned success but whose blob is not the length the backend
    /// reported is not describable by an honest manifest — no manifest is written (the
    /// sidecar was already removed), the dirty flag stays set, and the sweep deletes the
    /// blob at the next start (rule 1).
    #[tokio::test]
    async fn a_save_whose_blob_length_disagrees_with_the_response_writes_no_manifest() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("len-mismatch"), 2048, 64);
        let default = profile("default");
        let key = config_key_of(&cfg_a);
        // a short blob under the name the save will post (the stub reports 4096 bytes)
        let blob = dir.join(slot_file_name("p0", &key));
        std::fs::write(&blob, vec![b'k'; 16]).unwrap();
        kv.lock().unwrap().mark_dirty(default, &key);

        service.save_kv(Some(default), &cfg_a).await;

        assert_eq!(posts.lock().unwrap().len(), 1, "the save was attempted");
        assert!(
            !dir.join(format!("p0__{key}.manifest.json")).exists(),
            "no manifest for a blob its length cannot vouch for"
        );
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&true),
            "kept - the blob is not restorable without a manifest"
        );
    }

    /// 3.2c no-op: no blob in the canonical directory — a first-use profile proceeds with
    /// an empty slot, no HTTP.
    #[tokio::test]
    async fn restore_kv_is_a_no_op_without_a_blob() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("noblob"), 2048, 64);

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty());
    }

    /// 3.2c: a failed restore is logged and the request proceeds empty — the method
    /// returns and changes no state.
    #[tokio::test]
    async fn a_failed_restore_proceeds_with_an_empty_slot() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(true)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("failr"), 2048, 64);
        let default = profile("default");
        // the blob exists, so the restore is attempted — and fails
        let key = config_key_of(&cfg_a);
        plant_valid_entry(&dir, "p0", &cfg_a, TEST_BUILD);
        // and pre-set some state the failed restore must not touch
        kv.lock().unwrap().mark_dirty(default, &key);

        service.restore_kv(default, &cfg_a).await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "the restore was attempted");
        assert_eq!(posts[0].0, "restore");
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(default, key)),
            Some(&true),
            "a failed restore changes no state"
        );
    }

    /// 3.2c success: a present blob is restored into slot 0.
    #[tokio::test]
    async fn a_present_blob_is_restored() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("restored"), 2048, 64);
        let key = config_key_of(&cfg_a);
        plant_valid_entry(&dir, "p0", &cfg_a, TEST_BUILD);

        service.restore_kv(profile("default"), &cfg_a).await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].0, "restore");
        assert_eq!(
            posts[0].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p0", &key))
        );
    }

    // --- 3.3b: the manifest check in `restore_kv` ---------------------------------

    /// 3.3b success: a valid manifest is restored, and `last_used_at` is refreshed on
    /// disk (a save is a use, §13) — `saved_at` and every other field stay what the save
    /// wrote.
    #[tokio::test]
    async fn a_restored_blob_gets_its_last_used_at_refreshed() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("refresh"), 2048, 64);
        // a valid entry whose `last_used_at` is a day old (used, not created, §13)
        let model = std::fs::metadata(&cfg_a.model_path).unwrap();
        let mtime_ns = model
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let manifest = KvCacheManifest::for_save(
            TEST_BUILD,
            Slot::default_slot().url_name(),
            &cfg_a,
            model.len(),
            mtime_ns,
            1000,
            4,
            chrono::Utc::now() - chrono::Duration::days(1),
        );
        let old_last_used_at = manifest.last_used_at;
        let old_saved_at = manifest.saved_at;
        let name = slot_file_name("p0", &config_key_of(&cfg_a));
        std::fs::write(dir.join(&name), b"blob").unwrap();
        let sidecar =
            inference_backends::llamacpp::slotcache::write_manifest_atomic(&dir, &name, &manifest)
                .unwrap();

        service.restore_kv(profile("default"), &cfg_a).await;

        assert_eq!(posts.lock().unwrap().len(), 1, "the restore was attempted");
        let landed: KvCacheManifest =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert!(
            landed.last_used_at > old_last_used_at,
            "last_used_at was refreshed ({} -> {})",
            old_last_used_at,
            landed.last_used_at
        );
        assert!(landed.last_used_at <= chrono::Utc::now());
        assert_eq!(landed.saved_at, old_saved_at, "saved_at is untouched");
        assert_eq!(landed.n_tokens, 1000);
    }

    /// 3.3b: no manifest — the blob is deleted (design §9) and no restore is attempted.
    #[tokio::test]
    async fn a_blob_without_a_manifest_is_deleted_and_not_restored() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("no-manifest"), 2048, 64);
        // a manifest-less blob, as the 3.2e run left its blobs
        let name = slot_file_name("p0", &config_key_of(&cfg_a));
        let blob = dir.join(&name);
        std::fs::write(&blob, b"blob").unwrap();

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists(), "the blob went with its missing manifest");
    }

    /// 3.3b: an unparseable manifest — blob + sidecar go, no restore.
    #[tokio::test]
    async fn a_corrupt_manifest_is_rejected_and_both_files_are_deleted() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("corrupt-manifest"), 2048, 64);
        let name = slot_file_name("p0", &config_key_of(&cfg_a));
        let blob = dir.join(&name);
        std::fs::write(&blob, b"blob").unwrap();
        let sidecar =
            dir.join(inference_backends::llamacpp::slotcache::manifest_file_name(&name).unwrap());
        // a half-written sidecar: not even JSON
        std::fs::write(&sidecar, b"this is not even json").unwrap();

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists(), "the blob went");
        assert!(!sidecar.exists(), "the sidecar went");
    }

    /// 3.3b: a manifest from another llama.cpp build — never restorable.
    #[tokio::test]
    async fn a_foreign_build_manifest_is_rejected() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("foreign-build"), 2048, 64);
        // honest about everything except the build that saved it
        let (blob, sidecar) = plant_valid_entry(&dir, "p0", &cfg_a, "b99999-123456789");

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists(), "the foreign blob went");
        assert!(!sidecar.exists(), "its sidecar went");
    }

    /// 3.3b: the weights changed after the save (size, then mtime) — rejected, both
    /// files go. The test uses its own model file so it can mutate it without racing
    /// the shared `persisted` one.
    #[tokio::test]
    async fn a_changed_model_file_rejects_the_restore() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let store_dir = temp_store_dir("changed-model");
        let model = temp_model_file("changed-model", 4096);
        let cfg_a = test_args_with_model("modelA", &model, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv,
            client,
            store_dir.clone(),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        // the weights changed size
        let (blob, sidecar) = plant_valid_entry(&store_dir, "p0", &cfg_a, TEST_BUILD);
        std::fs::write(&model, vec![b'n'; 9000]).unwrap();
        service.restore_kv(profile("default"), &cfg_a).await;
        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists() && !sidecar.exists(), "both files went");

        // size honest again, but the mtime moved
        let model_meta = std::fs::metadata(&model).unwrap();
        let mtime_ns = model_meta
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let manifest = KvCacheManifest::for_save(
            TEST_BUILD,
            Slot::default_slot().url_name(),
            &cfg_a,
            model_meta.len(),
            mtime_ns,
            1000,
            4,
            chrono::Utc::now(),
        );
        let name = slot_file_name("p0", &config_key_of(&cfg_a));
        let blob2 = store_dir.join(&name);
        std::fs::write(&blob2, b"blob").unwrap();
        let sidecar2 = inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &store_dir, &name, &manifest,
        )
        .unwrap();
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&model)
            .unwrap();
        file.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3600))
            .unwrap();
        drop(file);

        service.restore_kv(profile("default"), &cfg_a).await;
        assert!(
            posts.lock().unwrap().is_empty(),
            "still no restore - both checks rejected"
        );
        assert!(!blob2.exists() && !sidecar2.exists(), "both files went");
    }

    /// 3.3b: the manifest is internally consistent but belongs to a *different*
    /// configuration (a different model) than the one being restored — rejected.
    #[tokio::test]
    async fn a_mismatched_config_rejects_the_restore() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let store_dir = temp_store_dir("mismatched-config");
        let model_a = temp_model_file("mismatch-a", 4096);
        let model_b = temp_model_file("mismatch-b", 8192);
        let cfg_a = test_args_with_model("modelA", &model_a, ContextSize::T262144);
        let cfg_b = test_args_with_model("modelB", &model_b, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv,
            client,
            store_dir.clone(),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        // an honest entry for cfg_b, filed under cfg_a's blob name: the manifest is
        // consistent with its own fields, but not with the configuration being restored
        let model_b_meta = std::fs::metadata(&model_b).unwrap();
        let mtime_ns = model_b_meta
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let manifest = KvCacheManifest::for_save(
            TEST_BUILD,
            Slot::default_slot().url_name(),
            &cfg_b,
            model_b_meta.len(),
            mtime_ns,
            1000,
            4,
            chrono::Utc::now(),
        );
        let name = slot_file_name("p0", &config_key_of(&cfg_a));
        let blob = store_dir.join(&name);
        std::fs::write(&blob, b"blob").unwrap();
        let sidecar = inference_backends::llamacpp::slotcache::write_manifest_atomic(
            &store_dir, &name, &manifest,
        )
        .unwrap();

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists() && !sidecar.exists(), "both files went");
    }

    /// 3.6 (the P3.3 review's F1): a blob that is not the length its manifest claims is a
    /// save interrupted mid-write under a previous, valid-looking sidecar — the restore
    /// check rejects it (no POST) and both files go, so the state never becomes a
    /// restorable-looking zombie.
    #[test]
    fn a_short_blob_under_an_honest_manifest_is_rejected_by_the_restore_check() {
        let store_dir = temp_store_dir("restore-len-check");
        let model = temp_model_file("restore-len-check", 4096);
        let cfg_a = test_args_with_model("modelA", &model, ContextSize::T262144);
        let (blob, _sidecar) = plant_valid_entry(&store_dir, "p0", &cfg_a, TEST_BUILD);
        // the honest manifest claims the planted 4-byte blob; truncate it
        std::fs::write(&blob, b"bl").unwrap();

        let check = inference_backends::llamacpp::slotcache::check_manifest_for_restore(
            &store_dir,
            &slot_file_name("p0", &config_key_of(&cfg_a)),
            &[TEST_BUILD.to_owned()],
            &cfg_a,
        )
        .unwrap();
        match check {
            inference_backends::llamacpp::slotcache::ManifestCheck::Rejected(reason) => {
                assert!(reason.contains("bytes"), "{reason}");
            }
            other => panic!("expected Rejected, got {other:?}"),
        }
    }

    /// 3.6: the same state through `restore_kv` — rejected, both files deleted, no
    /// restore attempted, the slot proceeds empty.
    #[tokio::test]
    async fn a_short_blob_under_an_honest_manifest_is_rejected_and_deleted() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, _kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("restore-len-delete"), 2048, 64);
        let (blob, sidecar) = plant_valid_entry(&dir, "p0", &cfg_a, TEST_BUILD);
        std::fs::write(&blob, b"bl").unwrap();

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(!blob.exists() && !sidecar.exists(), "both files went");
    }

    /// 3.3b: no known build identity — the restore is skipped and **nothing is deleted**
    /// (the sweep's rule 2 skips the same way: keeping beats deleting what cannot be
    /// matched).
    #[tokio::test]
    async fn an_unknown_build_skips_the_restore_without_deleting() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub.clone(),
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let store_dir = temp_store_dir("unknown-build");
        let model = temp_model_file("unknown-build", 4096);
        let cfg_a = test_args_with_model("modelA", &model, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv,
            client,
            store_dir.clone(),
            2048,
            64,
            Vec::new(), // no build identity known for this run
        );
        let (blob, sidecar) = plant_valid_entry(&store_dir, "p0", &cfg_a, TEST_BUILD);

        service.restore_kv(profile("default"), &cfg_a).await;

        assert!(posts.lock().unwrap().is_empty(), "no restore was attempted");
        assert!(blob.exists(), "the blob is kept");
        assert!(sidecar.exists(), "the sidecar is kept");
    }

    // --- 3.4: the §13 budget policy in `save_kv` --------------------------------

    /// 3.4: an entry over the budget — a valid pair for `stem` whose blob is the sparse
    /// `size_bytes` and whose `last_used_at` is `used` (the LRU key under test). Assumes the
    /// test filesystem leaves at least 1 GiB free after its reserve, so `max_gb = 1`
    /// budgets 1 GiB (this machine: hundreds of GiB).
    fn plant_over_budget_entry(
        dir: &std::path::Path,
        stem: &str,
        cfg: &LlamaCppConfigArgs,
        used: chrono::DateTime<chrono::Utc>,
        size_bytes: u64,
    ) -> String {
        let model = std::fs::metadata(&cfg.model_path).unwrap();
        let mtime_ns = model
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let manifest = KvCacheManifest::for_save(
            TEST_BUILD,
            profile("default").url_name(),
            cfg,
            model.len(),
            mtime_ns,
            1000,
            size_bytes,
            used,
        );
        let name = slot_file_name(stem, &config_key_of(cfg));
        let blob = dir.join(&name);
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&blob)
            .unwrap();
        file.set_len(size_bytes).unwrap();
        inference_backends::llamacpp::slotcache::write_manifest_atomic(dir, &name, &manifest)
            .unwrap();
        name
    }

    /// 3.4: a successful save over the fs-bound budget evicts the oldest entry (never the
    /// one just written) and clears the dirty flag of the save itself.
    #[tokio::test]
    async fn a_successful_save_evicts_the_oldest_entry_when_over_budget() {
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub,
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let dir = temp_store_dir("evict");
        // max_gb = 1 → a 1 GiB budget; the planted entry alone is already over it
        let (service, kv, cfg_a, dir) = persisted_stub_service(port, dir, 2048, 1);
        let default = profile("default");
        let old = plant_over_budget_entry(
            &dir,
            "p2",
            &cfg_a,
            chrono::Utc::now() - chrono::Duration::days(2),
            2 * 1024 * 1024 * 1024,
        );
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_kv(Some(default), &cfg_a).await;

        assert!(!dir.join(&old).exists(), "the oldest blob went");
        assert!(
            !dir.join(inference_backends::llamacpp::slotcache::manifest_file_name(&old).unwrap())
                .exists(),
            "the sidecar went with it"
        );
        let new_name = slot_file_name(default.file_stem(), &config_key_of(&cfg_a));
        assert!(
            dir.join(
                inference_backends::llamacpp::slotcache::manifest_file_name(&new_name).unwrap()
            )
            .exists(),
            "the save's own manifest landed"
        );
        assert!(
            !kv.lock()
                .unwrap()
                .dirty
                .get(&(default, config_key_of(&cfg_a)))
                .copied()
                .unwrap_or(false),
            "the save's dirty flag is cleared"
        );
    }

    /// 3.4: a save that lands the directory within the budget evicts nothing.
    #[tokio::test]
    async fn a_save_within_the_budget_evicts_nothing() {
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub,
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let dir = temp_store_dir("within-budget");
        // max_gb = 4 → a 4 GiB budget; 1 GiB planted + the (stub-written) save fits
        let (service, kv, cfg_a, dir) = persisted_stub_service(port, dir, 2048, 4);
        let default = profile("default");
        let old = plant_over_budget_entry(
            &dir,
            "p2",
            &cfg_a,
            chrono::Utc::now() - chrono::Duration::days(2),
            1024 * 1024 * 1024,
        );
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_kv(Some(default), &cfg_a).await;

        assert!(dir.join(&old).exists(), "within the budget, nothing goes");
        assert!(
            dir.join(inference_backends::llamacpp::slotcache::manifest_file_name(&old).unwrap())
                .exists(),
            "the sidecar stays with it"
        );
    }

    // --- 3.5: `save_current_before_stop` (the `/stop` pre-stop save, design §14) -------

    /// 3.5: a running, dirty slot with a recorded profile saves before the stop — one
    /// `POST /slots/0?action=save` with the right filename, and the dirty flag is cleared.
    #[tokio::test]
    async fn save_current_before_stop_saves_the_running_dirty_slot() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, dir) =
            persisted_stub_service(port, temp_store_dir("stoprun"), 2048, 64);
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_current_before_stop_impl().await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "one save, nothing else");
        assert_eq!(posts[0].0, "save");
        let expected = format!(
            r#"{{"filename":"{}"}}"#,
            slot_file_name("p0", &config_key_of(&cfg_a))
        );
        assert_eq!(posts[0].1, expected, "the right profile's blob");
        assert_eq!(
            kv.lock()
                .unwrap()
                .dirty
                .get(&(default, config_key_of(&cfg_a))),
            Some(&false),
            "the successful save clears the flag"
        );
    }

    /// 3.5: `Starting` counts as running — a model that is still loading has a
    /// configuration to save, and the slot's context is what it will hold once served.
    #[tokio::test]
    async fn save_current_before_stop_saves_a_starting_slot() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("stopstarting"), 2048, |cfg| {
                LlamaCppProcessState::Starting(run_config(cfg))
            });
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        plant_stub_blob(&dir, &slot_file_name("p0", &config_key_of(&cfg_a)));

        service.save_current_before_stop_impl().await;

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].0, "save");
    }

    /// 3.5: nothing running (or known) — `Stopped` is a no-op, the stop proceeds with no
    /// save attempted.
    #[tokio::test]
    async fn save_current_before_stop_is_a_no_op_when_the_slot_is_stopped() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, _dir) =
            persisted_switch_service(port, temp_store_dir("stopstopped"), 2048, |_cfg| {
                LlamaCppProcessState::Stopped
            });
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));

        service.save_current_before_stop_impl().await;

        assert!(
            posts.lock().unwrap().is_empty(),
            "nothing to save - not even a GET /slots"
        );
    }

    /// 3.5: inherits the 3.2c no-op branches — a running slot with no recorded profile
    /// has nothing to save for.
    #[tokio::test]
    async fn save_current_before_stop_is_a_no_op_without_a_profile() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("stoppof"), 2048, 64);
        kv.lock()
            .unwrap()
            .mark_dirty(profile("default"), &config_key_of(&cfg_a));
        // current_slot stays `None`

        service.save_current_before_stop_impl().await;

        assert!(posts.lock().unwrap().is_empty());
    }

    /// 3.5: inherits the 3.2c no-op branches — a clean slot is never written (§13),
    /// even at a manual stop.
    #[tokio::test]
    async fn save_current_before_stop_is_a_no_op_on_a_clean_slot() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, _kv, _cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("stopclean"), 2048, 64);
        // no `mark_dirty`, no `current_slot` — nothing was ever forwarded

        service.save_current_before_stop_impl().await;

        assert!(posts.lock().unwrap().is_empty());
    }

    // --- 3.2d: the §9 case table in `ensure_requested_languagemodel_is_served` -----

    /// A controllable stub backend: the slot table serves `tokens` prompt tokens and
    /// save/restore fail on demand. Returns the backend plus the failure flags and the
    /// recorded POSTs (in arrival order).
    fn controllable_stub(
        tokens: u64,
    ) -> (
        StubSlotBackend,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        Arc<std::sync::Mutex<Vec<(String, String)>>>,
    ) {
        let fail_save = Arc::new(AtomicBool::new(false));
        let fail_restore = Arc::new(AtomicBool::new(false));
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            StubSlotBackend {
                slot: Arc::new(std::sync::Mutex::new(SlotInfo {
                    id: 0,
                    is_processing: false,
                    n_prompt_tokens: tokens,
                })),
                fail_save: fail_save.clone(),
                fail_restore: fail_restore.clone(),
                posts: posts.clone(),
            },
            fail_save,
            fail_restore,
            posts,
        )
    }

    /// A persisted service with both `cfg_a` and `cfg_b` resolvable and `initial` as the
    /// LLM state — the common setup of the §9 case-table tests.
    fn persisted_switch_service(
        port: u16,
        store_dir: PathBuf,
        min_tokens: usize,
        initial: impl FnOnce(&Arc<LlamaCppConfigArgs>) -> LlamaCppProcessState,
    ) -> (
        DefaultModelsService,
        Arc<std::sync::Mutex<KvSlotState>>,
        Arc<LlamaCppConfigArgs>,
        Arc<LlamaCppConfigArgs>,
        PathBuf,
    ) {
        // 3.3a: the manifest is honest about the model files, so they must exist
        let model_a = temp_model_file("switch-a", 4096);
        let model_b = temp_model_file("switch-b", 8192);
        let cfg_a = test_args_with_model("modelA", &model_a, ContextSize::T262144);
        let cfg_b = test_args_with_model("modelB", &model_b, ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(initial(&cfg_a))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
        });
        let client = KvSlotClient::create_adapter(port, None);
        (
            build_persisted_service(
                llm,
                emb,
                loader,
                kv.clone(),
                client,
                store_dir.clone(),
                min_tokens,
                64,
                // 3.3a: this run knows its build identity, so the manifest is written
                vec![("/usr/bin/true".to_owned(), "b11829-184f65360".to_owned())],
            ),
            kv,
            cfg_a,
            cfg_b,
            store_dir,
        )
    }

    /// §9 case 1, `current_slot == Some(profile)`: the wanted configuration is running
    /// and the slot already holds this profile's context — no save, no restore, no start.
    #[tokio::test]
    async fn a_matching_config_on_the_same_profile_performs_no_kv_actions() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, _dir) =
            persisted_switch_service(port, temp_store_dir("case1a"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let default = profile("default");
        kv.lock()
            .unwrap()
            .mark_dirty(default, &config_key_of(&cfg_a));
        kv.lock().unwrap().current_slot = Some(default);

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();

        assert!(posts.lock().unwrap().is_empty(), "no save, no restore");
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(default));
        assert_eq!(
            kv.dirty.get(&(default, config_key_of(&cfg_a))),
            Some(&true),
            "the forwarded request keeps the flag dirty"
        );
    }

    /// §9 case 1, `current_slot != profile`: the profile-only switch saves the outgoing
    /// profile's blob and restores the requested one's — no restart (the whole point).
    #[tokio::test]
    async fn a_matching_config_on_another_profile_saves_then_restores() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("case1b"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let key = config_key_of(&cfg_a);
        let slot1 = profile("slot-1");
        // the outgoing profile's context is dirty and savable; the requested one's blob
        // exists from an earlier save
        kv.lock().unwrap().mark_dirty(profile("default"), &key);
        kv.lock().unwrap().current_slot = Some(profile("default"));
        plant_valid_entry(&dir, "p1", &cfg_a, TEST_BUILD);
        // the outgoing profile's blob the save will stat (the stub reports 4096)
        plant_stub_blob(&dir, &slot_file_name("p0", &key));

        service
            .ensure_requested_languagemodel_is_served(slot1, "modelA", &no_cancel())
            .await
            .unwrap();

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 2, "save then restore");
        assert_eq!(posts[0].0, "save");
        assert_eq!(
            posts[0].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p0", &key))
        );
        assert_eq!(posts[1].0, "restore");
        assert_eq!(
            posts[1].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p1", &key))
        );
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(slot1));
        assert_eq!(
            kv.dirty.get(&(profile("default"), key.clone())),
            Some(&false),
            "cleared by the successful save"
        );
        assert_eq!(
            kv.dirty.get(&(slot1, key)),
            Some(&true),
            "the new profile is dirty"
        );
    }

    /// §9 case 1 with no recorded profile: the save is a no-op (nothing to save for) and
    /// only the requested profile's blob is restored.
    #[tokio::test]
    async fn a_matching_config_with_no_current_profile_restores_only() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("case1c"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let key = config_key_of(&cfg_a);
        let default = profile("default");
        kv.lock().unwrap().mark_dirty(default, &key);
        // current_slot is None: the save must be a no-op
        plant_valid_entry(&dir, "p0", &cfg_a, TEST_BUILD);

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "the restore only");
        assert_eq!(posts[0].0, "restore");
        assert_eq!(
            posts[0].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p0", &key))
        );
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(default));
        assert_eq!(kv.dirty.get(&(default, key)), Some(&true));
    }

    /// §9 case 2, a switch: the running configuration is saved *before* the stop (the
    /// recorded POST order proves it — the start lands in between), then the requested
    /// profile's blob is restored after the wait.
    #[tokio::test]
    async fn a_switch_saves_the_running_config_before_the_stop() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("case2a"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let key_a = config_key_of(&cfg_a);
        let key_b = config_key_of(&cfg_b);
        let slot1 = profile("slot-1");
        kv.lock().unwrap().mark_dirty(profile("default"), &key_a);
        kv.lock().unwrap().current_slot = Some(profile("default"));
        plant_valid_entry(&dir, "p1", &cfg_b, TEST_BUILD);
        // the running configuration's blob the pre-stop save will stat
        plant_stub_blob(&dir, &slot_file_name("p0", &key_a));

        service
            .ensure_requested_languagemodel_is_served(slot1, "modelB", &no_cancel())
            .await
            .unwrap();

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 2, "pre-stop save then post-wait restore");
        assert_eq!(posts[0].0, "save");
        assert_eq!(
            posts[0].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p0", &key_a))
        );
        assert_eq!(posts[1].0, "restore");
        assert_eq!(
            posts[1].1,
            format!(r#"{{"filename":"{}"}}"#, slot_file_name("p1", &key_b))
        );
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(slot1));
        assert_eq!(
            kv.last_known_cfg, None,
            "served again - the state carries it"
        );
        assert_eq!(
            kv.dirty.get(&(profile("default"), key_a)),
            Some(&false),
            "cleared by the pre-stop save"
        );
        assert_eq!(kv.dirty.get(&(slot1, key_b)), Some(&true));
    }

    /// §9 case 2, nothing running and no recorded profile: the save is a no-op, the
    /// restore has no blob — a cold start proceeds empty.
    #[tokio::test]
    async fn a_switch_with_nothing_running_restores_only() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, _cfg_b, _dir) =
            persisted_switch_service(port, temp_store_dir("case2b"), 2048, |_| {
                LlamaCppProcessState::Stopped
            });
        let default = profile("default");

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();

        assert!(
            posts.lock().unwrap().is_empty(),
            "no save, no blob to restore"
        );
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(default));
        assert_eq!(kv.dirty.get(&(default, config_key_of(&cfg_a))), Some(&true));
    }

    /// §9 case 2 with the pre-stop save gated: the slot holds fewer than `min_tokens`
    /// tokens, so the save is skipped (the flag survives) while the restore still runs.
    #[tokio::test]
    async fn a_switch_skips_the_pre_stop_save_below_min_tokens() {
        let (stub, _fail_save, _fail_restore, posts) = controllable_stub(1000);
        let port = spawn_stub_slot_server(stub).await;
        let (service, kv, cfg_a, cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("case2c"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let key_a = config_key_of(&cfg_a);
        let slot1 = profile("slot-1");
        kv.lock().unwrap().mark_dirty(profile("default"), &key_a);
        kv.lock().unwrap().current_slot = Some(profile("default"));
        plant_valid_entry(&dir, "p1", &cfg_b, TEST_BUILD);

        service
            .ensure_requested_languagemodel_is_served(slot1, "modelB", &no_cancel())
            .await
            .unwrap();

        let posts = posts.lock().unwrap();
        assert_eq!(posts.len(), 1, "the save was gated, the restore ran");
        assert_eq!(posts[0].0, "restore");
        assert_eq!(
            kv.lock().unwrap().dirty.get(&(profile("default"), key_a)),
            Some(&true),
            "skipped, not cleared"
        );
    }

    /// §9 case 2 with a failing pre-stop save: the flag is kept (3.2c) and the switch
    /// still completes — the save is best-effort, the request is unaffected (design §3.4).
    #[tokio::test]
    async fn a_failed_pre_stop_save_keeps_the_flag_and_the_switch_completes() {
        let (stub, fail_save, _fail_restore, posts) = controllable_stub(5000);
        let port = spawn_stub_slot_server(stub).await;
        fail_save.store(true, Ordering::SeqCst);
        let (service, kv, cfg_a, cfg_b, dir) =
            persisted_switch_service(port, temp_store_dir("case2d"), 2048, |cfg| {
                LlamaCppProcessState::Running(run_config(cfg))
            });
        let key_a = config_key_of(&cfg_a);
        let slot1 = profile("slot-1");
        kv.lock().unwrap().mark_dirty(profile("default"), &key_a);
        kv.lock().unwrap().current_slot = Some(profile("default"));
        plant_valid_entry(&dir, "p1", &cfg_b, TEST_BUILD);

        service
            .ensure_requested_languagemodel_is_served(slot1, "modelB", &no_cancel())
            .await
            .unwrap();

        let posts = posts.lock().unwrap();
        assert_eq!(
            posts.len(),
            2,
            "the save was attempted, the restore still ran"
        );
        assert_eq!(posts[0].0, "save");
        assert_eq!(posts[1].0, "restore");
        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(slot1));
        assert_eq!(
            kv.dirty.get(&(profile("default"), key_a)),
            Some(&true),
            "kept on failure"
        );
    }

    // ---------------------------------------------------------------------------------------
    // P5.2 — the tracked chat model (D44/D45): who resolves the model, and who may record it
    // ---------------------------------------------------------------------------------------

    /// A service whose loader knows `modelA`/`modelB`, with the slot running `modelA`.
    fn chat_model_service() -> (DefaultModelsService, Arc<std::sync::Mutex<KvSlotState>>) {
        let cfg_a = test_args("modelA", "/models/a.gguf", ContextSize::T8192);
        let cfg_b = test_args("modelB", "/models/b.gguf", ContextSize::T8192);
        // a model-less chat request resolves to the deployment default (`DEFAULT_LLM`, or the
        // env override) — that name must resolve here too, or the fixture would test a 503
        let mut configs = HashMap::from([
            ("modelA".to_owned(), cfg_a.clone()),
            ("modelB".to_owned(), cfg_b.clone()),
        ]);
        configs.insert(crate::DEFAULT_LLM.to_owned(), cfg_a.clone());
        if let Ok(override_name) = std::env::var(crate::DEFAULT_LLM_ENV) {
            configs.insert(override_name, cfg_a.clone());
        }
        let loader = Arc::new(TestLoader { configs });
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            None,
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let service = build_service(llm, emb, loader, kv.clone(), None);
        (service, kv)
    }

    /// The chat route records what it served, and a later model-less chat request follows it
    /// instead of "whatever the process happens to run" (the D44 bug).
    #[tokio::test]
    async fn the_chat_route_tracks_the_alias_it_served() {
        let (service, kv) = chat_model_service();

        // nothing tracked, no command -> the default, and that is what gets recorded
        let served = service
            .ensure_chat_model_is_served(None, &no_cancel())
            .await
            .unwrap();
        assert_eq!(served, service.get_default_languagemodel_alias());
        assert_eq!(
            kv.lock().unwrap().chat_model_alias.as_deref(),
            Some(served.as_str())
        );

        // `/model modelB` -> served and recorded; the next model-less request follows it
        let served = service
            .ensure_chat_model_is_served(Some("modelB".to_owned()), &no_cancel())
            .await
            .unwrap();
        assert_eq!(served, "modelB");
        let next = service
            .ensure_chat_model_is_served(None, &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            next, "modelB",
            "a model-less chat request follows the tracked alias"
        );
        assert_eq!(service.current_chat_model().await, "modelB");
    }

    /// An API request on a slot profile serves its own model and must **not** change what the
    /// chat converses with (D45).
    #[tokio::test]
    async fn an_api_request_never_changes_the_tracked_chat_model() {
        let (service, kv) = chat_model_service();
        service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .unwrap();
        assert_eq!(service.current_chat_model().await, "modelA");

        service
            .ensure_api_model_is_served(profile("slot-1"), "modelB", &no_cancel())
            .await
            .unwrap();

        assert_eq!(
            service.current_chat_model().await,
            "modelA",
            "an API route must not re-target the chat"
        );
        assert_eq!(
            kv.lock().unwrap().chat_model_alias.as_deref(),
            Some("modelA")
        );
    }

    /// A tracked alias that no longer resolves (agent file removed/renamed) must not pin every
    /// model-less chat request to a 503: it is dropped and the default is used.
    #[tokio::test]
    async fn an_unresolvable_tracked_alias_falls_back_and_is_forgotten() {
        let (service, kv) = chat_model_service();
        kv.lock()
            .unwrap()
            .set_chat_model_alias("ghost-agent".to_owned());

        assert_eq!(
            service.current_chat_model().await,
            service.get_default_languagemodel_alias()
        );
        assert!(
            kv.lock().unwrap().chat_model_alias.is_none(),
            "the unresolvable alias is dropped, not kept"
        );
    }

    /// P5.6: the tracked chat model is restored from `<kv-dir>/chat_model.json` at startup —
    /// but only while the name still resolves (a renamed/retired agent must not pin the
    /// fallback; the file stays, to be overwritten by the first successful activation).
    #[tokio::test]
    async fn the_persisted_chat_model_is_restored_only_while_it_resolves() {
        let dir = temp_store_dir("p56-restore");
        let cfg_a = test_args("modelA", "/models/a.gguf", ContextSize::T8192);
        let mut configs = HashMap::from([("modelA".to_owned(), cfg_a.clone())]);
        configs.insert(crate::DEFAULT_LLM.to_owned(), cfg_a.clone());
        let loader = Arc::new(TestLoader { configs });
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv.clone(),
            KvSlotClient::create_adapter(1, None),
            dir.clone(),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        std::fs::write(dir.join("chat_model.json"), "{\"alias\": \"modelA\"}").unwrap();
        service.restore_persisted_chat_model().await;
        assert_eq!(
            kv.lock().unwrap().chat_model_alias.as_deref(),
            Some("modelA"),
            "a resolvable persisted name is adopted"
        );

        kv.lock().unwrap().forget_chat_model_alias();
        std::fs::write(dir.join("chat_model.json"), "{\"alias\": \"ghost-agent\"}").unwrap();
        service.restore_persisted_chat_model().await;
        assert!(
            kv.lock().unwrap().chat_model_alias.is_none(),
            "an unresolvable persisted name is not adopted"
        );
        assert!(
            dir.join("chat_model.json").exists(),
            "the stale file stays — the next activation overwrites it"
        );
    }

    /// P5.6: a successful chat activation writes `<kv-dir>/chat_model.json`; the forget path
    /// (an alias that no longer resolves) removes it, so the file never outlives its name.
    #[tokio::test]
    async fn a_chat_activation_persists_and_a_forget_removes_the_chat_model_file() {
        let dir = temp_store_dir("p56-persist");
        let cfg_a = test_args("modelA", "/models/a.gguf", ContextSize::T8192);
        let mut configs = HashMap::from([("modelA".to_owned(), cfg_a.clone())]);
        configs.insert(crate::DEFAULT_LLM.to_owned(), cfg_a.clone());
        let loader = Arc::new(TestLoader { configs });
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            None,
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let service = build_persisted_service(
            llm,
            emb,
            loader,
            kv.clone(),
            KvSlotClient::create_adapter(1, None),
            dir.clone(),
            2048,
            64,
            vec![("/usr/bin/true".to_owned(), TEST_BUILD.to_owned())],
        );

        service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .unwrap();
        let path = dir.join("chat_model.json");
        let file: ChatModelFile =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            file.alias, "modelA",
            "the activation wrote the persisted name"
        );

        std::fs::write(&path, "{\"alias\": \"ghost-agent\"}").unwrap();
        kv.lock()
            .unwrap()
            .set_chat_model_alias("ghost-agent".to_owned());
        assert_eq!(
            service.current_chat_model().await,
            service.get_default_languagemodel_alias()
        );
        assert!(
            !path.exists(),
            "the forgotten alias must not outlive its file"
        );
    }

    /// A failed activation records nothing — the tracked alias keeps pointing at a model that
    /// actually got served.
    #[tokio::test]
    async fn a_failed_chat_activation_does_not_record() {
        let (service, kv) = chat_model_service();
        service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .unwrap();

        let failed = service
            .ensure_chat_model_is_served(Some("does-not-exist".to_owned()), &no_cancel())
            .await;
        assert!(
            failed.is_err(),
            "an unresolvable model is a 503, never a fallback"
        );
        assert_eq!(
            kv.lock().unwrap().chat_model_alias.as_deref(),
            Some("modelA"),
            "the failed attempt must not overwrite the tracked alias"
        );
    }

    /// D68: a **deliberate refusal** is answered on the first attempt, carrying the backend's reason.
    /// Before this the guard's refusal arrived as a plain death, so the wait loop re-issued the start
    /// `MAX_CONSECUTIVE_DEATHS` (4) times and the client got a generic `503` whose only explanation
    /// was in the log.
    #[tokio::test]
    async fn a_refusal_stops_the_wait_after_one_attempt_and_carries_its_reason() {
        let reason = "it declares 82 GiB but its weights alone are 103 GiB";
        let (service, llm) = service_whose_backend_refuses(reason);

        let error = service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .expect_err("a refusal must not report success");

        assert_eq!(error, ActivationError::Refused(reason.to_owned()));
        assert_eq!(
            llm.starts.load(Ordering::SeqCst),
            1,
            "exactly one attempt: a refusal is not a crash loop"
        );
    }

    /// D68's other half: a **transient** refusal (the `MemAvailable` shortfall that appears for a
    /// moment after the previous backend is killed — measured 83 ms with ~29 GiB still on their way
    /// back to the kernel) is retried instead of failing the request, because the same start succeeds
    /// a moment later.
    #[tokio::test]
    async fn a_transient_refusal_is_retried_and_then_serves() {
        let cfg = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::refusing_transiently(
            TestController::new(
                Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
                Some(kv.clone()),
                false,
            ),
            "MemAvailable is only 92.8 GiB (short by 24.2 GiB)",
            1,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg)]),
        });
        let service = build_service(llm.clone(), emb, loader, kv, None);

        service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .expect("a transient refusal must not fail the request");
        assert_eq!(
            llm.starts.load(Ordering::SeqCst),
            2,
            "one refused attempt, then the successful one"
        );
    }

    /// A transient refusal that never resolves still ends in the *reason*, not a bare failure.
    #[tokio::test]
    async fn a_transient_refusal_that_never_resolves_reports_its_reason() {
        let cfg = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let reason = "MemAvailable is only 92.8 GiB (short by 24.2 GiB)";
        let llm = TestController::refusing_transiently(
            TestController::new(
                Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
                Some(kv.clone()),
                false,
            ),
            reason,
            usize::MAX,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg)]),
        });
        let service = build_service(llm.clone(), emb, loader, kv, None);

        let error = service
            .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
            .await
            .expect_err("it never becomes servable");
        assert_eq!(error, ActivationError::Refused(reason.to_owned()));
        assert_eq!(
            llm.starts.load(Ordering::SeqCst),
            4,
            "the retry budget, and no more"
        );
    }

    /// D75: two names of one configuration group are **one process**. Naming the second must not
    /// stop, save, restart or reload anything — before this, the full-struct comparison made an
    /// alias-only change look like a model switch (measured live: three names, three spawns, two
    /// kills), and the alias is not part of the KV identity (`config_key_of` hashes model path, ctx,
    /// cache types, flash-attn only), so nothing has to be saved either.
    #[tokio::test]
    async fn an_alias_only_switch_restarts_nothing_and_tracks_the_new_name() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelA-thinking", "/m/a.gguf", ContextSize::T262144);
        assert_eq!(
            cfg_a.group_key(),
            cfg_b.group_key(),
            "the two names must be one group for this test to mean anything"
        );
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelA-thinking".to_owned(), cfg_b.clone()),
            ]),
            false,
        );

        let served = service
            .ensure_chat_model_is_served(Some("modelA-thinking".to_owned()), &no_cancel())
            .await
            .unwrap();

        assert_eq!(served, "modelA-thinking");
        assert_eq!(
            llm.starts.load(Ordering::SeqCst),
            0,
            "no start was issued: the running process already serves this group"
        );
        // the tracked name follows the request even though the process did not change
        assert_eq!(service.current_chat_model().await, "modelA-thinking");
        // and the KV state still says what the *process* holds
        let kv = kv.lock().unwrap();
        assert_eq!(
            kv.last_known_cfg.as_ref().map(|cfg| cfg.alias.clone()),
            None,
            "nothing was remembered as a switch-away: no model switch happened"
        );
    }

    /// a service whose LLM backend refuses every start with `reason` (D68)
    fn service_whose_backend_refuses(reason: &str) -> (DefaultModelsService, Arc<TestController>) {
        let cfg = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::refusing(
            TestController::new(
                Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
                Some(kv.clone()),
                false,
            ),
            reason,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg)]),
        });
        (build_service(llm.clone(), emb, loader, kv, None), llm)
    }

    // -----------------------------------------------------------------------
    // P6.1 / D51 — the stable-diffusion borrow
    // -----------------------------------------------------------------------

    /// The borrow's order, on a **dirty** profile: save the running context → stop **both** backends →
    /// clear the KV claims. The restore is the next chat request's job (lazy), so nothing is loaded here.
    #[tokio::test]
    async fn a_render_borrow_saves_a_dirty_profile_then_stops_both_and_clears_the_claims() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub,
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, cfg_a, _dir) =
            persisted_stub_service(port, temp_store_dir("borrow"), 2048, 64);
        let default = profile("default");
        {
            let mut state = kv.lock().unwrap();
            state.set_current_slot(default);
            // the chat conversed: the slot's context is worth saving (and llama.cpp is "running")
            state.mark_dirty(default, &config_key_of(&cfg_a));
        }

        let borrow = service
            .borrow_pool_for_render()
            .await
            .expect("the borrow must succeed");

        let posted = posts.lock().unwrap().clone();
        assert_eq!(
            posted.len(),
            1,
            "exactly one save before the render: {posted:?}"
        );
        assert_eq!(posted[0].0, "save", "got: {:?}", posted[0]);
        assert!(
            posted[0].1.contains("\"filename\":\"p0__"),
            "the chat profile's blob is the thing protected: {:?}",
            posted[0]
        );
        assert!(
            matches!(
                service
                    .llamacpp_languagemodel_controller
                    .get_llamacpp_state()
                    .await,
                LlamaCppProcessState::Stopped
            ),
            "the LLM must release the pool"
        );
        assert!(
            matches!(
                service
                    .llamacpp_embeddingmodel_controller
                    .get_llamacpp_state()
                    .await,
                LlamaCppProcessState::Stopped
            ),
            "the embeddings backend must release the pool too (D48/D51)"
        );
        let claims = kv.lock().unwrap();
        assert!(
            claims.current_slot.is_none(),
            "the claims cannot survive a stop"
        );
        assert!(claims.last_known_cfg.is_none());
        drop(claims);
        drop(borrow);
    }

    /// A **clean** slot writes nothing (the SSD-wear rule, §13) but still releases the pool.
    #[tokio::test]
    async fn a_render_borrow_on_a_clean_slot_saves_nothing() {
        let posts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = Arc::new(std::sync::Mutex::new(SlotInfo {
            id: 0,
            is_processing: false,
            n_prompt_tokens: 5000,
        }));
        let port = spawn_stub_slot_server(StubSlotBackend {
            slot: stub,
            fail_save: Arc::new(AtomicBool::new(false)),
            fail_restore: Arc::new(AtomicBool::new(false)),
            posts: posts.clone(),
        })
        .await;
        let (service, kv, _cfg, _dir) =
            persisted_stub_service(port, temp_store_dir("borrow-clean"), 2048, 64);
        kv.lock().unwrap().set_current_slot(profile("default"));

        let borrow = service.borrow_pool_for_render().await.unwrap();

        assert!(
            posts.lock().unwrap().is_empty(),
            "a clean slot is never written"
        );
        assert!(matches!(
            service
                .llamacpp_embeddingmodel_controller
                .get_llamacpp_state()
                .await,
            LlamaCppProcessState::Stopped
        ));
        drop(borrow);
    }

    /// D51 item 2, and "only one SD prompt at a time": while a render holds the pool, a chat request
    /// **waits** on the one activation lock — it must not load a model next to a live `sd-cli` (§29d).
    #[tokio::test]
    async fn a_chat_request_waits_while_the_pool_is_borrowed() {
        let cfg = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, _kv) = service_with(
            LlamaCppProcessState::Stopped,
            HashMap::from([("modelA".to_owned(), cfg)]),
            false,
        );
        let service = Arc::new(service);

        let borrow = service.borrow_pool_for_render().await.unwrap();
        let waiter = {
            let service = service.clone();
            tokio::spawn(async move {
                service
                    .ensure_chat_model_is_served(Some("modelA".to_owned()), &no_cancel())
                    .await
            })
        };
        // give the waiter every chance to (wrongly) start the backend
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            llm.starts.load(Ordering::SeqCst),
            0,
            "no model may load while the render owns the pool"
        );
        assert!(!waiter.is_finished());

        drop(borrow);
        let result = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("the waiter must proceed once the borrow is released")
            .unwrap();
        assert!(result.is_ok());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
    }
}
