use crate::domain::ports::{
    ActivationError, LlamaCppControllerOutPort, ModelLoaderOutPort, ModelsServiceInPort,
    PoolBorrow, RequestCancel, SlotCacheCapability, SlotCacheOutPort, SlotObservation,
};
use crate::domain::slot::Slot;
use async_trait::async_trait;
use inference_backends::{LlamaCppConfigArgs, LlamaCppProcessState, LlamaCppRunConfig};
use staticmodelconfig::ModelList;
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
/// * `last_n_prompt_tokens` — the slot's `n_prompt_tokens` as last observed per
///   **slot** (C1b, 2026-10-29; re-keyed by B1c, which deleted the cache key from the gateway):
///   a decrease between observations is a WARN — a divergence (`seq_rm`) or an eviction discarded
///   the prefix since the last request.
#[derive(Debug, Default)]
pub struct KvSlotState {
    pub current_slot: Option<Slot>,
    pub last_known_cfg: Option<Arc<LlamaCppConfigArgs>>,
    pub last_n_prompt_tokens: HashMap<Slot, u64>,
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
    /// the engine's slot cache (design §5, **step B1c**): `None` = this run persists nothing.
    /// Everything about *how* a slot is persisted — the file, its header, the gates, the budget —
    /// belongs to the engine behind this port; the gateway only asks for a save or a restore.
    kv_slot_cache: Option<Arc<dyn SlotCacheOutPort>>,
    /// Where the gateway keeps **its own** persisted state — today only the tracked chat model
    /// (P5.6). It is the cache *root*, not the engine's store directory: the engine owns that one
    /// and the gateway must not write into (or reason about) it. `None` = persistence off for this
    /// run, so nothing is read or written.
    state_dir: Option<PathBuf>,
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
    /// P5.6: the on-disk form of the tracked chat model, in the gateway's **own** state directory
    /// (`<cache root>/chat_model.json` since B1c — it used to sit inside the KV store, which the
    /// engine owns now and the gateway must not write into). It is gateway state, not a cache entry:
    /// the engine's sweep never sees this directory, so no "ignore this file name" rule is needed.
    const CHAT_MODEL_FILE: &'static str = "chat_model.json";

    /// P5.6: the tracked chat model survives a restart. Only a name that **still resolves** is
    /// adopted: a file left behind by a renamed/retired agent must not pin the fallback — it is
    /// left in place and overwritten by the first successful chat activation.
    pub async fn restore_persisted_chat_model(&self) {
        let Some(dir) = self
            .state_dir
            .as_ref()
            .filter(|_| self.is_kv_persistence_enabled())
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
            .state_dir
            .as_ref()
            .filter(|_| self.is_kv_persistence_enabled())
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
            .state_dir
            .as_ref()
            .filter(|_| self.is_kv_persistence_enabled())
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
        kv_slot_cache: Option<Arc<dyn SlotCacheOutPort>>,
        state_dir: Option<PathBuf>,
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
            kv_slot_cache,
            state_dir,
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

    /// Persist the running slot's context through the **engine's** cache (B1c, design §5).
    ///
    /// The gateway no longer knows a file name, a header or a cache key: the engine decides whether
    /// there is anything worth writing (`min_tokens`, "a clean slot is never written"), whether the
    /// filesystem can take it, what the blob is called and what goes next to it. This method is the
    /// gateway's half of the §9 ordering only — *when* a save happens, and that it happens **before**
    /// the stop that would drop the context.
    ///
    /// Best-effort by construction: `None` means nothing was written (the engine has already logged
    /// why) and the request is unaffected.
    async fn save_kv(&self, profile: Option<Slot>) {
        let Some(cache) = &self.kv_slot_cache else {
            trace!("kv-save: persistence disabled for this run - no-op");
            return;
        };
        let Some(profile) = profile else {
            trace!("kv-save: no profile to save for - no-op");
            return;
        };
        if cache.capability() == SlotCacheCapability::None {
            trace!("kv-save: the engine cannot persist a slot - no-op");
            return;
        }
        trace!("kv-save: asking the engine to persist slot '{profile}'");
        cache.save(profile).await;
    }

    /// Restore the requested slot's context through the engine's cache (B1c), after the
    /// configuration is served and before the first request is forwarded.
    ///
    /// A first-use profile simply proceeds with an empty slot; anything the engine refuses (no blob,
    /// a header that does not match this configuration, a failed load) is logged there and leaves the
    /// slot empty.
    async fn restore_kv(&self, profile: Slot) {
        let Some(cache) = &self.kv_slot_cache else {
            trace!("kv-restore: persistence disabled for this run - no-op");
            return;
        };
        if cache.capability() == SlotCacheCapability::None {
            trace!("kv-restore: the engine cannot persist a slot - no-op");
            return;
        }
        cache.restore(profile).await;
    }

    /// The `/stop` pre-stop save and the graceful-shutdown hook (3.5, 4.1): persist the running
    /// slot, then let the caller stop the backends. Under the activation lock — the save must
    /// observe the same "which profile holds the slot" that the stop is about to destroy.
    async fn save_current_before_stop_impl(&self) {
        let _activation = self.activation_lock.lock().await;
        let state = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await;
        match &state {
            LlamaCppProcessState::Running(_) | LlamaCppProcessState::Starting(_) => {}
            _ => {
                trace!("kv-stop: the LLM slot is not running - nothing to save");
                return;
            }
        }
        let profile = self.kv_state.lock().unwrap().current_slot;
        self.save_kv(profile).await;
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
                    self.save_kv(current_slot).await;
                    self.restore_kv(profile).await;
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
                let save_profile = {
                    let kv_state = self.kv_state.lock().unwrap();
                    kv_state
                        .current_slot
                        .filter(|_| kv_state.last_known_cfg.is_some())
                };
                self.save_kv(save_profile).await;

                trace!("ensuring profile '{profile}' serves '{requested_model}'");
                self.wait_until_served(
                    &self.llamacpp_languagemodel_controller,
                    "languagemodel",
                    requested_model,
                    cancel,
                )
                .await?;

                // the wanted configuration is served — install the requested profile's context
                self.restore_kv(profile).await;

                let mut kv_state = self.kv_state.lock().unwrap();
                kv_state.set_current_slot(profile);
                kv_state.forget_config();
            }
        }

        // C1b (2026-10-29): make KV loss on the one slot visible. The engine's view as of *now* is
        // the state left behind by the previous request, so a shrunken `n_prompt_tokens` names the
        // loss that happened since the last observation, and a busy slot means a second client
        // queued on the one slot while this request was being admitted.
        if let Some(cache) = &self.kv_slot_cache
            && let Some(observation) = cache.slot_state(profile).await
        {
            let (busy, shrank) =
                observe_slot(&mut self.kv_state.lock().unwrap(), profile, observation);
            if busy {
                warn!(
                    "slot 0 is processing while a new chat request starts for profile '{profile}' - a second client queued on the one slot; interleaved conversations discard each other's KV prefix"
                );
            }
            if let Some((prev, now)) = shrank {
                warn!(
                    "KV prefix for '{profile}' shrank {prev} -> {now} tokens - a divergence (or eviction) discarded the cache since the last request"
                );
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
        // B1c: the engine answers, not a gateway flag. `capability: None` = persistence simply
        // absent, which is exactly what the `/model` readout must report.
        self.kv_slot_cache
            .as_ref()
            .is_some_and(|cache| cache.capability() != SlotCacheCapability::None)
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
                        self.save_kv(Some(profile)).await;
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
                let capabilities = agent.configuration.capabilities();
                // Every name the profile answers to (its own + aliases, P5.3), each filtered by its
                // own `listed-variants` (D87: nothing is advertised unless the file lists it; an
                // absent key and `[]` mean the same). Listing only trims discovery - an
                // unadvertised id is still served when a client asks for it.
                for id in agent.advertised_model_ids() {
                    trace!("adding model '{id}' to list");
                    model_list.add_agent(
                        id,
                        capabilities.clone(),
                        &agent.meta,
                        agent.configuration.vocab_type.unwrap_or(0),
                    );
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
    observation: SlotObservation,
) -> (bool, Option<(u64, u64)>) {
    // B1c: tracked per **slot**, not per (slot, cache key) — the key belonged to the cache the
    // engine now owns, and only one configuration is served per slot at a time
    let mut shrank = None;
    if let Some(prev) = kv_state.last_n_prompt_tokens.get(&profile)
        && observation.n_prompt_tokens < *prev
    {
        shrank = Some((*prev, observation.n_prompt_tokens));
    }
    kv_state
        .last_n_prompt_tokens
        .insert(profile, observation.n_prompt_tokens);
    (observation.is_processing, shrank)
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
        let service = build_service(llm, emb, loader, kv, Some(FakeSlotCache::new()), None);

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
        let service = build_service(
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
            Some(FakeSlotCache::new()),
            None,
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
    /// A real model file under `$TMPDIR` — needed wherever a path must exist (or carry an mtime).
    fn temp_model_file(label: &str, bytes: usize) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("gw-model-{label}-{unique}.gguf"));
        std::fs::write(&path, vec![0u8; bytes]).unwrap();
        path
    }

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
            lora_path: None,
            lora_scale: None,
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

    /// The service under test: `cache` is the engine's slot cache as a port (`None` = persistence
    /// off for this run), `state_dir` is where the gateway keeps its own state (P5.6).
    fn build_service(
        llm: Arc<TestController>,
        emb: Arc<TestController>,
        loader: Arc<TestLoader>,
        kv: Arc<std::sync::Mutex<KvSlotState>>,
        cache: Option<Arc<dyn SlotCacheOutPort>>,
        state_dir: Option<PathBuf>,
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
            kv_slot_cache: cache,
            state_dir,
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
        let service = build_service(llm.clone(), emb, loader, kv.clone(), None, None);
        (service, llm, kv)
    }

    /// A running `modelA` with a fake engine behind the port.
    fn service_with_cache(
        cfg: Arc<LlamaCppConfigArgs>,
        cache: Arc<FakeSlotCache>,
    ) -> (DefaultModelsService, Arc<std::sync::Mutex<KvSlotState>>) {
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg),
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
            configs: HashMap::from([("modelA".to_owned(), cfg.clone())]),
        });
        let service = build_service(llm, emb, loader, kv.clone(), Some(cache), None);
        (service, kv)
    }

    /// A running `modelA` with **no** engine cache: persistence off for this run.
    fn service_without_cache(
        cfg: Arc<LlamaCppConfigArgs>,
    ) -> (DefaultModelsService, Arc<std::sync::Mutex<KvSlotState>>) {
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg),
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
            configs: HashMap::from([("modelA".to_owned(), cfg.clone())]),
        });
        let service = build_service(llm, emb, loader, kv.clone(), None, None);
        (service, kv)
    }

    fn profile(name: &str) -> Slot {
        Slot::from_url_segment(name).expect("test profile must be defined")
    }

    #[test]
    fn a_fresh_kv_state_records_nothing() {
        let kv = KvSlotState::default();
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, None);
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
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    /// §20a pinned: the claim is about the *early-return* states. With nothing running,
    /// `ensure_any` delegates to `ensure_requested…`, which **does** record the profile — the
    /// chat-UI document load claims the (empty by construction) slot for its profile. Since B1c
    /// there is no gateway-side dirty flag any more (the engine compares token counts), so
    /// `current_slot` is the whole observable state this path leaves behind.
    #[tokio::test]
    async fn ensure_any_on_a_stopped_backend_records_the_profile() {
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
        // the wait loop started the stopped backend once
        assert_eq!(llm.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_served_request_records_the_profile() {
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
        // the matching configuration was already running — no start was issued
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn two_profiles_on_one_running_model_keep_their_own_claims() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, llm, kv) = service_with(
            LlamaCppProcessState::Running(run_config(&cfg_a)),
            HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
            false,
        );
        for name in ["default", "slot-1"] {
            let p = profile(name);
            service
                .ensure_requested_languagemodel_is_served(p, "modelA", &no_cancel())
                .await
                .unwrap();
        }

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_slot, Some(profile("slot-1")));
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
        // current, nothing was recorded for the failed target
        assert_eq!(kv.current_slot, None);
        assert_eq!(kv.last_known_cfg, Some(cfg_a.clone()));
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
        let service = Arc::new(build_service(
            llm.clone(),
            emb,
            loader,
            kv.clone(),
            None,
            None,
        ));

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
        let service = build_service(llm.clone(), emb, loader, kv.clone(), None, None);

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
        let service = Arc::new(build_service(
            llm.clone(),
            emb,
            loader,
            kv.clone(),
            None,
            None,
        ));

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
    }

    /// C1b: the observation decision is pure — a first sighting records a baseline, a decrease is
    /// reported as `(prev, now)`, an increase is not, and `busy` is the slot's `is_processing` bool.
    /// B1c re-keyed the tracking from `(slot, config key)` to **slot**: the cache key belongs to the
    /// engine now, and only one configuration is served per slot at a time.
    #[test]
    fn observe_slot_records_the_baseline_and_detects_a_shrink() {
        let mut kv = KvSlotState::default();
        let slot = SlotObservation {
            n_prompt_tokens: 1000,
            is_processing: false,
        };

        assert_eq!(
            observe_slot(&mut kv, profile("default"), slot),
            (false, None)
        );
        assert_eq!(
            kv.last_n_prompt_tokens.get(&profile("default")),
            Some(&1000)
        );

        let shrunken = SlotObservation {
            n_prompt_tokens: 500,
            is_processing: false,
        };
        assert_eq!(
            observe_slot(&mut kv, profile("default"), shrunken),
            (false, Some((1000, 500)))
        );

        let grown = SlotObservation {
            n_prompt_tokens: 2000,
            is_processing: false,
        };
        assert_eq!(
            observe_slot(&mut kv, profile("default"), grown),
            (false, None)
        );
        assert_eq!(
            kv.last_n_prompt_tokens.get(&profile("default")),
            Some(&2000)
        );

        // busy is a plain bool, and it reports alongside a shrink
        let busy = SlotObservation {
            n_prompt_tokens: 1000,
            is_processing: true,
        };
        assert_eq!(
            observe_slot(&mut kv, profile("default"), busy),
            (true, Some((2000, 1000)))
        );

        // another slot starts from its own baseline
        let fresh = SlotObservation {
            n_prompt_tokens: 10,
            is_processing: false,
        };
        assert_eq!(
            observe_slot(&mut kv, profile("slot-1"), fresh),
            (false, None)
        );
    }

    // --- B1c: the service against a **fake engine** -----------------------------------------
    //
    // What the service is responsible for is *when* it asks the engine to persist or restore, and
    // in which order. What the engine does with a request (which file, which header, whether the
    // state on disk may be restored, the gates, the budget) is the engine's, and is tested there
    // (`inference-backends::llamacpp::slotcache`). These tests therefore drive a fake port instead
    // of a stub HTTP server: it records the calls, answers what the test asks, and can report
    // `capability: None` — an engine with no persistence at all is a first-class citizen.

    /// One recorded port call.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum CacheCall {
        Save(Slot),
        Restore(Slot),
    }

    struct FakeSlotCache {
        capability: SlotCacheCapability,
        calls: std::sync::Mutex<Vec<CacheCall>>,
        /// what a save/restore answers (`None` = "nothing happened": a gate refused, a failed write)
        answer: std::sync::Mutex<Option<u64>>,
        /// what `slot_state` reports (`None` = the engine cannot be asked)
        observed: std::sync::Mutex<Option<SlotObservation>>,
    }

    impl FakeSlotCache {
        /// a capable engine that answers `Some(4096)` — the common case
        fn new() -> Arc<Self> {
            Self::answering(4096)
        }

        fn answering(tokens: u64) -> Arc<Self> {
            Arc::new(Self {
                capability: SlotCacheCapability::SaveRestore,
                calls: std::sync::Mutex::new(Vec::new()),
                answer: std::sync::Mutex::new(Some(tokens)),
                observed: std::sync::Mutex::new(None),
            })
        }

        /// an engine that cannot persist a slot at all (design §5: "None" is first-class)
        fn without_persistence() -> Arc<Self> {
            Arc::new(Self {
                capability: SlotCacheCapability::None,
                calls: std::sync::Mutex::new(Vec::new()),
                answer: std::sync::Mutex::new(Some(4096)),
                observed: std::sync::Mutex::new(None),
            })
        }

        fn calls(&self) -> Vec<CacheCall> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl SlotCacheOutPort for FakeSlotCache {
        fn capability(&self) -> SlotCacheCapability {
            self.capability
        }

        async fn save(&self, slot: Slot) -> Option<u64> {
            self.calls.lock().unwrap().push(CacheCall::Save(slot));
            *self.answer.lock().unwrap()
        }

        async fn restore(&self, slot: Slot) -> Option<u64> {
            self.calls.lock().unwrap().push(CacheCall::Restore(slot));
            *self.answer.lock().unwrap()
        }

        fn usage(&self) -> Option<u64> {
            Some(0)
        }

        async fn slot_state(&self, _slot: Slot) -> Option<SlotObservation> {
            *self.observed.lock().unwrap()
        }
    }

    /// A uniquely named directory under `$TMPDIR` for the gateway's own state (the tracked chat
    /// model) — deliberately not the engine's store, which the gateway no longer owns.
    fn state_dir(label: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gw-state-{label}-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// `save_kv` with no engine behind the port is the "persistence off for this run" case (D30):
    /// nothing is asked, nothing panics.
    #[tokio::test]
    async fn save_kv_is_a_no_op_without_a_cache() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let (service, _kv) = service_without_cache(cfg_a);
        service.save_kv(Some(profile("default"))).await;
        service.restore_kv(profile("default")).await;
    }

    /// A slot that nothing claimed has no context to save.
    #[tokio::test]
    async fn save_kv_is_a_no_op_without_a_profile() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, _kv) = service_with_cache(cfg_a, cache.clone());
        service.save_kv(None).await;
        assert_eq!(cache.calls(), Vec::new());
    }

    #[tokio::test]
    async fn a_save_asks_the_engine_once_for_the_right_slot() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, _kv) = service_with_cache(cfg_a, cache.clone());

        service.save_kv(Some(profile("slot-1"))).await;
        assert_eq!(cache.calls(), vec![CacheCall::Save(profile("slot-1"))]);
    }

    #[tokio::test]
    async fn a_restore_asks_the_engine_once_for_the_right_slot() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, _kv) = service_with_cache(cfg_a, cache.clone());

        service.restore_kv(profile("slot-2")).await;
        assert_eq!(cache.calls(), vec![CacheCall::Restore(profile("slot-2"))]);
    }

    /// **The B1c acceptance test**: an engine that cannot persist a slot is a first-class citizen.
    /// Nothing is asked, nothing is deleted, and the gateway reports persistence as off — a
    /// deployment without a KV cache is a working deployment.
    #[tokio::test]
    async fn an_engine_without_persistence_is_never_asked_and_reports_off() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::without_persistence();
        let (service, kv) = service_with_cache(cfg_a.clone(), cache.clone());

        service.save_kv(Some(profile("default"))).await;
        service.restore_kv(profile("default")).await;
        service.save_current_before_stop_impl().await;

        assert_eq!(cache.calls(), Vec::new(), "the engine is never asked");
        assert!(
            !service.is_kv_persistence_enabled(),
            "the /model readout must say persistence is off"
        );
        assert!(kv.lock().unwrap().current_slot.is_none());
    }

    // --- 3.5/4.1: the pre-stop save through the port ---------------------------------------

    /// The running slot's context is persisted through the engine, which is what `/stop` and the
    /// graceful-shutdown hook rely on.
    #[tokio::test]
    async fn save_current_before_stop_saves_the_running_slot() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, kv) = service_with_cache(cfg_a, cache.clone());
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);

        service.save_current_before_stop_impl().await;

        assert_eq!(cache.calls(), vec![CacheCall::Save(default)]);
        assert_eq!(
            kv.lock().unwrap().current_slot,
            Some(default),
            "a save does not change which profile holds the slot"
        );
    }

    /// `Starting` counts as running — a model that is still loading has a context worth keeping.
    #[tokio::test]
    async fn save_current_before_stop_saves_a_starting_slot() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Starting(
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
        let service = build_service(llm, emb, loader, kv.clone(), Some(cache.clone()), None);
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);

        service.save_current_before_stop_impl().await;

        assert_eq!(cache.calls(), vec![CacheCall::Save(default)]);
    }

    /// `Stopped` is a no-op: there is no process whose context could be saved.
    #[tokio::test]
    async fn save_current_before_stop_is_a_no_op_when_the_slot_is_stopped() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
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
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let service = build_service(llm, emb, loader, kv.clone(), Some(cache.clone()), None);
        kv.lock().unwrap().current_slot = Some(profile("default"));

        service.save_current_before_stop_impl().await;

        assert_eq!(cache.calls(), Vec::new());
    }

    /// A running process whose slot nothing claimed (nothing was conversed with since the last
    /// stop) has no context to save.
    #[tokio::test]
    async fn save_current_before_stop_is_a_no_op_without_a_profile() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, kv) = service_with_cache(cfg_a, cache.clone());
        assert!(kv.lock().unwrap().current_slot.is_none());

        service.save_current_before_stop_impl().await;

        assert_eq!(cache.calls(), Vec::new());
    }

    // --- 3.2d: the §9 case table, now expressed as port calls -------------------------------

    /// The same configuration on the profile that already holds the slot: no save, no restore, no
    /// restart — the cheapest path.
    #[tokio::test]
    async fn a_matching_config_on_the_same_profile_performs_no_kv_actions() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, kv) = service_with_cache(cfg_a, cache.clone());
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();

        assert_eq!(
            cache.calls(),
            Vec::new(),
            "nothing to save, nothing to restore"
        );
    }

    /// A matching configuration on **another** profile: save the outgoing slot, restore the
    /// incoming one — in that order, and without a restart.
    #[tokio::test]
    async fn a_matching_config_on_another_profile_saves_then_restores() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, kv) = service_with_cache(cfg_a, cache.clone());
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);

        service
            .ensure_requested_languagemodel_is_served(profile("slot-1"), "modelA", &no_cancel())
            .await
            .unwrap();

        assert_eq!(
            cache.calls(),
            vec![
                CacheCall::Save(default),
                CacheCall::Restore(profile("slot-1"))
            ]
        );
        assert_eq!(kv.lock().unwrap().current_slot, Some(profile("slot-1")));
    }

    /// Nothing claimed the slot yet: there is nothing to save, only a restore to try.
    #[tokio::test]
    async fn a_matching_config_with_no_current_profile_restores_only() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, _kv) = service_with_cache(cfg_a, cache.clone());

        service
            .ensure_requested_languagemodel_is_served(profile("slot-1"), "modelA", &no_cancel())
            .await
            .unwrap();

        assert_eq!(cache.calls(), vec![CacheCall::Restore(profile("slot-1"))]);
    }

    /// A **model switch**: the running context is saved before the stop, and the wanted one is
    /// restored after the wait. Two calls, in that order — the old `last_known_cfg` dance, now a
    /// port call.
    #[tokio::test]
    async fn a_switch_saves_before_the_stop_and_restores_after_it() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cfg_b = test_args("modelB", "/m/b.gguf", ContextSize::T131072);
        let cache = FakeSlotCache::new();
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([
                ("modelA".to_owned(), cfg_a.clone()),
                ("modelB".to_owned(), cfg_b.clone()),
            ]),
        });
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let service = build_service(
            llm.clone(),
            emb,
            loader,
            kv.clone(),
            Some(cache.clone()),
            None,
        );
        let default = profile("default");
        kv.lock().unwrap().current_slot = Some(default);

        service
            .ensure_requested_languagemodel_is_served(default, "modelB", &no_cancel())
            .await
            .unwrap();

        assert_eq!(
            cache.calls(),
            vec![CacheCall::Save(default), CacheCall::Restore(default)],
            "the outgoing context is saved, the wanted one restored"
        );
        assert_eq!(
            llm.starts.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a model switch is one start"
        );
        assert_eq!(kv.lock().unwrap().current_slot, Some(default));
    }

    /// Nothing running: only the restore of the wanted configuration happens.
    #[tokio::test]
    async fn a_switch_with_nothing_running_restores_only() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            Some(kv.clone()),
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Stopped)),
            None,
            false,
        );
        let service = build_service(llm, emb, loader, kv.clone(), Some(cache.clone()), None);

        service
            .ensure_requested_languagemodel_is_served(profile("slot-1"), "modelA", &no_cancel())
            .await
            .unwrap();

        assert_eq!(cache.calls(), vec![CacheCall::Restore(profile("slot-1"))]);
    }

    // --- C1b: the KV-loss observation, now through the port --------------------------------

    /// The slot table as of *now* is what the previous request left behind: a shrunken
    /// `n_prompt_tokens` is the KV loss, and it is tracked per **slot** (B1c dropped the cache key
    /// from the gateway).
    #[tokio::test]
    async fn a_served_request_observes_the_slot_and_tracks_n_prompt_tokens() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        *cache.observed.lock().unwrap() = Some(SlotObservation {
            n_prompt_tokens: 1000,
            is_processing: false,
        });
        let (service, kv) = service_with_cache(cfg_a, cache.clone());
        let default = profile("default");

        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            kv.lock().unwrap().last_n_prompt_tokens.get(&default),
            Some(&1000)
        );

        // the same observation again: no shrink, no change
        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            kv.lock().unwrap().last_n_prompt_tokens.get(&default),
            Some(&1000)
        );

        // a shorter prefix than last time is the loss to report
        *cache.observed.lock().unwrap() = Some(SlotObservation {
            n_prompt_tokens: 57,
            is_processing: true,
        });
        service
            .ensure_requested_languagemodel_is_served(default, "modelA", &no_cancel())
            .await
            .unwrap();
        assert_eq!(
            kv.lock().unwrap().last_n_prompt_tokens.get(&default),
            Some(&57)
        );
    }

    /// An engine that cannot be asked (stopped, endpoint down) simply produces no observation.
    #[tokio::test]
    async fn an_unavailable_observation_skips_the_tracking() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, kv) = service_with_cache(cfg_a, cache);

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
        let service = build_service(llm, emb, loader, kv.clone(), None, None);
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
        let dir = state_dir("p56-restore");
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
        let service = build_service(
            llm,
            emb,
            loader,
            kv.clone(),
            Some(FakeSlotCache::new()),
            Some(dir.clone()),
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
        let dir = state_dir("p56-persist");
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
        let service = build_service(
            llm,
            emb,
            loader,
            kv.clone(),
            Some(FakeSlotCache::new()),
            Some(dir.clone()),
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
        let service = build_service(llm.clone(), emb, loader, kv, None, None);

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
        let service = build_service(llm.clone(), emb, loader, kv, None, None);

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
        (build_service(llm.clone(), emb, loader, kv, None, None), llm)
    }

    // -----------------------------------------------------------------------
    // P6.1 / D51 — the stable-diffusion borrow
    // -----------------------------------------------------------------------

    /// The borrow's order, on a **claimed** profile: save the running context → stop **both** backends →
    /// clear the KV claims. The restore is the next chat request's job (lazy), so nothing is loaded here.
    #[tokio::test]
    async fn a_render_borrow_saves_a_claimed_profile_then_stops_both_and_clears_the_claims() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let kv = Arc::new(std::sync::Mutex::new(KvSlotState::default()));
        let llm = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&cfg_a),
            ))),
            Some(kv.clone()),
            false,
        );
        let emb = TestController::new(
            Arc::new(std::sync::Mutex::new(LlamaCppProcessState::Running(
                run_config(&test_args("bge-m3", "/m/bge.gguf", ContextSize::T8192)),
            ))),
            None,
            false,
        );
        let loader = Arc::new(TestLoader {
            configs: HashMap::from([("modelA".to_owned(), cfg_a.clone())]),
        });
        let service = build_service(llm, emb, loader, kv.clone(), Some(cache.clone()), None);
        let default = profile("default");
        kv.lock().unwrap().set_current_slot(default);

        let borrow = service
            .borrow_pool_for_render()
            .await
            .expect("the borrow must succeed");

        assert_eq!(
            cache.calls(),
            vec![CacheCall::Save(default)],
            "exactly one save before the render, of the profile that held the slot"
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

    /// An **unclaimed** slot has no context to protect (nothing was conversed with since the last
    /// stop) — the render still gets the pool, and nothing is invented.
    #[tokio::test]
    async fn a_render_borrow_on_an_unclaimed_slot_saves_nothing() {
        let cfg_a = test_args("modelA", "/m/a.gguf", ContextSize::T262144);
        let cache = FakeSlotCache::new();
        let (service, _kv) = service_with_cache(cfg_a, cache.clone());

        let borrow = service.borrow_pool_for_render().await.unwrap();

        assert_eq!(cache.calls(), Vec::new(), "nothing claimed, nothing saved");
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

    /// The `names-only` string `/v1/models` would answer for a catalogue holding exactly `json`.
    fn served_model_names(json: &str) -> String {
        use staticmodelconfig::{GgufMeta, LoadedProfile, Profile};

        struct OneLoader(Vec<LoadedProfile>);
        #[async_trait]
        impl ModelLoaderOutPort for OneLoader {
            fn get_loaded_profiles(&self) -> Vec<LoadedProfile> {
                self.0.clone()
            }
            async fn get_model_configuration(
                &self,
                _alias: &str,
            ) -> Result<Arc<LlamaCppConfigArgs>, ()> {
                Err(())
            }
        }

        let profile = LoadedProfile {
            configuration: serde_json::from_str::<Profile>(json).unwrap(),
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
        };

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
        let service = DefaultModelsService {
            llamacpp_languagemodel_controller: llm,
            llamacpp_embeddingmodel_controller: emb,
            model_loader: Arc::new(OneLoader(vec![profile])),
            parallel: 1,
            threads: 1,
            threads_batch: 1,
            environment_args: Arc::new(HashMap::new()),
            cached_model_list: OnceLock::new(),
            kv_state: kv,
            kv_slot_cache: None,
            state_dir: None,
            activation_lock: Arc::new(tokio::sync::Mutex::new(())),
            chat_lock: Arc::new(tokio::sync::Mutex::new(())),
        };

        service.get_model_names()
    }

    /// `/v1/models` obeys each name's `listed-variants`. The filtering itself lives in
    /// `LoadedProfile::advertised_model_ids` (tested in `staticmodelconfig`); this proves the
    /// gateway actually drives the list from it and not from a fixed ladder of sizes.
    #[test]
    fn the_model_list_honours_listed_variants() {
        // `gemma` advertises only its `-max`; the `no-think` alias advertises nothing; the `large`
        // alias advertises only its `-large`. Order follows the file: profile name, then aliases.
        assert_eq!(
            served_model_names(
                r#"{
                    "profile": "gemma",
                    "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } },
                    "model": { "model-path": "/m.gguf" },
                    "runtime": { "ctx-size": 262144 },
                    "listed-variants": ["max"],
                    "aliases": [
                        { "name": "no-think", "listed-variants": [] },
                        { "name": "large", "listed-variants": ["large"] }
                    ]
                }"#
            ),
            "gemma-max,large-large"
        );
    }

    /// D87: a profile that lists nothing publishes nothing, so `/v1/models` can be an empty list
    /// without the gateway failing (`names-only` answers `""`). Serving is unaffected — the alias is
    /// resolved from the catalogue, never from this list.
    #[test]
    fn a_profile_without_a_list_publishes_nothing() {
        assert_eq!(
            served_model_names(
                r#"{
                    "profile": "gemma",
                    "backend": { "kind": "llama-cpp", "config": { "executable": "/usr/bin/true" } },
                    "model": { "model-path": "/m.gguf" },
                    "runtime": { "ctx-size": 262144 }
                }"#
            ),
            ""
        );
    }
}
