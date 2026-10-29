use crate::domain::model::config_key_of;
use crate::domain::ports::{LlamaCppControllerOutPort, ModelLoaderOutPort, ModelsServiceInPort};
use crate::domain::profile::Profile;
use async_trait::async_trait;
use inference_backends::{
    ContextSize, LlamaCppConfigArgs, LlamaCppProcessState, LlamaCppRunConfig,
};
use staticmodelconfig::{ContextSizeAwareAlias, ModelList};
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
    time::Duration,
};
use tracing::{error, info, trace, warn};

/// The KV-cache identity state of the single LLM slot (design §9, §13), kept next to the
/// process state. **3.1 records it only** — nothing saves or restores yet (that is 3.2, which
/// reads these to decide):
///
/// * `current_profile` — the profile whose context the running slot holds (`None` until the
///   first served request records one).
/// * `last_known_cfg` — the configuration of a backend the process state no longer carries:
///   set when a model switch is about to stop the running backend, cleared once a requested
///   configuration is served again.
/// * `dirty` — a flag per `(profile, config_key)`, starting `false` (§13): set when a chat
///   request is forwarded to the slot, cleared on a successful save (3.2). A clean slot is
///   never written — the main protection against SSD wear.
#[derive(Debug, Default)]
pub struct KvSlotState {
    pub current_profile: Option<Profile>,
    pub last_known_cfg: Option<Arc<LlamaCppConfigArgs>>,
    pub dirty: HashMap<(Profile, String), bool>,
}

impl KvSlotState {
    /// The profile whose context the running slot holds, from the moment its configuration is
    /// served.
    fn set_current_profile(&mut self, profile: Profile) {
        self.current_profile = Some(profile);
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
    fn mark_dirty(&mut self, profile: Profile, config_key: &str) {
        self.dirty.insert((profile, config_key.to_owned()), true);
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
}

impl DefaultModelsService {
    pub fn create_service(
        llamacpp_languagemodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        llamacpp_embeddingmodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        model_loader: Arc<dyn ModelLoaderOutPort>,
        parallel: u8,
        threads: i8,
        threads_batch: i8,
        environment_args: HashMap<String, String>,
    ) -> Arc<dyn ModelsServiceInPort> {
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
        })
    }

    fn create_run_config_from_args_and_current_state(
        &self,
        llamacpp_config_args: Arc<LlamaCppConfigArgs>,
    ) -> LlamaCppRunConfig {
        LlamaCppRunConfig {
            args_handle: llamacpp_config_args.clone(),
            env_handle: self.environment_args.clone(),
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
    /// actually broken - the name cannot be resolved, or the backend dies over and over for it.
    async fn wait_until_served(
        &self,
        controller: &Arc<dyn LlamaCppControllerOutPort>,
        label: &str,
        requested_model: &str,
    ) -> Result<(), ()> {
        // a backend that dies this often in a row for the same target is broken, not slow
        const MAX_CONSECUTIVE_DEATHS: u32 = 4;
        const PROGRESS_LOG_INTERVAL: Duration = Duration::from_secs(10);
        const POLL_INTERVAL: Duration = Duration::from_millis(500);

        let start_time = std::time::Instant::now();
        let mut last_progress = start_time;
        let mut issued_start = false;
        let mut consecutive_deaths = 0_u32;

        loop {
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
                    return Err(());
                }
            };

            let state = controller.get_llamacpp_state().await;

            // readiness is decided by the *process configuration*, never by the alias string:
            // two names can share one process (thinking variants, bare name vs `-max`, …)
            if let LlamaCppProcessState::Running(running_config) = &state
                && *running_config == wanted
            {
                return Ok(());
            }

            if issued_start && matches!(&state, LlamaCppProcessState::Stopped) {
                consecutive_deaths += 1;
                if consecutive_deaths >= MAX_CONSECUTIVE_DEATHS {
                    error!(
                        "{label} backend for '{requested_model}' died {consecutive_deaths} times in a row - giving up"
                    );
                    return Err(());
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
}

#[async_trait]
impl ModelsServiceInPort for DefaultModelsService {
    async fn ensure_any_languagemodel_is_served(
        &self,
        profile: Profile,
        default_model_alias: &str,
    ) -> Result<(), ()> {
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
                self.ensure_requested_languagemodel_is_served(profile, default_model_alias)
                    .await
            }
        }
    }

    async fn ensure_requested_languagemodel_is_served(
        &self,
        profile: Profile,
        requested_model: &str,
    ) -> Result<(), ()> {
        // phase 3 (3.1): the request's profile and the configuration it resolves to drive the
        // KV-cache identity state — `current_profile`, `last_known_cfg` and the per-(profile,
        // config key) dirty flags (design §9, §13). No saving or restoring happens here yet
        // (that is 3.2); no request behaviour changes.
        let wanted_cfg = self
            .model_loader
            .get_model_configuration(requested_model)
            .await
            .map_err(|()| {
                error!("could not retrieve a configuration for model '{requested_model}'");
            })?;
        let config_key = config_key_of(&wanted_cfg);

        // a model switch is about to stop the running backend, after which the process state
        // no longer carries its configuration — remember it (design §9: the pre-stop save of
        // 3.2 needs it). A matching configuration changes nothing.
        let state = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await;
        if let LlamaCppProcessState::Running(running) = &state
            && running.args_handle.group_key() != wanted_cfg.group_key()
        {
            let mut kv_state = self.kv_state.lock().unwrap();
            kv_state.remember_config(running.args_handle.clone());
            trace!(
                "kv-state: model switch away from '{}' - remembering the running configuration",
                running.args_handle.alias
            );
            // ctx-size variants of the same model are different processes: this switch is a
            // kill + reload with the slot's KV lost, while the operator's mental model is
            // "same model, different context" (KV-LOSS-FINDINGS C5) — say so.
            if let Some((old_ctx, new_ctx)) = ctx_variant_switch(&running.args_handle, &wanted_cfg)
            {
                warn!(
                    "cache-invalidating switch: '{}' -> '{}' (ctx {old_ctx} -> {new_ctx}): same model, different context size - full reload, the slot's KV is lost",
                    running.args_handle.alias, wanted_cfg.alias
                );
            }
        }

        trace!("ensuring profile '{profile}' serves '{requested_model}'");
        self.wait_until_served(
            &self.llamacpp_languagemodel_controller,
            "languagemodel",
            requested_model,
        )
        .await?;

        {
            let mut kv_state = self.kv_state.lock().unwrap();
            kv_state.set_current_profile(profile);
            kv_state.forget_config();
            // a chat request is about to be forwarded to the slot (the caller only forwards on
            // Ok) — the profile's context for this configuration is dirty from now on (§13)
            kv_state.mark_dirty(profile, &config_key);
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
        let default_chat_llm = std::env::var(crate::DEFAULT_CHAT_LLM_ENV)
            .ok()
            .unwrap_or(crate::DEFAULT_CHAT_LLM.into());
        info!("default llm for chat is '{default_chat_llm}'");

        default_chat_llm
    }

    async fn ensure_requested_embeddingmodel_is_served(
        &self,
        requested_model: &str,
    ) -> Result<(), ()> {
        self.wait_until_served(
            &self.llamacpp_embeddingmodel_controller,
            "embeddingmodel",
            requested_model,
        )
        .await
    }

    fn get_default_embeddingmodel_alias(&self) -> String {
        "bge-m3".to_string()
    }

    fn get_models(&self) -> Arc<ModelList> {
        let handle = self.cached_model_list.get_or_init(|| {
            let loaded_agents = self.model_loader.get_loaded_agents();
            let mut model_list = ModelList::with_capacity(loaded_agents.len());

            for agent in loaded_agents.iter() {
                let max_ctx_size = agent.ctx_size();
                let capabilities = agent.configuration.capabilities();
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
                    let caa =
                        ContextSizeAwareAlias::from((agent.configuration.agent.clone(), ctx_size));
                    trace!("adding model '{}' to list", caa.alias());
                    model_list.add_agent(
                        caa.alias(),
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
    use inference_backends::{ContextSize, OnOffAutoValue};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A [`LlamaCppConfigArgs`] with only the identifying fields set — enough for the state
    /// transitions, which only ever look at `group_key` / `config_key_of`.
    fn test_args(alias: &str, model: &str, ctx: ContextSize) -> Arc<LlamaCppConfigArgs> {
        Arc::new(LlamaCppConfigArgs {
            alias: alias.into(),
            api_key: None,
            model_path: model.into(),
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
        fn get_loaded_agents(&self) -> Vec<staticmodelconfig::LoadedAgent> {
            Vec::new()
        }
        async fn get_model_configuration(
            &self,
            alias: &str,
        ) -> Result<Arc<LlamaCppConfigArgs>, ()> {
            self.configs.get(alias).cloned().ok_or(())
        }
    }

    struct TestController {
        state: Arc<std::sync::Mutex<LlamaCppProcessState>>,
        starts: Arc<AtomicUsize>,
        /// the shared kv state — `start_llamacpp_process` snapshots `last_known_cfg` from it,
        /// so a test can observe the value *at the moment the switch's start is issued*
        kv: Option<Arc<std::sync::Mutex<KvSlotState>>>,
        last_known_at_start: Arc<std::sync::Mutex<Option<Arc<LlamaCppConfigArgs>>>>,
        /// `true` = a start leaves the state `Stopped` (the backend dies on every attempt)
        die: bool,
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
                die,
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
            if let Some(kv) = &self.kv {
                *self.last_known_at_start.lock().unwrap() =
                    kv.lock().unwrap().last_known_cfg.clone();
            }
            let new_state = if self.die {
                LlamaCppProcessState::Stopped
            } else {
                LlamaCppProcessState::Running(llamacpp_config)
            };
            *self.state.lock().unwrap() = new_state.clone();
            new_state
        }
        async fn stop_llamacpp_process(&self) {
            *self.state.lock().unwrap() = LlamaCppProcessState::Stopped;
        }
    }

    fn build_service(
        llm: Arc<TestController>,
        emb: Arc<TestController>,
        loader: Arc<TestLoader>,
        kv: Arc<std::sync::Mutex<KvSlotState>>,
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
        let service = build_service(llm.clone(), emb, loader, kv.clone());
        (service, llm, kv)
    }

    fn profile(name: &str) -> Profile {
        Profile::from_url_segment(name).expect("test profile must be defined")
    }

    #[test]
    fn a_fresh_kv_state_records_nothing() {
        let kv = KvSlotState::default();
        assert_eq!(kv.current_profile, None);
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
            .ensure_any_languagemodel_is_served(profile("slot-1"), "modelA")
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, None, "no chat request was forwarded");
        assert_eq!(kv.last_known_cfg, None);
        assert!(kv.dirty.is_empty());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 0);
    }

    /// §20a pinned: the claim is about the *early-return* states. With nothing running,
    /// `ensure_any` delegates to `ensure_requested…`, which **does** record the profile and mark
    /// it dirty — the chat-UI document load claims the (empty by construction) slot for its
    /// profile. §15's `n_prompt_tokens` guard hides this for the dirty flag; `current_profile`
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
            .ensure_any_languagemodel_is_served(slot1, "modelA")
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, Some(slot1));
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
            .ensure_requested_languagemodel_is_served(default, "modelA")
            .await
            .unwrap();

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, Some(default));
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
                .ensure_requested_languagemodel_is_served(p, "modelA")
                .await
                .unwrap();
        }

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, Some(profile("slot-1")));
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
            .ensure_requested_languagemodel_is_served(slot1, "modelB")
            .await
            .unwrap();

        // at the moment the switch's start was issued, the running configuration was
        // remembered — the process state stopped carrying it
        let at_start = llm.last_known_at_start.lock().unwrap().clone();
        assert_eq!(at_start, Some(cfg_a.clone()));

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, Some(slot1));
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
                .ensure_requested_languagemodel_is_served(profile("default"), "nope")
                .await
                .is_err()
        );

        let kv = kv.lock().unwrap();
        assert_eq!(kv.current_profile, None);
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
            .ensure_requested_languagemodel_is_served(profile("default"), "modelA-large")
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
                .ensure_requested_languagemodel_is_served(profile("slot-1"), "modelB")
                .await
                .is_err()
        );

        let kv = kv.lock().unwrap();
        // the switch never completed: the old configuration is remembered, no profile is
        // current, nothing was marked dirty for the failed target
        assert_eq!(kv.current_profile, None);
        assert_eq!(kv.last_known_cfg, Some(cfg_a.clone()));
        assert!(kv.dirty.is_empty());
        assert_eq!(llm.starts.load(Ordering::SeqCst), 4);
    }
}
