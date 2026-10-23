use crate::domain::profile::Profile;
use crate::domain::ports::{LlamaCppControllerOutPort, ModelLoaderOutPort, ModelsServiceInPort};
use async_trait::async_trait;
use inference_backends::{
    ContextSize, LlamaCppConfigArgs, LlamaCppProcessState, LlamaCppRunConfig,
};
use staticmodelconfig::{ContextSizeAwareAlias, ModelList};
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock, RwLock},
    time::Duration,
};
use tracing::{error, info, trace, warn};

pub struct DefaultModelsService {
    llamacpp_languagemodel_controller: Arc<dyn LlamaCppControllerOutPort>,
    llamacpp_embeddingmodel_controller: Arc<dyn LlamaCppControllerOutPort>,
    model_loader: Arc<dyn ModelLoaderOutPort>,
    llamacpp_parallel_processings: RwLock<u8>,
    threads: i8,
    threads_batch: i8,
    environment_args: Arc<HashMap<String, String>>,
    cached_model_list: OnceLock<Arc<ModelList>>,
}

impl DefaultModelsService {
    pub fn create_service(
        llamacpp_languagemodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        llamacpp_embeddingmodel_controller: Arc<dyn LlamaCppControllerOutPort>,
        model_loader: Arc<dyn ModelLoaderOutPort>,
        llamacpp_parallel_processings: u8,
        threads: i8,
        threads_batch: i8,
        environment_args: HashMap<String, String>,
    ) -> Arc<dyn ModelsServiceInPort> {
        Arc::new(Self {
            llamacpp_languagemodel_controller,
            llamacpp_embeddingmodel_controller,
            model_loader,
            llamacpp_parallel_processings: RwLock::new(llamacpp_parallel_processings),
            threads,
            threads_batch,
            environment_args: Arc::new(environment_args),
            cached_model_list: OnceLock::new(),
        })
    }

    fn create_run_config_from_args_and_current_state(
        &self,
        llamacpp_config_args: Arc<LlamaCppConfigArgs>,
    ) -> LlamaCppRunConfig {
        let llamacpp_parallel_processings = *self
            .llamacpp_parallel_processings
            .read()
            .expect("reading llamacpp_parallel_processings must not fail");
        LlamaCppRunConfig {
            args_handle: llamacpp_config_args.clone(),
            env_handle: self.environment_args.clone(),
            parallel: llamacpp_parallel_processings,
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
            let wanted = match self.model_loader.get_model_configuration(requested_model).await {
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
    fn set_parallel_backend_requests(&self, parallel_backend_requests: u8) {
        let old = {
            let _guard = self.llamacpp_parallel_processings.read().unwrap();
            *_guard
        };
        if parallel_backend_requests != old {
            info!("switching parallel_backend_requests to {parallel_backend_requests}");
            let mut _guard = self.llamacpp_parallel_processings.write().unwrap();
            *_guard = parallel_backend_requests;
        }
    }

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
        // phase 3 uses the profile to save/restore its KV cache; today it is only recorded so a
        // request's profile is visible in the logs from the very first step
        trace!("ensuring profile '{profile}' serves '{requested_model}'");
        self.wait_until_served(
            &self.llamacpp_languagemodel_controller,
            "languagemodel",
            requested_model,
        )
        .await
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
                    let caa = ContextSizeAwareAlias::from((
                        agent.configuration.agent.clone(),
                        ctx_size,
                    ));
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
