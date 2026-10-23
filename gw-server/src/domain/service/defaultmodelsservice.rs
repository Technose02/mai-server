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
use tracing::{debug, error, info, trace};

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
        default_model_alias: &str,
        timeout: Duration,
    ) -> Result<(), ()> {
        let current_state = self
            .llamacpp_languagemodel_controller
            .get_llamacpp_state()
            .await;
        if matches!(
            current_state,
            inference_backends::LlamaCppProcessState::Running(_)
        ) {
            Ok(())
        } else {
            self.ensure_requested_languagemodel_is_served(default_model_alias, timeout)
                .await
        }
    }

    async fn ensure_requested_languagemodel_is_served(
        &self,
        requested_model: &str,
        timeout: Duration,
    ) -> Result<(), ()> {
        let start_time = std::time::Instant::now();

        let mut waiting_notified = false;
        loop {
            if start_time.elapsed() >= timeout {
                trace!("starting languagemodel variant '{requested_model}' ran into timeout");
                return Err(());
            }
            if let inference_backends::LlamaCppProcessState::Running(running_config) = self
                .llamacpp_languagemodel_controller
                .get_llamacpp_state()
                .await
            {
                let running_config_args_handle = running_config.args_handle.clone();
                if requested_model == running_config_args_handle.alias {
                    let runconfig_as_requested = self
                        .create_run_config_from_args_and_current_state(running_config_args_handle);
                    if runconfig_as_requested == running_config {
                        return Ok(());
                    } else {
                        debug!(
                            "problem: requested languagemodel is '{requested_model}' is running but the process was started with different run-params"
                        );
                    }
                } else {
                    trace!(
                        "problem: requested languagemodel is '{requested_model}' but a model '{}' is still running",
                        running_config.args_handle.alias
                    )
                }
            }

            match self
                .model_loader
                .get_model_configuration(requested_model)
                .await
            {
                Ok(llamacpp_config_args) => {
                    let llamacpp_run_config =
                        self.create_run_config_from_args_and_current_state(llamacpp_config_args);

                    self.llamacpp_languagemodel_controller
                        .start_llamacpp_process(llamacpp_run_config)
                        .await;
                    if !waiting_notified {
                        debug!("waiting for backend to serve '{requested_model}'...)");
                    }
                    waiting_notified = true;
                    tokio::time::sleep(Duration::from_millis(500)).await
                }
                Err(()) => {
                    error!("could not retrieve a configuration for model '{requested_model}'");
                    return Err(());
                }
            }
        }
    }

    async fn get_running_languagemodel_alias(&self) -> Option<String> {        if let LlamaCppProcessState::Running(llamacpp_run_config) = self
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
        timeout: Duration,
    ) -> Result<(), ()> {
        let start_time = std::time::Instant::now();

        let mut waiting_notified = false;
        loop {
            if start_time.elapsed() >= timeout {
                trace!("starting embeddingmodel variant '{requested_model}' ran into timeout");
                return Err(());
            }
            if let inference_backends::LlamaCppProcessState::Running(running_config) = self
                .llamacpp_embeddingmodel_controller
                .get_llamacpp_state()
                .await
            {
                let running_config_args_handle = running_config.args_handle.clone();
                if requested_model == running_config_args_handle.alias {
                    let runconfig_as_requested = self
                        .create_run_config_from_args_and_current_state(running_config_args_handle);
                    if runconfig_as_requested == running_config {
                        return Ok(());
                    } else {
                        debug!(
                            "problem: requested embeddingmodel is '{requested_model}' is running but the process was started with different run-params"
                        );
                    }
                } else {
                    trace!(
                        "problem: requested embeddingmodel is '{requested_model}' but a model '{}' is still running",
                        running_config.args_handle.alias
                    )
                }
            }

            match self
                .model_loader
                .get_model_configuration(requested_model)
                .await
            {
                Ok(llamacpp_config_args) => {
                    let llamacpp_run_config =
                        self.create_run_config_from_args_and_current_state(llamacpp_config_args);

                    self.llamacpp_embeddingmodel_controller
                        .start_llamacpp_process(llamacpp_run_config)
                        .await;
                    if !waiting_notified {
                        debug!("waiting for backend to serve '{requested_model}'...)");
                    }
                    waiting_notified = true;
                    tokio::time::sleep(Duration::from_millis(500)).await
                }
                Err(()) => {
                    error!("could not retrieve a configuration for model '{requested_model}'");
                    return Err(());
                }
            }
        }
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
