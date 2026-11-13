use crate::{domain::ports::ModelLoaderOutPort, model::SecurityConfig};
use async_trait::async_trait;
use inference_backends::LlamaCppConfigArgs;
use staticmodelconfig::{ContextSizeAwareAlias, LoadedAgent, load_agents};
use std::{error::Error, path::Path, sync::Arc};
use tracing::{error, info};

pub struct StaticModelLoader {
    loaded_agents: Vec<LoadedAgent>,
    security_config: Arc<dyn SecurityConfig>,
}

impl StaticModelLoader {
    pub fn create_adapter(
        configurations_dir: &Path,
        security_config: Arc<dyn SecurityConfig>,
    ) -> Result<Arc<dyn ModelLoaderOutPort>, Box<dyn Error>> {
        // `load_agents` reads both the nested agent format and the legacy flat files, derives all
        // metadata from the GGUF headers, and skips anything that cannot start.
        let (loaded_agents, _json_files) = load_agents(configurations_dir)?;

        info!(
            "loaded {} usable agent configuration(s) from '{}'",
            loaded_agents.len(),
            configurations_dir.display()
        );

        Ok(Arc::new(Self {
            loaded_agents,
            security_config,
        }))
    }
}

#[async_trait]
impl ModelLoaderOutPort for StaticModelLoader {
    fn get_loaded_agents(&self) -> Vec<LoadedAgent> {
        self.loaded_agents.clone()
    }

    async fn get_model_configuration(&self, alias: &str) -> Result<Arc<LlamaCppConfigArgs>, ()> {
        let alias = alias.to_owned();
        let (model_key, optional_context_size) =
            match ContextSizeAwareAlias::try_from(alias.clone()) {
                Ok(caa) => (caa.model(), Some(caa.context_size())),
                Err(_) => (alias.clone(), None),
            };

        // `model_key` may be the agent's own name or one of its aliases (P5.3): an alias differs
        // only in request-defaults, so the *process* configuration is the agent's either way.
        let Some(agent) = self
            .loaded_agents
            .iter()
            .find(|agent| agent.configuration.answers_to(&model_key))
        else {
            error!("no agent-configuration found for alias '{model_key}'");
            return Err(());
        };

        let configuration = &agent.configuration;
        let runtime = &configuration.runtime;
        // agent defaults + this alias' overrides (P5.3); `model_key` is the name that was requested
        let merged = configuration.request_defaults_for(&model_key);

        // the alias carries the requested context size (`-max`, `-32768`, …); the agent's
        // configuration is the upper bound. A bare name means "the configured maximum".
        let ctx_size = agent.ctx_for(optional_context_size);

        Ok(Arc::new(LlamaCppConfigArgs {
            alias,
            api_key: self
                .security_config
                .get_apikey()
                .map(|apikey| apikey.to_string()),
            model_path: configuration.model.model_path.clone(),
            mmproj_path: configuration.model.mmproj_path.clone(),
            model_draft: configuration.model.model_draft.clone(),
            prio: runtime.prio,
            n_gpu_layers: runtime.n_gpu_layers,
            jinja: runtime.jinja,
            // the context size comes from the alias suffix, bounded by the agent's configuration
            ctx_size: Some(ctx_size),
            load_mode: runtime.load_mode,
            no_warmup: runtime.no_warmup,
            flash_attn: runtime.flash_attn.clone(),
            fit: runtime.fit.clone(),
            batch_size: runtime.batch_size,
            ubatch_size: runtime.ubatch_size,
            cache_type_k: runtime.cache_type_k.clone(),
            cache_type_v: runtime.cache_type_v.clone(),
            cache_ram: runtime.cache_ram,
            cache_reuse: runtime.cache_reuse,
            spec_type: runtime.spec_type.clone(),
            spec_draft_n_max: runtime.spec_draft_n_max,
            memory_gib: runtime.memory_gib,
            cpu_moe: runtime.cpu_moe,
            moe_cache_mib: runtime.moe_cache_mib,
            moe_cache_cpu_share: runtime.moe_cache_cpu_share,
            tensor_overrides: runtime.tensor_overrides.clone(),
            no_context_shift: runtime.no_context_shift,
            no_cont_batching: runtime.no_cont_batching,
            min_p: merged.min_p,
            temp: merged.temperature,
            repeat_penalty: merged.repeat_penalty,
            presence_penalty: merged.presence_penalty,
            seed: merged.seed,
            top_k: merged.top_k,
            top_p: merged.top_p,
            chat_template_kwargs: merged.chat_template_kwargs.clone(),
            reasoning: merged.reasoning.clone(),
            reasoning_budget: merged.reasoning_budget,
            embeddings: runtime.embeddings,
            no_cache_prompt: runtime.no_cache_prompt,
            reasoning_effort: merged.reasoning_effort.clone(),
        }))
    }
}
