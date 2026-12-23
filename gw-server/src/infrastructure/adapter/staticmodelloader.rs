use crate::{domain::ports::ModelLoaderOutPort, model::SecurityConfig};
use async_trait::async_trait;
use inference_backends::LlamaCppConfigArgs;
use staticmodelconfig::{ContextSizeAwareAlias, LoadedProfile, load_profiles};
use std::{error::Error, path::Path, sync::Arc};
use tracing::{error, info};

pub struct StaticModelLoader {
    loaded_agents: Vec<LoadedProfile>,
    security_config: Arc<dyn SecurityConfig>,
}

impl StaticModelLoader {
    pub fn create_adapter(
        configurations_dir: &Path,
        security_config: Arc<dyn SecurityConfig>,
    ) -> Result<Arc<dyn ModelLoaderOutPort>, Box<dyn Error>> {
        Self::create_adapter_with_profiles_dir(configurations_dir, None, security_config)
    }

    /// Same, plus an optional **second** directory of operator-owned profiles (P1.3b): the shipped
    /// `static_config_files/` stays the catalogue of every model the box can serve, while `profiles/`
    /// is the operator's short list. Both are ordinary profile files; the second directory exists so
    /// that a curated set survives regeneration of the catalogue.
    ///
    /// A name may appear only once across both directories — a silent shadow would make "which
    /// configuration is serving this alias" unanswerable, which is the bug class P5 exists to kill.
    pub fn create_adapter_with_profiles_dir(
        configurations_dir: &Path,
        profiles_dir: Option<&Path>,
        security_config: Arc<dyn SecurityConfig>,
    ) -> Result<Arc<dyn ModelLoaderOutPort>, Box<dyn Error>> {
        // `load_profiles` reads both the nested profile format and the legacy flat files, derives all
        // metadata from the GGUF headers, and skips anything that cannot start.
        let (mut loaded_agents, _json_files) = load_profiles(configurations_dir)?;
        if let Some(profiles_dir) = profiles_dir {
            if profiles_dir.is_dir() {
                let (extra, _) = load_profiles(profiles_dir)?;
                if let Err(message) = check_name_collisions(
                    &loaded_agents,
                    &extra,
                    &format!(
                        "{} (catalogue) vs {} (operator)",
                        configurations_dir.display(),
                        profiles_dir.display()
                    ),
                ) {
                    return Err(message.into());
                }
                info!(
                    "loaded {} operator-owned profile(s) from '{}'",
                    extra.len(),
                    profiles_dir.display()
                );
                loaded_agents.extend(extra);
            } else {
                info!(
                    "no operator profile directory at '{}' - using the shipped catalogue only",
                    profiles_dir.display()
                );
            }
        }

        info!(
            "loaded {} usable profile configuration(s) from '{}'",
            loaded_agents.len(),
            configurations_dir.display()
        );

        Ok(Arc::new(Self {
            loaded_agents,
            security_config,
        }))
    }
}

/// Refuse a name that would resolve to more than one configuration (P1.3b).
///
/// Pure on purpose: the rule is about names, so it is tested without model files. A name (profile or
/// alias) may appear only once across the two directories — a silent shadow would make "which
/// configuration is serving this alias" unanswerable, the bug class P5 exists to prevent.
fn check_name_collisions(
    catalogue: &[LoadedProfile],
    extra: &[LoadedProfile],
    where_: &str,
) -> Result<(), String> {
    for agent in extra {
        for other in catalogue {
            let clash = other.configuration.answers_to(&agent.configuration.profile)
                || agent
                    .configuration
                    .aliases
                    .iter()
                    .any(|alias| other.configuration.answers_to(alias.name()))
                || other
                    .configuration
                    .aliases
                    .iter()
                    .any(|alias| agent.configuration.answers_to(alias.name()));
            if clash {
                return Err(format!(
                    "agent '{}' collides with a name already defined in {where_} - a name must resolve to exactly one configuration",
                    agent.configuration.profile
                ));
            }
        }
    }
    Ok(())
}

#[async_trait]
impl ModelLoaderOutPort for StaticModelLoader {
    fn get_loaded_profiles(&self) -> Vec<LoadedProfile> {
        self.loaded_agents.clone()
    }

    async fn get_model_configuration(&self, alias: &str) -> Result<Arc<LlamaCppConfigArgs>, ()> {
        let alias = alias.to_owned();
        let (model_key, optional_context_size) =
            match ContextSizeAwareAlias::try_from(alias.clone()) {
                Ok(caa) => (caa.model(), Some(caa.context_size())),
                Err(_) => (alias.clone(), None),
            };

        // `model_key` may be the profile's own name or one of its aliases (P5.3): an alias differs
        // only in request-defaults, so the *process* configuration is the profile's either way.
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

        // the alias carries the requested context size (`-max`, `-32768`, …); the profile's
        // configuration is the upper bound. A bare name means "the configured maximum".
        let ctx_size = agent.ctx_for(optional_context_size);

        Ok(Arc::new(LlamaCppConfigArgs {
            alias,
            // A1/A2: the profile names its own binary and env; the loader has already validated and
            // canonicalized the path, so this is the identity that reaches the spawn and group_key.
            executable: Some(
                configuration
                    .backend
                    .executable()
                    .to_string_lossy()
                    .into_owned(),
            ),
            env: configuration.backend.env().clone(),
            api_key: self
                .security_config
                .get_apikey()
                .map(|apikey| apikey.to_string()),
            model_path: configuration.model.model_path.clone(),
            mmproj_path: configuration.model.mmproj_path.clone(),
            model_draft: configuration.model.model_draft.clone(),
            lora_path: configuration.model.lora_path.clone(),
            lora_scale: configuration.model.lora_scale,
            prio: runtime.prio,
            n_gpu_layers: runtime.n_gpu_layers,
            jinja: runtime.jinja,
            // the context size comes from the alias suffix, bounded by the profile's configuration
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

#[cfg(test)]
mod profiles_dir_tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// Minimal agent file: a real model path is not needed to prove the *name* rules, and
    /// `load_profiles` skips what cannot start, so the model path must exist — use this binary's own
    /// file? No: use an existing small file from the repository instead.
    fn write_agent(dir: &Path, name: &str, alias: Option<&str>) -> std::path::PathBuf {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let model = manifest.join("../staticmodelconfig/Cargo.toml"); // any existing file works for identity
        let aliases = alias
            .map(|a| format!(r#", "aliases": ["{a}"]"#))
            .unwrap_or_default();
        let body = format!(
            r#"{{ "profile": "{name}", "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }}, "model": {{ "model-path": "{}" }}, "runtime": {{ "ctx-size": 8192 }}{aliases} }}"#,
            model.display()
        );
        let path = dir.join(format!("{name}.json"));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        path
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("mai-profiles-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct NoSecurity;
    impl SecurityConfig for NoSecurity {
        fn get_apikey(&self) -> Option<std::borrow::Cow<'_, str>> {
            None
        }
    }

    fn loaded(dir_tag: &str, name: &str, aliases: &[&str]) -> LoadedProfile {
        use staticmodelconfig::{GgufMeta, Profile};
        let aliases = aliases
            .iter()
            .map(|a| format!(r#""{a}""#))
            .collect::<Vec<_>>()
            .join(",");
        let json = format!(
            r#"{{ "profile": "{name}", "backend": {{ "kind": "llama-cpp", "config": {{ "executable": "/usr/bin/true" }} }}, "model": {{ "model-path": "/models/{dir_tag}.gguf" }}, "runtime": {{ "ctx-size": 8192 }}, "aliases": [{aliases}] }}"#
        );
        LoadedProfile {
            configuration: serde_json::from_str::<Profile>(&json).unwrap(),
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

    /// The same name in both directories is refused: silently shadowing one agent with another is
    /// exactly the "which configuration is serving this alias" bug class P5 exists to prevent.
    #[test]
    fn a_name_defined_twice_is_refused() {
        let catalogue = vec![loaded("a", "duplicated", &[])];
        let extra = vec![loaded("b", "duplicated", &[])];
        let error = check_name_collisions(&catalogue, &extra, "cat vs ops").unwrap_err();
        assert!(error.contains("collides"), "{error}");
    }

    /// An alias in the operator directory may not shadow a catalogue agent — and the reverse.
    #[test]
    fn an_operator_alias_may_not_shadow_a_catalogue_agent() {
        let catalogue = vec![loaded("a", "catalogue-agent", &[])];
        let extra = vec![loaded("b", "operator-agent", &["catalogue-agent"])];
        assert!(check_name_collisions(&catalogue, &extra, "cat vs ops").is_err());

        let catalogue = vec![loaded("a", "catalogue-agent", &["shared-name"])];
        let extra = vec![loaded("b", "shared-name", &[])];
        assert!(check_name_collisions(&catalogue, &extra, "cat vs ops").is_err());
    }

    /// Disjoint names are accepted.
    #[test]
    fn disjoint_names_are_accepted() {
        let catalogue = vec![loaded("a", "one", &["one-alias"])];
        let extra = vec![loaded("b", "two", &["two-alias"])];
        assert!(check_name_collisions(&catalogue, &extra, "cat vs ops").is_ok());
    }

    /// A missing operator directory is not an error: catalogue-only is the behaviour of every
    /// existing checkout.
    #[test]
    fn a_missing_operator_directory_is_fine() {
        let catalogue = temp_dir("cat3");
        write_agent(&catalogue, "only-agent", None);
        let missing = std::env::temp_dir().join("mai-profiles-does-not-exist");
        let _ = std::fs::remove_dir_all(&missing);

        StaticModelLoader::create_adapter_with_profiles_dir(
            &catalogue,
            Some(&missing),
            Arc::new(NoSecurity),
        )
        .expect("catalogue-only must work");
    }
}
