use crate::domain::ports::LlamaCppControllerOutPort;
use async_trait::async_trait;
use inference_backends::{
    LlamaCppBackend, LlamaCppBackendController, LlamaCppProcessState, LlamaCppRunConfig,
    llamacpp::slotcache::LlamaCppSlotCache,
};
use std::sync::Arc;
use tracing::{info, trace};

pub struct LlamaCppControllerAdapter {
    llamacpp_controller: LlamaCppBackendController,
    /// The engine's slot cache, told which configuration is running every time a start is issued.
    /// A cache describes a *process*, and this is the code that starts it (B1c) — the alternative
    /// (a `LlamaCppConfigArgs` argument on the port) is exactly the leak B1 removes.
    slot_cache: Option<Arc<LlamaCppSlotCache>>,
}

impl LlamaCppControllerAdapter {
    pub async fn create_adapter(
        port: u16,
        timeout: Option<u16>,
        llama_cpp_command: impl Into<String>,
        llama_cpp_execdir: impl Into<String>,
        // `--slot-save-path` for the spawned `llama-server` (design §11 step 3, phase 2.4).
        // The gateway passes the KV-cache store's canonical directory for the
        // language-model backend only; the embeddings backend gets `None`.
        slot_save_path: Option<String>,
        // headroom the memory guard demands on top of an profile's declared `runtime.memory-gib`
        memfree_reserve_gib: u32,
        // every model file this box can serve (model, projector, draft) — the cold-box page-cache
        // sweep drops all of them, not just the target's (handover §6.3)
        catalogue_model_paths: Vec<String>,
        // the engine's slot cache (`None` = persistence off for this run): every start teaches it
        // which configuration it belongs to
        slot_cache: Option<Arc<LlamaCppSlotCache>>,
    ) -> Arc<dyn LlamaCppControllerOutPort> {
        let llama_cpp_command = llama_cpp_command.into();
        info!("using llama_cpp_command '{}'", llama_cpp_command);
        let llamacpp_controller = LlamaCppBackendController::init_backend(LlamaCppBackend {
            host: "localhost".to_owned(),
            port,
            timeout,
            llama_cpp_command,
            llama_cpp_execdir: llama_cpp_execdir.into(),
            slot_save_path,
            memfree_reserve_gib,
            catalogue_model_paths,
        })
        .await;

        Arc::new(Self {
            llamacpp_controller,
            slot_cache,
        })
    }
}

#[async_trait]
impl LlamaCppControllerOutPort for LlamaCppControllerAdapter {
    async fn get_llamacpp_state(&self) -> LlamaCppProcessState {
        self.llamacpp_controller.read_state().await
    }

    async fn start_llamacpp_process(
        &self,
        llamacpp_run_config: LlamaCppRunConfig,
    ) -> LlamaCppProcessState {
        trace!(
            "starting llamacpp-backend process (using 'parallel' of {}, 'threads' of {})",
            llamacpp_run_config.parallel, llamacpp_run_config.threads
        );
        // the slot cache persists *this* process's contexts: tell it which configuration it
        // belongs to (B1c). Done before the start, so a save that the waiter triggers right after
        // the process is ready always finds it.
        if let Some(slot_cache) = &self.slot_cache {
            slot_cache.note_running(llamacpp_run_config.args_handle.clone());
        }
        self.llamacpp_controller.start(llamacpp_run_config).await;
        self.llamacpp_controller.read_state().await
    }

    async fn stop_llamacpp_process(&self) {
        self.llamacpp_controller.stop().await;
    }

    async fn read_refusal(&self) -> Option<(LlamaCppRunConfig, String, bool)> {
        self.llamacpp_controller.read_refusal().await
    }
}
