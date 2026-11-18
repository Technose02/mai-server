use crate::domain::ports::StableDiffusionConfigRunnerOutPort;
use async_trait::async_trait;
use axum::http::StatusCode;
use inference_backends::stablediffusioncpp::StableDiffusionCppConfig;
use inference_backends::stablediffusioncpp::{StableDiffusionEvent, StableDiffusionJob};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{Mutex, mpsc::Receiver};
use tracing::error;

pub struct StableDiffusionConfigRunnerAdapter {
    path_to_sd_exe: PathBuf,
    config: Arc<Mutex<Option<StableDiffusionCppConfig>>>,
    /// B3/D78: resolves when the `sd-cli` child of the last job is gone. `None` before any job, so
    /// `await_job_idle` returns immediately for a call that arrives with nothing running.
    job_idle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl StableDiffusionConfigRunnerAdapter {
    pub fn create_adapter(
        path_to_sd_exe: impl Into<PathBuf>,
    ) -> Arc<dyn StableDiffusionConfigRunnerOutPort> {
        Arc::new(StableDiffusionConfigRunnerAdapter {
            path_to_sd_exe: path_to_sd_exe.into(),
            config: Arc::new(Mutex::new(None)),
            job_idle: Mutex::new(None),
        })
    }
}

#[async_trait]
impl StableDiffusionConfigRunnerOutPort for StableDiffusionConfigRunnerAdapter {
    async fn abort_all(&self) {
        if let Some(config) = &mut *self.config.lock().await {
            config.stop().await;
        }
    }

    async fn run_job(
        &self,
        job: StableDiffusionJob,
    ) -> Result<Receiver<StableDiffusionEvent>, axum::http::StatusCode> {
        self.abort_all().await;

        let mut sdcfg =
            StableDiffusionCppConfig::init_with_temp_dir(self.path_to_sd_exe.clone(), "/tmp")
                .map_err(|e| {
                    error!("error creating StableDiffusionCppConfig: {e}");
                    StatusCode::INTERNAL_SERVER_ERROR
                })?;

        let res = sdcfg.run(&job).map_err(|e| {
            error!("error running z_image_turbo_job: {e}");
            StatusCode::INTERNAL_SERVER_ERROR
        });

        *self.config.lock().await = Some(sdcfg);

        // B3/D78: keep the child-lifetime handle next to the config, so `await_job_idle` can await
        // the *renderer's* end rather than the event channel's (a dropped body closes the channel
        // while `sd-cli` keeps rendering — docs/unreviewed-areas.md §35.1)
        match res {
            Ok((receiver, job_idle)) => {
                *self.job_idle.lock().await = Some(job_idle);
                Ok(receiver)
            }
            Err(e) => Err(e),
        }
    }

    async fn await_job_idle(&self) {
        let handle = self.job_idle.lock().await.take();
        if let Some(handle) = handle {
            // the watcher task ends when the child is gone (waited, killed or failed to spawn);
            // its own result is not interesting here, only that it is over
            let _ = handle.await;
        }
    }
}
