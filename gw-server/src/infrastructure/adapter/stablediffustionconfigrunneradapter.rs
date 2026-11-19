use crate::domain::ports::StableDiffusionConfigRunnerOutPort;
use async_trait::async_trait;
use axum::http::StatusCode;
use inference_backends::stablediffusioncpp::StableDiffusionCppConfig;
use inference_backends::stablediffusioncpp::{StableDiffusionEvent, StableDiffusionJob};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{Mutex, mpsc::Receiver};
use tracing::error;

pub struct StableDiffusionConfigRunnerAdapter {
    /// `None` = no `sd-cli` is configured for this deployment (`SD_CLI_EXECUTABLE` unset or not an
    /// executable file). The SD route stays mounted and answers `503` with that reason: image
    /// generation is *optional* at the deployment level, and a missing binary must not stop the
    /// gateway or hide the route (D68's shape - a refusal says why).
    path_to_sd_exe: Option<PathBuf>,
    config: Arc<Mutex<Option<StableDiffusionCppConfig>>>,
    /// B3/D78: resolves when the `sd-cli` child of the last job is gone. `None` before any job, so
    /// `await_job_idle` returns immediately for a call that arrives with nothing running.
    job_idle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl StableDiffusionConfigRunnerAdapter {
    pub fn create_adapter(
        path_to_sd_exe: Option<PathBuf>,
    ) -> Arc<dyn StableDiffusionConfigRunnerOutPort> {
        Arc::new(StableDiffusionConfigRunnerAdapter {
            path_to_sd_exe,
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

        let Some(path_to_sd_exe) = self.path_to_sd_exe.clone() else {
            error!(
                "no stable-diffusion executable configured - set SD_CLI_EXECUTABLE to the full path of sd-cli"
            );
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        };

        let mut sdcfg = StableDiffusionCppConfig::init_with_temp_dir(path_to_sd_exe, "/tmp")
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::model::StableDiffusionJobResolver;

    /// A5: image generation is optional at the deployment level. Without `SD_CLI_EXECUTABLE` the
    /// adapter answers `503` (so the route stays mounted and says *why*), and nothing is spawned.
    #[tokio::test]
    async fn without_an_executable_the_job_is_refused_with_503() {
        let adapter = StableDiffusionConfigRunnerAdapter::create_adapter(None);
        let job = StableDiffusionJobResolver::create_job("zimageturbo").expect("a known job");
        let result = adapter.run_job(job).await;
        assert!(
            matches!(result, Err(StatusCode::SERVICE_UNAVAILABLE)),
            "a deployment without sd-cli must answer 503, not 500 and not a spawn"
        );
        // and the idle signal is immediately idle, so a borrow is released at once
        adapter.await_job_idle().await;
    }
}
