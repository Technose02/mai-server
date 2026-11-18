use crate::{
    application::model::{StableDiffusionPromptDto, StableDiffusionSse},
    domain::{
        model::StableDiffusionJobResolver,
        ports::{PoolBorrow, StableDiffusionConfigRunnerOutPort, StableDiffusionServiceInPort},
    },
};
use async_stream::stream;
use async_trait::async_trait;
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
};
use base64::prelude::{BASE64_STANDARD, Engine};
use inference_backends::stablediffusioncpp::StableDiffusionEvent;
use serde_json::Value;
use std::sync::Arc;

pub struct DefaultStableDiffusionService {
    stable_diffusion_config_runner: Arc<dyn StableDiffusionConfigRunnerOutPort>,
}

impl DefaultStableDiffusionService {
    pub fn create_service(
        stable_diffusion_config_runner: Arc<dyn StableDiffusionConfigRunnerOutPort>,
    ) -> Arc<dyn StableDiffusionServiceInPort> {
        Arc::new(Self {
            stable_diffusion_config_runner,
        })
    }
}

#[async_trait]
impl StableDiffusionServiceInPort for DefaultStableDiffusionService {
    async fn abort_all(&self) {
        self.stable_diffusion_config_runner.abort_all().await;
    }

    async fn list_apis(&self) -> Result<Value, StatusCode> {
        Ok(StableDiffusionJobResolver::sd_apis())
    }

    async fn process_prompt(
        &self,
        sd_config: &str,
        prompt_dto: StableDiffusionPromptDto,
        borrow: PoolBorrow,
    ) -> Result<Response, StatusCode> {
        let mut job = StableDiffusionJobResolver::create_job(sd_config)?;

        job = job
            .with_width(prompt_dto.width)
            .with_height(prompt_dto.height)
            .with_prompt(prompt_dto.prompt);

        if let Some(init_png_b64_data) = prompt_dto.init_png {
            match BASE64_STANDARD.decode(init_png_b64_data) {
                Ok(init_png_data) => {
                    job = job.with_init_png(init_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_1 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_1(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_2 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_2(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_3 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_3(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_4 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_4(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_5 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_5(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_6 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_6(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_7 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_7(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_8 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_8(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_9 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_9(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(ref_png_b64_data) = prompt_dto.ref_png_10 {
            match BASE64_STANDARD.decode(ref_png_b64_data) {
                Ok(ref_png_data) => {
                    job = job.with_ref_png_10(ref_png_data);
                }
                Err(_) => {
                    return Err(StatusCode::BAD_REQUEST);
                }
            }
        }

        if let Some(cfg_scale) = prompt_dto.cfg_scale {
            job = job.with_cfg_scale(cfg_scale);
        }

        if let Some(steps) = prompt_dto.steps {
            job = job.with_steps(steps);
        }

        if let Some(guidance) = prompt_dto.guidance {
            job = job.with_guidance(guidance);
        }

        let mut receiver = self
            .stable_diffusion_config_runner
            .run_job(job.clone())
            .await?;

        // B3/D78: the pool claim outlives the response body. A client that closes its SSE body only
        // closes the event channel — `sd-cli` keeps rendering (§35.1, measured), so a borrow released
        // on body-drop would let a chat request load a model next to a live renderer, which then dies.
        // The claim is therefore moved into a task that waits for the **child to exit**.
        {
            let runner = self.stable_diffusion_config_runner.clone();
            tokio::spawn(async move {
                runner.await_job_idle().await;
                drop(borrow);
            });
        }

        let stream = stream! {
            let mut heartbeat_interval = tokio::time::interval(std::time::Duration::from_secs(10));
            let mut progress = None;

            loop {

                tokio::select! {

                    _ = heartbeat_interval.tick() => {
                        let json = if let Some((step,nsteps)) = progress {
                            serde_json::to_string(&StableDiffusionSse::Progress{step, nsteps}).unwrap()
                        } else {
                            serde_json::to_string(&&StableDiffusionSse::GenerationStarted).unwrap()
                        };
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                    }
                    optional_evt = receiver.recv() => {
                        if let Some(evt) = optional_evt {
                            heartbeat_interval.reset();

                            match evt {
                                StableDiffusionEvent::GenerationStarted { seed: _, started_at: _ } => {
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::GenerationStarted) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::GenerationStarted"))
                                    }
                                    continue;
                                },
                                StableDiffusionEvent::Progress {step,nsteps, duration: _} => {
                                    progress = Some((step, nsteps));
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::Progress {step, nsteps}) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::Progress"))
                                    }
                                    continue;
                                },
                                StableDiffusionEvent::StdOutLine(text) => {
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::StdOutLine{text}) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::StdOutLine"))
                                    }
                                    continue;
                                },
                                StableDiffusionEvent::StdErrLine(text) => {
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::StdErrLine{text}) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::StdErrLine"))
                                    }
                                    continue;
                                },
                                StableDiffusionEvent::Error(e) => {
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::Error{message: e.to_string()}) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::Error"))
                                    }
                                    break;
                                },
                                StableDiffusionEvent::GenerationFinished{boxed_data, duration:_} => {
                                    let b64_encoded_image = BASE64_STANDARD.encode(*boxed_data);
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::GenerationFinished{
                                        b64_encoded_image,
                                        cfg_scale: job.cfg_scale(),
                                        width: job.width(),
                                        height: job.height(),
                                        prompt: job.prompt().into(),
                                        guidance: job.guidance(),
                                        seed: job.seed(),
                                        steps: job.steps(),
                                        scheduler: job.scheduler(),
                                        sampling_method: job.sampling_method(),
                                        ref_image_args: job.ref_image_args().clone(),
                                        init_png: Box::new(job.init_png().clone()),
                                        ref_png_1: Box::new(job.ref_png_1().clone()),
                                        ref_png_2: Box::new(job.ref_png_2().clone()),
                                        ref_png_3: Box::new(job.ref_png_3().clone()),
                                        ref_png_4: Box::new(job.ref_png_4().clone()),
                                        ref_png_5: Box::new(job.ref_png_5().clone()),
                                        ref_png_6: Box::new(job.ref_png_6().clone()),
                                        ref_png_7: Box::new(job.ref_png_7().clone()),
                                        ref_png_8: Box::new(job.ref_png_8().clone()),
                                        ref_png_9: Box::new(job.ref_png_9().clone()),
                                        ref_png_10: Box::new(job.ref_png_10().clone()),
                                        lora_models: Box::new(job.lora_models().clone()),
                                    }) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::GenerationFinished"))
                                    }
                                    break;
                                },
                                StableDiffusionEvent::Killed => {
                                    if let Ok(json) = serde_json::to_string(&StableDiffusionSse::Killed) {
                                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json))
                                    } else {
                                        yield Ok(Event::default().event("error").data("error serializing StableDiffusionSse::Killed"))
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        };
        Ok(Sse::new(stream).into_response())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_backends::stablediffusioncpp::StableDiffusionJob;
    use std::sync::{
        Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::sync::{Mutex as TokioMutex, Notify, mpsc};

    /// A runner whose `sd-cli` is a fiction: it hands out an event channel, keeps the sender alive
    /// (so the stream does not end by itself) and lets the test decide when "the child exits".
    struct MockRunner {
        idle: Arc<Notify>,
        aborts: Arc<AtomicUsize>,
        jobs: Arc<AtomicUsize>,
        keep: StdMutex<Vec<mpsc::Sender<StableDiffusionEvent>>>,
    }

    impl MockRunner {
        fn new() -> (Arc<dyn StableDiffusionConfigRunnerOutPort>, Arc<Self>) {
            let me = Arc::new(Self {
                idle: Arc::new(Notify::new()),
                aborts: Arc::new(AtomicUsize::new(0)),
                jobs: Arc::new(AtomicUsize::new(0)),
                keep: StdMutex::new(Vec::new()),
            });
            (me.clone(), me)
        }
        /// the child exits (or was killed): the idle wait resolves. `notify_one` stores a permit,
        /// so a test that signals before the waiter registered still releases the borrow.
        fn child_exits(&self) {
            self.idle.notify_one();
        }
    }

    #[async_trait]
    impl StableDiffusionConfigRunnerOutPort for MockRunner {
        async fn abort_all(&self) {
            self.aborts.fetch_add(1, Ordering::SeqCst);
        }
        async fn run_job(
            &self,
            _job: StableDiffusionJob,
        ) -> Result<mpsc::Receiver<StableDiffusionEvent>, StatusCode> {
            self.jobs.fetch_add(1, Ordering::SeqCst);
            let (tx, rx) = mpsc::channel(4);
            self.keep.lock().unwrap().push(tx);
            Ok(rx)
        }
        async fn await_job_idle(&self) {
            self.idle.notified().await;
        }
    }

    fn dto() -> StableDiffusionPromptDto {
        StableDiffusionPromptDto {
            prompt: "a test".into(),
            width: 512,
            height: 512,
            ..Default::default()
        }
    }

    /// §6b (a): a client that drops the response body keeps the pool borrowed until the child is
    /// gone — this is the whole of B3/D78. Before it, dropping the body released the borrow while
    /// `sd-cli` kept rendering (`docs/unreviewed-areas.md` §35.1).
    #[tokio::test]
    async fn a_dropped_body_keeps_the_pool_borrowed_until_the_child_is_gone() {
        let (runner, mock) = MockRunner::new();
        let service = DefaultStableDiffusionService::create_service(runner);

        let lock = Arc::new(TokioMutex::new(()));
        let borrow = PoolBorrow::new(lock.clone().lock_owned().await);

        let response = service
            .process_prompt("zimageturbo", dto(), borrow)
            .await
            .unwrap();
        assert_eq!(mock.jobs.load(Ordering::SeqCst), 1);

        // the client closes the tab: the SSE body goes away, the renderer does not
        drop(response);
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            lock.try_lock().is_err(),
            "the pool must stay borrowed while the child is still rendering"
        );

        // the child finally exits
        mock.child_exits();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            lock.try_lock().is_ok(),
            "the borrow must be released once the child is gone"
        );
    }

    /// §6b (b)/(c): a render that a `/stop` aborts also releases the borrow — and only after the
    /// child is gone, exactly once.
    #[tokio::test]
    async fn an_aborted_render_releases_the_borrow_once_the_child_is_gone() {
        let (runner, mock) = MockRunner::new();
        let service = DefaultStableDiffusionService::create_service(runner.clone());

        let lock = Arc::new(TokioMutex::new(()));
        let borrow = PoolBorrow::new(lock.clone().lock_owned().await);

        let response = service
            .process_prompt("zimageturbo", dto(), borrow)
            .await
            .unwrap();
        drop(response);

        service.abort_all().await;
        assert_eq!(
            mock.aborts.load(Ordering::SeqCst),
            1,
            "/stop aborts the child"
        );
        assert!(
            lock.try_lock().is_err(),
            "an abort is not the release point - the child is still exiting"
        );

        mock.child_exits();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let guard = lock.try_lock();
        assert!(
            guard.is_ok(),
            "the borrow is released when the child is gone"
        );
        drop(guard);
        assert!(
            lock.try_lock().is_ok(),
            "releasing is idempotent - the lock is free, not re-taken"
        );
    }

    /// A render whose job cannot even start must not pin the pool: `run_job` failing returns the
    /// error and the borrow dies with the call.
    #[tokio::test]
    async fn a_failed_job_start_releases_the_borrow() {
        struct FailingRunner;
        #[async_trait]
        impl StableDiffusionConfigRunnerOutPort for FailingRunner {
            async fn abort_all(&self) {}
            async fn run_job(
                &self,
                _job: StableDiffusionJob,
            ) -> Result<mpsc::Receiver<StableDiffusionEvent>, StatusCode> {
                Err(StatusCode::INTERNAL_SERVER_ERROR)
            }
            async fn await_job_idle(&self) {}
        }
        let service = DefaultStableDiffusionService::create_service(Arc::new(FailingRunner));

        let lock = Arc::new(TokioMutex::new(()));
        let borrow = PoolBorrow::new(lock.clone().lock_owned().await);
        let err = service.process_prompt("zimageturbo", dto(), borrow).await;
        assert!(err.is_err());
        drop(err);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            lock.try_lock().is_ok(),
            "a job that never started must not leave the pool borrowed"
        );
    }
}
