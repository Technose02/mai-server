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

        let stream = stream! {
            // P6.1/D51: the pool claim lives exactly as long as this body — holding it here (not in the
            // handler) is what makes a mid-render chat request wait for the render instead of loading a
            // second model next to a live `sd-cli` (§29d). Dropped when the stream ends or is dropped.
            let _borrow = borrow;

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
