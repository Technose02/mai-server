use crate::{
    application::{middleware::check_auth, model::StableDiffusionPromptDto},
    model::{ApplicationConfig, SecurityConfig},
};
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Json, Path, State},
    http::{Response, StatusCode},
    routing::{Router, get, post},
};
use serde_json::Value;
use std::sync::Arc;
use tracing::error;

pub fn create_router(
    config: Arc<dyn ApplicationConfig>,
    security_config: Arc<dyn SecurityConfig>,
) -> Router {
    Router::new()
        .route("/api/sd/{sd_config}", post(post_stablediffusion_request))
        .layer(DefaultBodyLimit::max(usize::MAX))
        .layer(axum::middleware::from_fn_with_state(
            security_config.clone(),
            check_auth,
        ))
        .route("/api/sd", get(get_sd_info))
        .with_state(config)
}

async fn get_sd_info(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
) -> Result<Json<Value>, StatusCode> {
    application_config
        .stable_diffusion_service()
        .list_apis()
        .await
        .map(Json)
}

async fn post_stablediffusion_request(
    State(application_config): State<Arc<dyn ApplicationConfig>>,
    Path(sd_config): Path<String>,
    Json(prompt_dto): Json<StableDiffusionPromptDto>,
) -> Result<Response<Body>, StatusCode> {
    // P6.1 / D51 — the borrow. One render at a time: `borrow_pool_for_render` takes the D40 activation
    // lock, so a second `POST /api/sd` waits for this one, and a chat request arriving mid-render waits
    // instead of loading a second model next to a live `sd-cli` (§29d). Inside the borrow: the running
    // profile's KV is saved, **both** backends are stopped, and the KV claims are cleared — the restore
    // is deliberately *lazy* (the next chat request reloads and restores), because this handler returns
    // while the job is still streaming through the response body (§29b). Do not restore here.
    let borrow = application_config
        .models_service()
        .borrow_pool_for_render()
        .await
        .map_err(|error| {
            error!("could not borrow the pool for the stable-diffusion render: {error:?}");
            StatusCode::SERVICE_UNAVAILABLE
        })?;

    // the claim travels with the response body: it must outlive this handler
    application_config
        .stable_diffusion_service()
        .process_prompt(&sd_config, prompt_dto, borrow)
        .await
}
