//! Backend adapters: how a model becomes a child process, and how that process is driven.
//!
//! `llamacpp` builds the `llama-server` command line and supervises it through
//! [`managed_process`]; `stablediffusioncpp` and ComfyUI cover image generation.
//!
//! # The process identity (`group_key`)
//!
//! [`LlamaCppConfigArgs::group_key`] answers one question: *two configurations, one process or
//! two?* It contains the weights, `ctx-size`, GPU layers, load mode, flash-attn, batching, KV
//! types, cache sizes, speculative-decoding settings and the reasoning *process* flags — and
//! deliberately excludes everything the gateway can put into a request body (sampling,
//! `chat_template_kwargs`, `reasoning_effort`).
//!
//! `PartialEq` is defined as equality of that key. That is what stops a 90 GB model from being
//! reloaded because a client changed `temperature`.

mod comfyui;
pub mod llamacpp;
pub mod stablediffusioncpp;

pub use comfyui::{
    AttnSetting, ComfyUiBackend, ComfyUiBackendController, ComfyUiConfig, ComfyUiConfigArgs,
    VRamSetting,
};
pub use llamacpp::{
    ContextSize, LlamaCppBackend, LlamaCppBackendController, LlamaCppConfigArgs,
    LlamaCppRequestDefaults, LlamaCppRunConfig, LoadMode, OnOffAutoValue,
};

pub type LlamaCppProcessState = managed_process::ProcessState<LlamaCppRunConfig>;
