//! Agent configuration and model metadata.
//!
//! This crate owns the *data* the gateway needs to know about models — nothing else. It never
//! spawns a process and never talks to a running backend.
//!
//! * [`AgentConfiguration`] — one file per agent: which weights, which construction-time
//!   parameters, which request defaults.
//! * [`LoadedAgent`] — an agent plus the metadata read from its GGUF header, including
//!   [`LoadedAgent::ctx_for`], which turns an alias context suffix into the context the process
//!   will actually be built with.
//! * [`GgufMeta`] — `n_params`, `size`, `n_embd`, `n_ctx_train`, `n_vocab`, `n_layer`, read from
//!   the header (all shards summed) so they can never drift from the weights on disk.
//! * [`ModelList`] — the payload of the models endpoint.
//!
//! # Invariants
//!
//! * Metadata is derived, not stored. `capabilities` and `vocab-type` are the only exceptions:
//!   they are llama.cpp / UI values a GGUF header cannot provide, so they are carried as
//!   optional overrides (see [`AgentConfiguration::capabilities`]).
//! * The published model list is a frozen contract for the chat UI — see `docs/PLAN.md` §3.1.
//! * The loader skips anything it cannot serve (missing weights, missing projector, unreadable
//!   header) with one warning, so an agent that cannot start is never advertised.

mod model;
pub use model::{
    agentconfiguration::{
        AgentConfiguration, LoadedAgent, ModelIdentity, RequestDefaults, RuntimeParams, load_agents,
    },
    contextsizeawarealias::ContextSizeAwareAlias,
    ggufmeta::GgufMeta,
    modelconfiguration::ModelConfiguration,
    modellist::ModelList,
};
mod error;
pub use error::{Error, Result};
