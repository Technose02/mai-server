//! Agent configuration and model metadata.
//!
//! This crate owns the *data* the gateway needs to know about models — nothing else. It never
//! spawns a process and never talks to a running backend.
//!
//! * [`Profile`] — one file per agent: which weights, which construction-time
//!   parameters, which request defaults.
//! * [`LoadedProfile`] — an agent plus the metadata read from its GGUF header, including
//!   [`LoadedProfile::ctx_for`], which turns an alias context suffix into the context the process
//!   will actually be built with.
//! * [`GgufMeta`] — `n_params`, `size`, `n_embd`, `n_ctx_train`, `n_vocab`, `n_layer`, read from
//!   the header (all shards summed) so they can never drift from the weights on disk.
//! * [`ModelList`] — the payload of the models endpoint.
//!
//! # Invariants
//!
//! * Metadata is derived, not stored. `capabilities` and `vocab-type` are the only exceptions:
//!   they are llama.cpp / UI values a GGUF header cannot provide, so they are carried as
//!   optional overrides (see [`Profile::capabilities`]).
//! * The published model list is a frozen contract for the chat UI — see `docs/PLAN.md` §3.1.
//! * The loader skips anything it cannot serve (missing weights, missing projector, unreadable
//!   header) with one warning, so a profile that cannot start is never advertised.

mod model;
pub use model::{
    contextsizeawarealias::ContextSizeAwareAlias,
    ggufmeta::GgufMeta,
    modelconfiguration::ModelConfiguration,
    modellist::ModelList,
    profile::{
        LoadedProfile, ModelIdentity, Profile, RequestDefaults, RuntimeParams, load_profiles,
    },
};
mod error;
pub use error::{Error, Result};
