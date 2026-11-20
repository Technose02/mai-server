//! **Slot-cache persistence for the llama.cpp engine** — the store, the header and the wire.
//!
//! Moved here by step **B1** (design note §9-B1): "the engine decides everything about
//! persistence". The gateway supplies `(slot, alias)` and the policy numbers; which file a
//! `(slot, alias)` maps to, whether that state may be restored, when it is written and when it is
//! deleted are llama.cpp's own business — llama.cpp blobs carry a magic and a version and nothing
//! else, so the identity gate has to live next to the driver of the process.
//!
//! Three modules, one per concern:
//!
//! | module | is |
//! | --- | --- |
//! | [`manifest`] | the pure half: the config key, the header a blob sits next to, the file naming |
//! | [`store`] | the directory: `flock`, the filesystem report, the startup sweep, the budget |
//! | [`client`] | the wire: llama.cpp's `GET /slots` and `POST /slots/{id}?action=save|restore` |
//! | [`cache`] | the engine's side of it: `save(slot)` / `restore(slot)`, gates, budget, state |
//!
//! The **port** into `gw-server` lives there (`SlotCacheOutPort`), not here: this crate has no
//! opinion about what the gateway does with a save that failed, it only reports what happened.

pub mod cache;
pub mod client;
pub mod manifest;
pub mod store;

pub use cache::{LlamaCppSlotCache, RestoredSlot, SavedSlot, slot_stem};
pub use client::{KvSlotClient, KvSlotClientError, SlotActionResult, SlotInfo};
pub use manifest::{
    KV_CACHE_MANIFEST_FORMAT, KV_CACHE_MANIFEST_SUFFIX, KV_CACHE_SLOT_EXTENSION, KvCacheManifest,
    config_key_of, kv_cache_config_key, manifest_file_name, parse_slot_file_name, slot_file_name,
    slot_file_name_for_manifest,
};
pub use store::{
    EvictionDeletion, EvictionReport, FsReport, KV_CACHE_LOCK_FILE_NAME, KvCacheStore,
    KvCacheStoreStatus, MIN_FREE_BEFORE_SAVE_BYTES, ManifestCheck, StoreError, SweepDeletion,
    SweepPolicy, SweepReport, check_manifest_for_restore, delete_blob_and_manifest, enforce_budget,
    fs_magic_is_ephemeral, fs_magic_name, pre_save_space_ok, remove_manifest_if_present, statfs,
    write_manifest_atomic,
};
