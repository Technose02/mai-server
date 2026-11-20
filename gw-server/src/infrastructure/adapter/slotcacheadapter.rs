//! The gateway's face of the engine's slot cache: [`SlotCacheOutPort`] ← `LlamaCppSlotCache`.
//!
//! Step **B1c** of the backend-abstraction design. The port speaks the gateway's language (`Slot`,
//! capabilities, token counts); the engine owns the files, the header, the gates and the wire. This
//! adapter is the only place where the two meet, which is why `gw-server` contains no `.slot`, no
//! `manifest.json` and no cache key any more.
//!
//! The **same** `Arc<LlamaCppSlotCache>` is handed to the controller adapter, which tells it which
//! configuration is running (`note_running`). That is deliberate: a cache describes a *process*, and
//! the code that starts the process is the only one that knows its configuration. The gateway never
//! has to pass a llama.cpp type across the port.

use crate::domain::ports::{SlotCacheCapability, SlotCacheOutPort, SlotObservation};
use crate::domain::slot::Slot;
use async_trait::async_trait;
use inference_backends::llamacpp::slotcache::LlamaCppSlotCache;
use std::sync::Arc;

pub struct SlotCacheAdapter {
    cache: Arc<LlamaCppSlotCache>,
}

impl SlotCacheAdapter {
    pub fn create_adapter(cache: Arc<LlamaCppSlotCache>) -> Arc<dyn SlotCacheOutPort> {
        Arc::new(Self { cache })
    }
}

#[async_trait]
impl SlotCacheOutPort for SlotCacheAdapter {
    fn capability(&self) -> SlotCacheCapability {
        // the llama.cpp engine always persists both ways; an engine that cannot would report its
        // own capability here and the gateway would simply stop asking
        SlotCacheCapability::SaveRestore
    }

    async fn save(&self, slot: Slot) -> Option<u64> {
        self.cache
            .save(slot.index())
            .await
            .map(|saved| saved.n_tokens)
    }

    async fn restore(&self, slot: Slot) -> Option<u64> {
        self.cache
            .restore(slot.index())
            .await
            .map(|restored| restored.n_tokens)
    }

    fn usage(&self) -> Option<u64> {
        Some(self.cache.usage())
    }

    async fn slot_state(&self, slot: Slot) -> Option<SlotObservation> {
        self.cache
            .slot_state(slot.index())
            .await
            .map(|(n_prompt_tokens, is_processing)| SlotObservation {
                n_prompt_tokens,
                is_processing,
            })
    }
}
