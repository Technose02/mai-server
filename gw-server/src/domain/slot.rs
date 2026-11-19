//! The closed set of KV-cache slots a request can select through its URL path.
//!
//! A slot URL is `/{slot}/api/v1/…` — the **API routes**. The chat route is the bare host
//! (`/chat`, `/api/v1/…`) and carries the chat slot implicitly: there is no `/default/…` and no
//! `/{slot}/chat…` (D43), which is what [`Slot::has_url_segment`] encodes. The slot decides
//! which persisted KV cache is saved to and restored from. It does **not** decide which model is
//! served (that stays alias-driven) and it is not a `llama-server` slot (there is exactly one
//! slot, `id_slot = 0`).
//!
//! # Three layers, only the first one touches user input
//!
//! | layer | example | source | may it reach a path? |
//! | --- | --- | --- | --- |
//! | URL name | `slot-1` | request path | **no** — compared for an exact match only |
//! | [`Slot`] | variant with `index = 1` | this module's table | no |
//! | file stem | `p1` | constant attached to the variant | yes, always as a constant |
//!
//! Nothing in this module ever builds a filesystem path from a string that came from a request.
//! Callers get a [`Slot`] and use [`Slot::file_stem`], which is a `&'static str` taken from
//! the table below.
//!
//! # Adding a slot
//!
//! Add one entry to [`SLOTS`] and enable it with `--kv-cache-slots N` — **the first N table
//! entries**, where entry 0 is the chat slot and is not a URL. The default `N = 3` therefore
//! enables `default`, `slot-1`, `slot-2` and **routes** the two that have segments: `slot-1`,
//! `slot-2`. Counting routable segments instead would silently make `slot-3` routable at today's
//! default, so the flag keeps counting table entries (D43).
//!
//! The URL name and the file stem are independent on purpose: renaming a URL segment must not
//! rename existing cache files, and a request can never influence a file name.

/// The name of the chat slot — in diagnostics and in the file-stem table, **not** in a url:
/// the chat route is the bare host, so `default` is not a segment any request can use (D43).
pub const DEFAULT_SLOT_URL_NAME: &str = "default";

/// How many entries of [`SLOTS`] are enabled when nothing is configured
/// (`--kv-cache-slots` / `KV_CACHE_PROFILES`).
pub const DEFAULT_ENABLED_SLOTS: usize = 3;

/// One slot of the closed set.
///
/// Constructed only from [`SLOTS`]; there is deliberately no public constructor that takes a
/// string, so no URL content can become a [`Slot`] with attacker-chosen properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Slot {
    index: u8,
    url_name: &'static str,
    file_stem: &'static str,
}

/// The closed set. Order matters: `--kv-cache-slots N` enables the first N entries, and the
/// first entry is the default slot.
const SLOTS: &[Slot] = &[
    Slot {
        index: 0,
        url_name: "default",
        file_stem: "p0",
    },
    Slot {
        index: 1,
        url_name: "slot-1",
        file_stem: "p1",
    },
    Slot {
        index: 2,
        url_name: "slot-2",
        file_stem: "p2",
    },
    // defined but not enabled by default; enable with --kv-cache-slots 4
    Slot {
        index: 3,
        url_name: "slot-3",
        file_stem: "p3",
    },
];

impl Slot {
    /// All defined slots, enabled or not. Used for diagnostics.
    pub fn all() -> &'static [Slot] {
        SLOTS
    }

    /// Resolves a name against the whole table, exact match only — for [`Slot::default_slot`]
    /// and diagnostics, **not** for routing (that is [`Slot::from_url_segment_enabled`], which
    /// also drops entry 0). File stems are never accepted from the outside (`p0` is not a name).
    pub fn from_url_segment(segment: &str) -> Option<Self> {
        SLOTS.iter().copied().find(|p| p.url_name == segment)
    }

    /// Resolves a URL path segment **within the enabled subset** (the first `enabled` entries,
    /// same clamping as [`Slot::enabled`], so routing and persistence can never disagree about
    /// what is enabled). A defined but disabled slot is `None` here — i.e. a `404` — and must
    /// never route into a pipeline that would silently not persist its context. `default` is
    /// `None` too, at every count: it is the chat slot and the chat route is the bare host, so
    /// `/default/…` is a 404 exactly like an unknown name (D43).
    pub fn from_url_segment_enabled(segment: &str, enabled: usize) -> Option<Self> {
        Self::enabled(enabled).find(|p| p.url_name == segment && p.has_url_segment())
    }

    /// The slot for requests without a slot segment. Always defined, because the first
    /// table entry is the default.
    pub fn default_slot() -> Self {
        Self::from_url_segment(DEFAULT_SLOT_URL_NAME)
            .expect("the slot table must contain the default slot")
    }

    /// The first `count` slots, at least one (the default) and never more than defined.
    pub fn enabled(count: usize) -> impl Iterator<Item = Slot> {
        SLOTS.iter().copied().take(count.clamp(1, SLOTS.len()))
    }

    pub fn url_name(self) -> &'static str {
        self.url_name
    }

    /// The constant file-name component. Never derived from request data.
    pub fn file_stem(self) -> &'static str {
        self.file_stem
    }

    pub fn index(self) -> u8 {
        self.index
    }

    pub fn is_default(self) -> bool {
        self.index == 0
    }

    /// Whether this slot **has a URL segment at all** — a property of the table, not of the
    /// configuration. `slot-3` answers `true` here even at the default count, where it does **not**
    /// route: routing is `enabled ∧ has_url_segment`, i.e. [`Slot::from_url_segment_enabled`],
    /// because `--kv-cache-slots N` enables the first N *table entries* (D43). The old name was
    /// `is_routable`, which read as "this routes right now" and cost an afternoon (2026-11-16).
    ///
    /// The chat slot (index 0) deliberately has **none**: the chat route is the bare host
    /// (`/chat`, `/api/v1/…`), so there is no `/default/…` (D43). It stays a table entry — and the
    /// most-used KV identity there is — because [`Slot::default_slot`] and the diagnostics
    /// still resolve it; only the url goes away. Answering `/default/…` with anything but `404`
    /// would advertise a segment that is not part of the surface.
    pub fn has_url_segment(self) -> bool {
        self.index > 0
    }
}

impl std::fmt::Display for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.url_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_names_resolve() {
        assert_eq!(
            Slot::from_url_segment("default"),
            Some(Slot::default_slot())
        );
        let slot1 = Slot::from_url_segment("slot-1").expect("slot-1 must exist");
        assert_eq!(slot1.index(), 1);
        assert_eq!(slot1.file_stem(), "p1");
        assert!(!slot1.is_default());
    }

    #[test]
    fn everything_else_is_rejected() {
        for segment in [
            "",
            " ",
            "default ",
            "default/",
            "/default",
            "DEFAULT",
            "Default",
            "p0", // file stems are internal, never URL names
            "p1",
            "slot",   // prefix only
            "slot-9", // not defined
            "slot-1 ",
            "../default",
            "..",
            ".",
            "default\0",
        ] {
            assert_eq!(
                Slot::from_url_segment(segment),
                None,
                "segment {segment:?} must not resolve to a slot"
            );
        }
    }

    #[test]
    fn enabled_respects_the_configured_count_and_never_drops_the_default() {
        assert_eq!(Slot::enabled(3).count(), 3);
        assert_eq!(Slot::enabled(1).count(), 1);
        assert_eq!(Slot::enabled(0).count(), 1, "at least the default");
        assert_eq!(
            Slot::enabled(usize::MAX).count(),
            Slot::all().len(),
            "capped at the defined set"
        );
        assert_eq!(
            Slot::enabled(2).map(|p| p.url_name()).collect::<Vec<_>>(),
            ["default", "slot-1"]
        );
    }

    #[test]
    fn routing_only_accepts_the_enabled_subset() {
        // default-enabled table entries: default, slot-1, slot-2. Routable: slot-1, slot-2.
        for name in ["slot-1", "slot-2"] {
            assert_eq!(
                Slot::from_url_segment_enabled(name, 3).map(|p| p.url_name()),
                Some(name),
                "{name} must route when 3 slots are enabled"
            );
        }
        // defined but disabled -> no slot, i.e. a 404 at route time. The two halves are pinned
        // separately because the first one *looks* like it should route: `slot-3` does have a URL
        // segment (`has_url_segment() == true`), it is simply not in the enabled subset.
        assert_eq!(
            Slot::from_url_segment("slot-3").map(|p| p.has_url_segment()),
            Some(true),
            "slot-3 has a segment ..."
        );
        assert_eq!(
            Slot::from_url_segment_enabled("slot-3", 3),
            None,
            "... but the default of 3 *table entries* enables default/slot-1/slot-2 only"
        );
        assert_eq!(Slot::from_url_segment_enabled("slot-2", 2), None);
        // enabling more entries makes the same segment route again, no code change
        assert_eq!(
            Slot::from_url_segment_enabled("slot-3", 4).map(|p| p.file_stem()),
            Some("p3")
        );
        // routing is the enabled subset minus entry 0, at every count including the clamped ones
        for count in [0usize, 1, 2, 3, 4, 9, usize::MAX] {
            let routed: Vec<&str> = Slot::all()
                .iter()
                .filter(|p| Slot::from_url_segment_enabled(p.url_name(), count).is_some())
                .map(|p| p.url_name())
                .collect();
            assert_eq!(
                routed,
                Slot::enabled(count)
                    .filter(|p| p.has_url_segment())
                    .map(|p| p.url_name())
                    .collect::<Vec<_>>(),
                "count {count}: routing must be the enabled subset minus the chat slot"
            );
            assert!(
                !routed.contains(&"default"),
                "count {count}: default never routes"
            );
        }
    }

    /// D43: the chat slot is a table entry and a KV identity, never a URL segment. The two
    /// halves stay separate on purpose — `default` still resolves internally and `default_slot()`
    /// still works at a count of 0, while `/default/…` is a 404 like any unknown name.
    #[test]
    fn the_chat_slot_resolves_internally_but_never_from_a_url() {
        assert_eq!(Slot::default_slot().url_name(), "default");
        assert!(!Slot::default_slot().has_url_segment());
        assert_eq!(
            Slot::from_url_segment("default"),
            Some(Slot::default_slot()),
            "the table lookup must keep resolving the chat slot"
        );

        for count in [0usize, 1, 2, 3, 4, 9, usize::MAX] {
            assert_eq!(
                Slot::from_url_segment_enabled("default", count),
                None,
                "`default` must not route at count {count} - the chat route is the bare host"
            );
        }

        // entry 0 stays enabled for persistence at every count, it just has no url
        assert_eq!(
            Slot::enabled(0).map(|p| p.url_name()).collect::<Vec<_>>(),
            ["default"]
        );
        assert!(Slot::enabled(3).any(|p| p.is_default()));
        // and it is the only entry without a segment
        for slot in Slot::all() {
            assert_eq!(slot.has_url_segment(), !slot.is_default(), "{slot}");
        }
    }

    #[test]
    fn file_stems_are_constants_safe_for_a_filename() {
        for slot in Slot::all() {
            let stem = slot.file_stem();
            assert!(
                stem.strip_prefix('p')
                    .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())),
                "file stem {stem:?} must be 'p' followed by digits"
            );
            // the properties llama.cpp's fs_validate_filename enforces, plus no URL coupling
            assert!(!stem.contains('/') && !stem.contains('\\') && !stem.contains(".."));
            assert_ne!(stem, slot.url_name());
        }
    }

    #[test]
    fn indices_and_stems_are_unique() {
        let mut indices: Vec<u8> = Slot::all().iter().map(|p| p.index()).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(indices.len(), Slot::all().len());

        let mut stems: Vec<&str> = Slot::all().iter().map(|p| p.file_stem()).collect();
        stems.sort_unstable();
        stems.dedup();
        assert_eq!(stems.len(), Slot::all().len());
    }

    #[test]
    fn display_uses_the_url_name() {
        assert_eq!(Slot::default_slot().to_string(), "default");
    }
}
