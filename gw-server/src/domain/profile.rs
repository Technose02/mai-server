//! The closed set of KV-cache profiles a request can select through its URL path.
//!
//! A request may arrive as `/{profile}/chat/…` or `/{profile}/api/v1/…`; the profile decides
//! which persisted KV cache is saved to and restored from. It does **not** decide which model is
//! served (that stays alias-driven) and it is not a `llama-server` slot (there is exactly one
//! slot, `id_slot = 0`).
//!
//! # Three layers, only the first one touches user input
//!
//! | layer | example | source | may it reach a path? |
//! | --- | --- | --- | --- |
//! | URL name | `slot-1` | request path | **no** — compared for an exact match only |
//! | [`Profile`] | variant with `index = 1` | this module's table | no |
//! | file stem | `p1` | constant attached to the variant | yes, always as a constant |
//!
//! Nothing in this module ever builds a filesystem path from a string that came from a request.
//! Callers get a [`Profile`] and use [`Profile::file_stem`], which is a `&'static str` taken from
//! the table below.
//!
//! # Adding a profile
//!
//! Add one entry to [`PROFILES`] and enable it with `--kv-cache-profiles N` (first N entries).
//! The URL name and the file stem are independent on purpose: renaming a URL segment must not
//! rename existing cache files, and a request can never influence a file name.

/// The profile used by requests that carry no profile segment (`/chat/…`, `/api/v1/…`).
pub const DEFAULT_PROFILE_URL_NAME: &str = "default";

/// How many entries of [`PROFILES`] are enabled when nothing is configured
/// (`--kv-cache-profiles` / `KV_CACHE_PROFILES`).
pub const DEFAULT_ENABLED_PROFILES: usize = 3;

/// One profile of the closed set.
///
/// Constructed only from [`PROFILES`]; there is deliberately no public constructor that takes a
/// string, so no URL content can become a [`Profile`] with attacker-chosen properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Profile {
    index: u8,
    url_name: &'static str,
    file_stem: &'static str,
}

/// The closed set. Order matters: `--kv-cache-profiles N` enables the first N entries, and the
/// first entry is the default profile.
const PROFILES: &[Profile] = &[
    Profile { index: 0, url_name: "default", file_stem: "p0" },
    Profile { index: 1, url_name: "slot-1", file_stem: "p1" },
    Profile { index: 2, url_name: "slot-2", file_stem: "p2" },
    // defined but not enabled by default; enable with --kv-cache-profiles 4
    Profile { index: 3, url_name: "slot-3", file_stem: "p3" },
];

impl Profile {
    /// All defined profiles, enabled or not. Used for diagnostics.
    pub fn all() -> &'static [Profile] {
        PROFILES
    }

    /// Resolves a URL path segment. Exact match against the URL names only:
    /// file stems are *not* accepted from the outside (`p0` is not a valid segment).
    pub fn from_url_segment(segment: &str) -> Option<Self> {
        PROFILES.iter().copied().find(|p| p.url_name == segment)
    }

    /// Resolves a URL path segment **within the enabled subset** (the first `enabled` entries,
    /// same clamping as [`Profile::enabled`], so routing and persistence can never disagree about
    /// what is enabled). A defined but disabled profile is `None` here — i.e. a `404` — and must
    /// never route into a pipeline that would silently not persist its context.
    pub fn from_url_segment_enabled(segment: &str, enabled: usize) -> Option<Self> {
        Self::enabled(enabled).find(|p| p.url_name == segment)
    }

    /// The profile for requests without a profile segment. Always defined, because the first
    /// table entry is the default.
    pub fn default_profile() -> Self {
        Self::from_url_segment(DEFAULT_PROFILE_URL_NAME)
            .expect("the profile table must contain the default profile")
    }

    /// The first `count` profiles, at least one (the default) and never more than defined.
    pub fn enabled(count: usize) -> impl Iterator<Item = Profile> {
        PROFILES.iter().copied().take(count.clamp(1, PROFILES.len()))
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
}

impl std::fmt::Display for Profile {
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
            Profile::from_url_segment("default"),
            Some(Profile::default_profile())
        );
        let slot1 = Profile::from_url_segment("slot-1").expect("slot-1 must exist");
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
            "p0",       // file stems are internal, never URL names
            "p1",
            "slot",     // prefix only
            "slot-9",   // not defined
            "slot-1 ",
            "../default",
            "..",
            ".",
            "default\0",
        ] {
            assert_eq!(
                Profile::from_url_segment(segment),
                None,
                "segment {segment:?} must not resolve to a profile"
            );
        }
    }

    #[test]
    fn enabled_respects_the_configured_count_and_never_drops_the_default() {
        assert_eq!(Profile::enabled(3).count(), 3);
        assert_eq!(Profile::enabled(1).count(), 1);
        assert_eq!(Profile::enabled(0).count(), 1, "at least the default");
        assert_eq!(
            Profile::enabled(usize::MAX).count(),
            Profile::all().len(),
            "capped at the defined set"
        );
        assert_eq!(
            Profile::enabled(2).map(|p| p.url_name()).collect::<Vec<_>>(),
            ["default", "slot-1"]
        );
    }

    #[test]
    fn routing_only_accepts_the_enabled_subset() {
        // default-enabled set: default, slot-1, slot-2
        for name in ["default", "slot-1", "slot-2"] {
            assert_eq!(
                Profile::from_url_segment_enabled(name, 3).map(|p| p.url_name()),
                Some(name),
                "{name} must route when 3 profiles are enabled"
            );
        }
        // defined but disabled -> no profile, i.e. a 404 at route time
        assert_eq!(Profile::from_url_segment_enabled("slot-3", 3), None);
        assert_eq!(Profile::from_url_segment_enabled("slot-2", 2), None);
        // enabling more entries makes the same segment route again, no code change
        assert_eq!(
            Profile::from_url_segment_enabled("slot-3", 4).map(|p| p.file_stem()),
            Some("p3")
        );
        // the default profile is never disabled, not even by a count of 0
        assert!(Profile::from_url_segment_enabled("default", 0).is_some());
        // clamping matches Profile::enabled exactly
        for count in [0usize, 1, 2, 3, 4, 9, usize::MAX] {
            let routed: Vec<&str> = Profile::all()
                .iter()
                .filter(|p| Profile::from_url_segment_enabled(p.url_name(), count).is_some())
                .map(|p| p.url_name())
                .collect();
            assert_eq!(
                routed,
                Profile::enabled(count).map(|p| p.url_name()).collect::<Vec<_>>(),
                "count {count}: routing must equal the enabled subset"
            );
        }
    }

    #[test]
    fn file_stems_are_constants_safe_for_a_filename() {
        for profile in Profile::all() {
            let stem = profile.file_stem();
            assert!(
                stem.strip_prefix('p')
                    .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())),
                "file stem {stem:?} must be 'p' followed by digits"
            );
            // the properties llama.cpp's fs_validate_filename enforces, plus no URL coupling
            assert!(!stem.contains('/') && !stem.contains('\\') && !stem.contains(".."));
            assert_ne!(stem, profile.url_name());
        }
    }

    #[test]
    fn indices_and_stems_are_unique() {
        let mut indices: Vec<u8> = Profile::all().iter().map(|p| p.index()).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(indices.len(), Profile::all().len());

        let mut stems: Vec<&str> = Profile::all().iter().map(|p| p.file_stem()).collect();
        stems.sort_unstable();
        stems.dedup();
        assert_eq!(stems.len(), Profile::all().len());
    }

    #[test]
    fn display_uses_the_url_name() {
        assert_eq!(Profile::default_profile().to_string(), "default");
    }
}