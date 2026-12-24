//! Gateway startup: configuration directory, accelerator selection, TLS, routers.
//!
//! Everything host-shaped lives here for now (the plan is a `host-policy.json`):
//!
//! * the profile's `backend` block — which binary (and environment) it runs. There is no
//!   accelerator flag any more: the path *is* the build, and gw-server does not know the word
//!   "vulkan" (design §7). `LLAMACPP_FALLBACK_EXECUTABLE` is the kind's internal fallback only.
//!   (was: `AcceleratorBackend` — which `llama-server` binary and which environment it gets. Both
//!   backends are first-class; `--rocm` / `--vulkan` is a startup switch.
//! * `LlamaCppBackendConfig` — ports and exec directories, all overridable by flag or env.
//! * `physical_core_count()` — `--threads` / `--threads-batch` default to physical cores, not SMT
//!   siblings: on a unified-memory APU an over-subscribed CPU side competes with the GPU for
//!   bandwidth.
//!
//! The configuration directory is resolved at **compile time**
//! (`CARGO_MANIFEST_DIR/../staticmodelconfig/static_config_files`), so a binary always reads the
//! configs of the tree it was built in.

use axum::routing::Router;
use axum_server::tls_rustls::RustlsConfig;
use gw_server::{
    application,
    domain::{
        ports::{
            ModelLoaderOutPort, ModelManagerServiceInPort, ModelsServiceInPort, NeverCancelled,
            OpenAiRequestForwardPServiceInPort, RequestCancel, StableDiffusionServiceInPort,
        },
        service::{
            DefaultModelsService, DefaultStableDiffusionService,
            InferenceBackendModelManagerService, OpenAiClientRequestForwardService,
        },
        slot::Slot,
    },
    infrastructure::adapter::{
        LlamaCppControllerAdapter, LocalLlamaCppClientAdapter, SlotCacheAdapter,
        StableDiffusionConfigRunnerAdapter, StaticModelLoader,
    },
    model::{ApplicationConfig, SecurityConfig},
};
use inference_backends::llamacpp::slotcache::{
    KvCacheStoreStatus, KvSlotClient, LlamaCppSlotCache, SweepPolicy,
};
use rand::Rng;
use rustls::pki_types::{IpAddr, Ipv4Addr};
use std::{
    borrow::Cow,
    collections::HashMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
use tracing::{info, warn};

//const SERVER_DOMAIN: &str = "mai-server.ipv64.net";
const SERVER_DOMAIN: &str = "w0zteduifhh6rjyc.myfritz.net";

const MAISERVER_LOG_KEY: &str = "MAISERVER_LOG";
const RANDOM_APIKEY_LEN: u8 = 25;
pub const LLAMACPP_LLM_PORT: u16 = 11440;
pub const LLAMACPP_LLM_PORT_ENV: &str = "LLAMACPP_LLM_PORT";
pub const LLAMACPP_EMBEDDINGS_PORT: u16 = 11441;
pub const LLAMACPP_EMBEDDINGS_PORT_ENV: &str = "LLAMACPP_EMBEDDINGS_PORT";
const LLAMACPP_LLM_TIMEOUT_SECS: u16 = 60000;
const STABLEDIFFUSION_EXECUTABLE_ENV: &str = "SD_CLI_EXECUTABLE";

/// The `sd-cli` binary this deployment renders with: a **full path** from `SD_CLI_EXECUTABLE`.
///
/// There is deliberately no default and no build-directory guess: which build (and therefore which
/// graphics backend) is a property of the binary, and gw-server must not know the word "vulkan"
/// (design §6c/§7). Unset or not-an-executable-file => `None` => image generation is off for this run.
fn stable_diffusion_executable() -> Option<PathBuf> {
    let value = std::env::var(STABLEDIFFUSION_EXECUTABLE_ENV).ok()?;
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let path = PathBuf::from(value);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() => Some(path),
        Ok(_) => {
            warn!(
                "{STABLEDIFFUSION_EXECUTABLE_ENV}='{value}' is not a file - image generation disabled"
            );
            None
        }
        Err(error) => {
            warn!(
                "{STABLEDIFFUSION_EXECUTABLE_ENV}='{value}' is not usable ({error}) - image generation disabled"
            );
            None
        }
    }
}

/// where the gateway expects (and starts) its two llama-server backends.
/// every value is overridable via CLI-flag or environment-variable so a test
/// instance can be pointed at spare ports / fixture directories without ever
/// touching the live pair on the default ports.
#[derive(Clone)]
pub struct LlamaCppBackendConfig {
    pub llm_port: u16,
    pub embeddings_port: u16,
    pub llm_execdir: String,
    pub embeddings_execdir: String,
}

impl Default for LlamaCppBackendConfig {
    fn default() -> Self {
        let env_or = |key: &str, fallback: &str| {
            std::env::var(key).unwrap_or_else(|_| {
                info!("{key} not set in env, defaulting to '{fallback}'");
                fallback.to_string()
            })
        };
        let env_port = |key: &str, fallback: u16| match std::env::var(key) {
            Ok(value) => value.parse::<u16>().unwrap_or_else(|_| {
                panic!("invalid value for {key} in env: '{value}' (expected a port number)")
            }),
            Err(_) => {
                info!("{key} not set in env, defaulting to '{fallback}'");
                fallback
            }
        };
        Self {
            llm_port: env_port(LLAMACPP_LLM_PORT_ENV, LLAMACPP_LLM_PORT),
            embeddings_port: env_port(LLAMACPP_EMBEDDINGS_PORT_ENV, LLAMACPP_EMBEDDINGS_PORT),
            llm_execdir: env_or(
                gw_server::LLAMACPP_EXECDIR_LLM_ENV,
                gw_server::LLAMACPP_EXECDIR_LLM,
            ),
            embeddings_execdir: env_or(
                gw_server::LLAMACPP_EXECDIR_EMBEDDINGS_ENV,
                gw_server::LLAMACPP_EXECDIR_EMBEDDINGS,
            ),
        }
    }
}

/// KV-cache persistence policy (`docs/kv-cache-slots.md` §10).
///
/// **Phase 2.1 parsed and reported it; 2.2 gave it a directory; 2.3 gave it the startup sweep;**
/// **2.4 hands the directory to the spawned LLM backend (`--slot-save-path`).** With a location
/// set, startup creates it, holds `flock(.lock)` for the life of the process, reports the
/// filesystem underneath it, and sweeps the directory (`inference_backends::llamacpp::slotcache`)
/// before anything is spawned. The fields act: `max_age_days` bounds the sweep (2.3),
/// `min_tokens` gates the save (3.2c) and `max_gb` is the post-save eviction budget (3.4). The slot
/// table itself is **fixed** (ten entries, all routable, `domain::slot`), so there is no slot
/// count here any more — the flag that used to carry it is gone (operator decision, 2026-11-19).
#[derive(Clone, Debug)]
pub struct KvCacheConfig {
    /// the user-scoped **root** every cache lives under (design §4, `--kv-cache-root` /
    /// `MAI_KV_CACHE_ROOT` / `$XDG_CACHE_HOME`…). Always reported at startup, enabled or not —
    /// `None` means no root could be derived at all (a container without `HOME`), and persistence
    /// is then off for the run (design §9b-5)
    pub cache_root: Option<PathBuf>,
    /// where the blobs will live; `None` = persistence disabled (`none`, or no usable root).
    /// Defaults to `<cache_root>/llama-cpp` — the engine's own subdirectory — unless
    /// `--kv-cache-persistence-location` names the directory itself.
    /// As of 2.2 this path is created and locked at startup — and refused (persistence off for the
    /// run) if another instance owns it
    pub persistence_location: Option<PathBuf>,
    /// total budget for all blobs, in GiB, as asked for. The filesystem-bound number
    /// (`min(max_gb, available − reserve)`) is computed from the 2.2 `statfs` report and printed in
    /// the startup line; step 3.4 is the first code that acts on it
    pub max_gb: u64,
    /// startup sweep (live as of 2.3): entries whose last use is older than this are deleted
    pub max_age_days: u64,
    /// contexts shorter than this are never persisted
    pub min_tokens: usize,
}

pub const KV_CACHE_PERSISTENCE_LOCATION_ENV: &str = "KV_CACHE_PERSISTENCE_LOCATION";
/// the root override (design §4/A3): CLI `--kv-cache-root` wins over this, this wins over the
/// per-OS default
pub const KV_CACHE_ROOT_ENV: &str = "MAI_KV_CACHE_ROOT";
pub const KV_CACHE_MAX_GB_ENV: &str = "KV_CACHE_MAX_GB";
pub const KV_CACHE_MAX_AGE_DAYS_ENV: &str = "KV_CACHE_MAX_AGE_DAYS";
pub const KV_CACHE_MIN_TOKENS_ENV: &str = "KV_CACHE_MIN_TOKENS";

/// application directory under the user's cache root (design §4)
pub const CACHE_ROOT_APP_DIR: &str = "mai-server";
/// the llama.cpp engine's own subdirectory of the cache root (design §4: `<root>/llama-cpp/…`).
/// The per-engine split is what lets a second engine keep its own layout under one root
pub const KV_CACHE_ENGINE_SUBDIR: &str = "llama-cpp";
/// the value that switches persistence off entirely
const KV_CACHE_DISABLED_VALUE: &str = "none";
const KV_CACHE_MAX_GB_DEFAULT: u64 = 64;
const KV_CACHE_MAX_AGE_DAYS_DEFAULT: u64 = 6;
const KV_CACHE_MIN_TOKENS_DEFAULT: usize = 2048;

/// Which platform's cache convention [`cache_root_from`] applies. Injected, so all three are
/// testable on one box (design §9-A3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheRootOs {
    Linux,
    MacOs,
    Windows,
}

impl CacheRootOs {
    /// the platform this binary was built for
    pub fn host() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }
}

/// The user-scoped cache root of design §4, as a **pure** function over an injected environment:
///
/// | OS | default |
/// | --- | --- |
/// | Linux | `$XDG_CACHE_HOME/mai-server` → `~/.cache/mai-server` |
/// | macOS | `$XDG_CACHE_HOME/mai-server` → `~/Library/Caches/mai-server` |
/// | Windows | `$XDG_CACHE_HOME/mai-server` → `%LOCALAPPDATA%\mai-server\cache` |
///
/// `XDG_CACHE_HOME` wins on every platform when it is set to a non-empty value: it is the portable
/// spelling of “the user's cache directory”, and on Linux it *is* the documented default. An empty
/// value is ignored (the XDG spec says so, and an empty `$HOME` must not produce `/`-relative
/// paths). `None` = nothing to derive from — a container or systemd unit without `HOME` — and
/// persistence then stays off for the run with a warning (design §9b-5), rather than guessing.
pub fn cache_root_from(env: &dyn Fn(&str) -> Option<String>, os: CacheRootOs) -> Option<PathBuf> {
    let var = |key: &str| env(key).filter(|value| !value.trim().is_empty());
    if let Some(xdg) = var("XDG_CACHE_HOME") {
        return Some(PathBuf::from(xdg).join(CACHE_ROOT_APP_DIR));
    }
    match os {
        CacheRootOs::Linux => {
            var("HOME").map(|home| PathBuf::from(home).join(".cache").join(CACHE_ROOT_APP_DIR))
        }
        CacheRootOs::MacOs => var("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join(CACHE_ROOT_APP_DIR)
        }),
        CacheRootOs::Windows => {
            var("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join(CACHE_ROOT_APP_DIR).join("cache"))
        }
    }
}

/// the process's own cache root (the host's OS convention, the real environment)
fn default_cache_root() -> Option<PathBuf> {
    cache_root_from(&|key| std::env::var(key).ok(), CacheRootOs::host())
}

/// The directory of this executable — the base every *relative* cache path resolves against
/// (the cwd is never a base: a `--kv-cache-root caches` typed in one shell must not land in the
/// directory the gateway happens to be started from).
fn exe_dir() -> Option<PathBuf> {
    match std::env::current_exe() {
        Ok(exe) => exe.parent().map(Path::to_path_buf),
        Err(error) => {
            warn!("cannot determine the executable directory ({error})");
            None
        }
    }
}

/// A relative path against the executable's directory; an absolute one as given.
fn resolve_against_exe(raw: &str) -> Option<PathBuf> {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        return Some(path);
    }
    match exe_dir() {
        Some(base) => Some(base.join(path)),
        None => {
            warn!(
                "cannot resolve the relative cache path '{raw}' - persistence disabled for this run"
            );
            None
        }
    }
}

/// Resolve a configured location: `none` → disabled, absolute → as given, relative → against the
/// **executable's directory**, never the cwd (design §10). Deliberately not canonicalised here: the
/// directory need not exist yet, and 2.2 creates and canonicalises it
/// (`inference_backends::llamacpp::slotcache::KvCacheStore::open`).
fn resolve_kv_cache_location(raw: &str) -> Option<PathBuf> {
    if raw == KV_CACHE_DISABLED_VALUE {
        return None;
    }
    resolve_against_exe(raw)
}

/// env-backed number, logging the fallback the same way `LlamaCppBackendConfig` does
fn env_kv_number<T>(key: &str, fallback: T) -> T
where
    T: std::str::FromStr + Copy + std::fmt::Display,
{
    match std::env::var(key) {
        Ok(value) => value.parse::<T>().unwrap_or_else(|_| {
            panic!("invalid value for {key} in env: '{value}' (expected a number)")
        }),
        Err(_) => {
            info!("{key} not set in env, defaulting to '{fallback}'");
            fallback
        }
    }
}

/// CLI value for a numeric flag; a bad value is a startup error, like every other flag here
fn cli_number<T>(flag: &str, value: &str) -> T
where
    T: std::str::FromStr,
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    value
        .parse::<T>()
        .unwrap_or_else(|error| panic!("invalid value for \"{flag}\": {value} ({error})"))
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        // A3 (design §4): the root is resolved first — it supplies the default store directory.
        // Env beats the OS default here; `--kv-cache-root` beats both and is applied by `main`
        // after the flag loop (`with_cache_root`), so the flag order on the command line does not
        // matter.
        let cache_root = match std::env::var(KV_CACHE_ROOT_ENV) {
            Ok(value) if !value.trim().is_empty() => {
                let resolved = resolve_against_exe(&value);
                match &resolved {
                    Some(path) => info!(
                        "{KV_CACHE_ROOT_ENV}='{value}' -> cache root '{}'",
                        path.display()
                    ),
                    None => info!(
                        "{KV_CACHE_ROOT_ENV}='{value}' could not be resolved - using the default cache root"
                    ),
                }
                resolved.or_else(default_cache_root)
            }
            _ => default_cache_root(),
        };
        // an explicit location names the store directory **itself**, so it wins over the root
        let persistence_location = match std::env::var(KV_CACHE_PERSISTENCE_LOCATION_ENV) {
            Ok(value) => {
                let resolved = resolve_kv_cache_location(&value);
                match &resolved {
                    Some(path) => info!(
                        "{KV_CACHE_PERSISTENCE_LOCATION_ENV}='{value}' -> KV caches under '{}'",
                        path.display()
                    ),
                    None => info!(
                        "{KV_CACHE_PERSISTENCE_LOCATION_ENV}='{value}' -> KV-cache persistence disabled"
                    ),
                }
                resolved
            }
            Err(_) => match &cache_root {
                Some(root) => {
                    let dir = root.join(KV_CACHE_ENGINE_SUBDIR);
                    info!(
                        "{KV_CACHE_PERSISTENCE_LOCATION_ENV} not set in env, defaulting to '{}'",
                        dir.display()
                    );
                    Some(dir)
                }
                None => {
                    info!(
                        "no cache root could be derived (no {KV_CACHE_ROOT_ENV}, XDG_CACHE_HOME, HOME or LOCALAPPDATA) - KV-cache persistence disabled"
                    );
                    None
                }
            },
        };

        Self {
            cache_root,
            persistence_location,
            max_gb: env_kv_number(KV_CACHE_MAX_GB_ENV, KV_CACHE_MAX_GB_DEFAULT),
            max_age_days: env_kv_number(KV_CACHE_MAX_AGE_DAYS_ENV, KV_CACHE_MAX_AGE_DAYS_DEFAULT),
            min_tokens: env_kv_number(KV_CACHE_MIN_TOKENS_ENV, KV_CACHE_MIN_TOKENS_DEFAULT),
        }
    }
}

impl KvCacheConfig {
    /// A3: apply the CLI `--kv-cache-root` on top of what env and the OS default produced.
    ///
    /// Precedence is **CLI > env > OS default**, and an *explicit location*
    /// (`--kv-cache-persistence-location`, flag or env) names the store directory itself: it stays
    /// untouched, whatever the root says, so the two knobs can never fight over the directory —
    /// which one wins does not depend on the order the operator typed the flags in.
    fn with_cache_root(mut self, root: Option<PathBuf>, explicit_location: bool) -> Self {
        if let Some(root) = root {
            if !explicit_location {
                self.persistence_location = Some(root.join(KV_CACHE_ENGINE_SUBDIR));
            }
            self.cache_root = Some(root);
        }
        self
    }
}

/// The always-logged cache-root line (design §4, step A3). Printed on **every** start —
/// persistence on, off, or refused — so which directory the caches belong to, which cap and which
/// age bound apply are never in doubt, and a run with persistence silently disabled cannot hide.
///
/// `on` is the *store's* verdict, not the configuration's: a configured-but-refused directory
/// reports `off` here and carries its reason in the store line above.
pub fn cache_root_summary(kv_cache: &KvCacheConfig, store: &KvCacheStoreStatus) -> String {
    let root = match &kv_cache.cache_root {
        Some(path) => format!("'{}'", path.display()),
        None => "none (no XDG_CACHE_HOME, HOME or LOCALAPPDATA to derive it from)".to_string(),
    };
    let persistence = if store.store().is_some() { "on" } else { "off" };
    format!(
        "using cache_root {root} (kv persistence: {persistence}, {} GiB, {} days)",
        kv_cache.max_gb, kv_cache.max_age_days
    )
}

/// Log the effective KV-cache policy once, after the flags and the store (`2.2`) have been
/// resolved. Pure on purpose: the wording, the `disabled` spelling and the fs-bound budget are then
/// verified without starting the gateway. The slot table is fixed at ten and all of it routes
/// (operator decision, 2026-11-19), so there is no count or clamp to report.
///
/// `store` must be the outcome of opening `kv_cache.persistence_location` (which is how `main`
/// builds them): the location in this line is the **store's verdict** about that path — the
/// canonical directory it owns, the path it was refused, or `disabled`.
fn kv_cache_policy_summary(kv_cache: &KvCacheConfig, store: &KvCacheStoreStatus) -> String {
    let slots: &[Slot] = Slot::all();
    // entry 0 is the chat slot and has no url (D43): the line says which segments a request can
    // actually put in a path
    let routed: Vec<&str> = slots
        .iter()
        .filter(|slot| slot.has_url_segment())
        .map(|slot| slot.url_name())
        .collect();
    let routed = if routed.is_empty() {
        "none".to_owned()
    } else {
        routed.join(", ")
    };
    let location = match store {
        // the canonical path of the directory this run owns, not the string that was typed
        KvCacheStoreStatus::Ready(open) => format!("'{}'", open.dir().display()),
        // configured but refused for this run (a second instance holds `.lock`, the path is not
        // usable, …): the path stays visible - which one was refused is the useful part
        KvCacheStoreStatus::Unavailable { location, .. } => {
            format!("'{}' - off for this run", location.display())
        }
        KvCacheStoreStatus::NotConfigured => "disabled".to_string(),
    };
    // the fs-bound budget only exists once 2.2 has measured a filesystem; without one the flag is
    // all there is to say
    let budget = match store.budget_note(kv_cache.max_gb) {
        Some(note) => format!("{} GiB{note}", kv_cache.max_gb),
        None => format!("{} GiB", kv_cache.max_gb),
    };
    let summary = format!(
        "kv-cache policy: location={location}, budget={budget}, max-age={} days (from last use), min-tokens={}, slots={} table entries (fixed), routed: {}",
        kv_cache.max_age_days,
        kv_cache.min_tokens,
        slots.len(),
        routed
    );
    summary
}

/// Log the phase-2.2 store report: where the blobs will live, what the filesystem under them is
/// worth, and the two cases the operator has to hear about (an ephemeral mount, a directory that
/// belongs to another instance).
fn log_kv_cache_store(store: &KvCacheStoreStatus) {
    if let Some(line) = store.report_line() {
        info!("{line}");
    }
    for warning in store.warnings() {
        warn!("{warning}");
    }
}

/// The identity of the llama.cpp build this run will spawn, in the manifest's `llama_build` form
/// (`b<build>-<commit>` — what `llama_build_info()` in llama.cpp's `common/build-info.cpp`
/// produces). Asked of **the binary itself** with `--version`, never inferred: a checkout can hold
/// a source tree, a stamp and a binary that all disagree (measured on this machine: `build/` had
/// git HEAD 184f65360, a stamped `build-info.cpp` of 11783/339f3242c, and a binary reporting
/// 10087/1f66c3ce1), and it is the binary that will write and read the blobs. Same resolution as
/// the spawn: `command` relative to `execdir`.
///
/// `None` = could not be determined (no binary, unparseable output). The sweep then skips its
/// `llama_build` rule rather than deleting every blob it cannot match.
/// Every `(executable, build)` this run can spawn: the catalogue's profiles, deduplicated by binary
/// (A2c - the profile names the binary, so several build trees may be pinned at once).
fn catalogue_build_identities(execdir: &str) -> Vec<(String, String)> {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../staticmodelconfig/static_config_files");
    let mut executables: Vec<String> = match staticmodelconfig::load_profiles(&dir) {
        Ok((profiles, _)) => profiles
            .iter()
            .map(|p| {
                p.configuration
                    .backend
                    .executable()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect(),
        Err(error) => {
            warn!("cannot read the catalogue to learn its binaries: {error}");
            Vec::new()
        }
    };
    executables.sort();
    executables.dedup();
    executables
        .into_iter()
        .filter_map(|exe| {
            llama_build_identity(&exe, execdir)
                .map(|build| (exe.clone(), build))
                .or_else(|| {
                    warn!("cannot read the llama.cpp build of '{exe}'");
                    None
                })
        })
        .collect()
}

fn llama_build_identity(command: &str, execdir: &str) -> Option<String> {
    let output = Command::new(command)
        .current_dir(execdir)
        .arg("--version")
        .output()
        .ok()?;
    parse_build_identity(&output.stdout).or_else(|| parse_build_identity(&output.stderr))
}

fn parse_build_identity(bytes: &[u8]) -> Option<String> {
    parse_build_identity_text(&String::from_utf8_lossy(bytes))
}

/// `llama_print_build_info()` writes `version: <v> (build <N>, commit <C>)` — `--version` sends it
/// to **stderr** and exits 0 before any model or socket exists.
fn parse_build_identity_text(text: &str) -> Option<String> {
    let build = text
        .split_once("build ")?
        .1
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    let commit = text
        .split_once("commit ")?
        .1
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .collect::<String>();
    if build.is_empty() || commit.is_empty() {
        return None;
    }
    Some(format!("b{build}-{commit}"))
}

/// Phase 2.3: run the §12 startup sweep over the store this instance owns and log it — one `info`
/// per deletion plus the summary line, always before the first spawn (`kv_store` is opened before
/// any controller exists, and while it lives the `flock` keeps other writers out). Only a store we
/// actually hold can be swept; a refused or disabled one has nothing to delete and nothing locked.
fn run_kv_cache_sweep(
    store: &inference_backends::llamacpp::slotcache::KvCacheStore,
    kv_cache: &KvCacheConfig,
    builds: &[(String, String)],
) {
    // A2c: one identity per binary the catalogue can spawn. All 49 profiles pinning one commit is the
    // normal case (one entry); pinning two is legal and then both builds' blobs must survive.
    if builds.is_empty() {
        warn!(
            "cannot read a llama.cpp build from any configured executable - the sweep cannot match blobs to a build, so it keeps entries it cannot verify instead of deleting them"
        );
    } else {
        for (exe, build) in builds {
            info!("kv-cache sweep: '{build}' (from '{exe}')");
        }
    }
    let known: Vec<String> = builds.iter().map(|(_, b)| b.clone()).collect();
    match store.sweep(&SweepPolicy {
        max_age_days: kv_cache.max_age_days,
        current_builds: &known,
    }) {
        Ok(report) => {
            for deletion in &report.deleted {
                info!(
                    "kv-cache sweep: deleted '{}' ({}) - {}",
                    deletion.name,
                    deletion.display_size(),
                    deletion.reason
                );
            }
            info!("{}", report.summary_line());
        }
        Err(error) => warn!(
            "kv-cache sweep failed ({error}) - the sweep stops here for this run; the store stays claimed and the next start sweeps again (deletions are idempotent)"
        ),
    }
}

fn log_kv_cache_policy(kv_cache: &KvCacheConfig, store: &KvCacheStoreStatus) {
    // A3: the root first, on every run, before the policy line
    info!("{}", cache_root_summary(kv_cache, store));
    info!("{}", kv_cache_policy_summary(kv_cache, store));
    // the honest version of the state: with an open store the directory really exists, is
    // locked, the sweep above really did delete, the spawned LLM backend really gets
    // `--slot-save-path`, and a profile/model switch really saves and restores (P3.2c/d)
    match store {
        KvCacheStoreStatus::Ready(_) => info!(
            "KV-cache save/restore is live (P3.2) - the directory above exists, is locked, was swept, the spawned LLM backend receives --slot-save-path, and a profile or model switch saves and restores the profile's blob"
        ),
        _ => warn!(
            "KV-cache persistence is off for this run - the policy above is parsed and reported only: no cache directory touched, no sweep, no --slot-save-path in the backend, nothing saved or restored"
        ),
    }
}

/// runtime switches that only matter for testing / development instances
#[derive(Clone, Default)]
pub struct RunOptions {
    /// skip starting the default embedding-model at boot (a test instance must
    /// not load models on machines without spare RAM)
    /// Start the default embeddings backend at boot instead of lazily (D65). Lazy is the default:
    /// embeddings load on the first embeddings request and are stopped again when an LLM request
    /// arrives, so the pool is never shared with a prompt.
    pub eager_embeddings: bool,
    /// skip the "ensure a language model is served" step when the chat-ui
    /// document is requested (prevents a fixture-test from spawning real
    /// llama-server processes with real model configs)
    pub skip_chatui_model_ensure: bool,
    /// keep the upstream pwa service worker instead of neutralising it.
    /// off by default: when the ui is served under /chat, the worker's precache
    /// pins a stale document + bundle across llama.cpp rebuilds.
    pub chat_pwa: bool,
    /// Headroom, in GiB, that the memory guard demands on top of an profile's declared
    /// `runtime.memory-gib` before it refuses to spawn the backend (`--memfree-reserve-gib`,
    /// default 8). Only profiles that declare a footprint are guarded.
    pub memfree_reserve_gib: u32,
    /// For non-streaming JSON chat completions, commit `200 OK` with chunked JSON whitespace
    /// heartbeats while model activation/prefill/generation is still running
    /// (`--nonstream-json-keepalive`). Off by default: activation errors keep their real status
    /// (`503`, D68) unless an operator opts in.
    pub nonstream_json_keepalive: bool,
}

/// The llama.cpp kind's **internal fallback** binary. No shipped profile relies on it (every profile
/// names its own `backend.config.executable`, A1/A2), it exists for test fixtures and for a
/// hand-written profile that forgot one; a spawn with it would look for `llama-server` on `$PATH`.
const LLAMACPP_FALLBACK_EXECUTABLE: &str = "llama-server";

const LLAMACPP_THREADS_ENV: &str = "LLAMACPP_THREADS";
const LLAMACPP_THREADS_BATCH_ENV: &str = "LLAMACPP_THREADS_BATCH";

/// Kills `llama-server` processes from a previous gateway run that were left behind.
///
/// `kill_on_drop(true)` does not help when the gateway is terminated by a signal that skips
/// destructors (`SIGTERM`, `SIGKILL`): the child keeps running and keeps the port, the GTT pool
/// and its memory. The next start then dies with an unhelpful "exit status 1" (the port is
/// taken) or thrashes the machine (an old model still holds RAM).
///
/// Detection is deliberately narrow: a process is reaped only if its `argv[0]` is exactly the
/// backend command we are about to use **and** its command line carries one of our own backend
/// ports. Orphans cannot be found by `ppid == 1` alone - on a systemd user session they are
/// re-parented to `systemd --user`, not to init.
fn reap_orphaned_backends(ports: &[u16]) -> usize {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return 0;
    };
    let mut killed = 0;

    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<i32>().ok())
        else {
            continue;
        };
        if pid == std::process::id() as i32 {
            continue;
        }

        let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
            continue;
        };
        let cmdline = String::from_utf8_lossy(&cmdline);
        let tokens: Vec<&str> = cmdline.split('\0').collect();
        let argv0 = tokens.first().copied().unwrap_or_default();
        // A2b: the binary is per profile now, so several build trees can exist and any of them may
        // have left an orphan. The match is therefore on the binary's *name*, plus one of our own
        // backend ports - which is what makes a process ours to reap either way (docs/AGENTS §1 A:
        // ports, not names, identify a served endpoint).
        let is_backend_binary = std::path::Path::new(argv0)
            .file_name()
            .map(|name| name == "llama-server")
            .unwrap_or(false);
        if !is_backend_binary {
            continue;
        }

        // only a process that serves one of *our* ports is a leftover gateway backend
        let uses_our_port = tokens.windows(2).any(|pair| {
            pair[0] == "--port"
                && pair[1]
                    .parse::<u16>()
                    .is_ok_and(|port| ports.contains(&port))
        });
        if !uses_our_port {
            continue;
        }

        warn!("killing orphaned backend pid {pid} ('{argv0}') left behind by a previous run");
        let _ = std::process::Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status();
        killed += 1;
    }

    killed
}

/// Waits until every port can be bound, so a reaped process has actually let go of it.
fn wait_for_free_ports(host: &str, ports: &[u16], timeout: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    loop {
        let all_free = ports
            .iter()
            .all(|port| std::net::TcpListener::bind((host, *port)).map(drop).is_ok());
        if all_free {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

/// Number of physical cores (SMT siblings folded) used for `--threads` / `--threads-batch`.
/// On a unified-memory APU an over-subscribed CPU side competes with the iGPU for bandwidth.
/// Every model file this box can serve — model path, projector and draft of every loaded agent —
/// deduplicated. Fed to the backends' cold-box page-cache sweep (handover §6.3): dropping only the
/// *target's* pages leaves the previous run's GGUF cache behind (measured 78-80 GiB after a
/// `cpu-moe` run), which is exactly the memory the next big start needs.
fn catalogue_page_cache_paths(loader: &Arc<dyn ModelLoaderOutPort>) -> Vec<String> {
    let mut paths: Vec<String> = Vec::new();
    for agent in loader.get_loaded_profiles() {
        let model = &agent.configuration.model;
        for path in [
            Some(model.model_path.as_str()),
            model.mmproj_path.as_deref(),
            model.model_draft.as_deref(),
            model.lora_path.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if !path.is_empty() && !paths.iter().any(|known| known == path) {
                paths.push(path.to_owned());
            }
        }
    }
    info!(
        "page-cache sweep: the catalogue names {} model file(s) to drop before a cold-box start",
        paths.len()
    );
    paths
}

fn physical_core_count() -> i8 {
    use std::collections::HashSet;

    let mut siblings: HashSet<String> = HashSet::new();
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let path = entry.path().join("topology/thread_siblings_list");
            if let Ok(list) = std::fs::read_to_string(path) {
                siblings.insert(list.trim().to_owned());
            }
        }
    }

    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let cores = if siblings.is_empty() {
        logical
    } else {
        siblings.len()
    };
    cores.clamp(1, logical).min(i8::MAX as usize) as i8
}

fn env_thread_count(key: &str, fallback: i8) -> i8 {
    match std::env::var(key) {
        Ok(value) => value.parse::<i8>().unwrap_or_else(|_| {
            panic!("invalid value for {key} in env: '{value}' (expected a thread count)")
        }),
        Err(_) => fallback,
    }
}

struct MyAppState {
    openai_chat_completions_service: Arc<dyn OpenAiRequestForwardPServiceInPort>,
    openai_embeddings_service: Arc<dyn OpenAiRequestForwardPServiceInPort>,
    languagemodelmanager_service: Arc<dyn ModelManagerServiceInPort>,
    embeddingmodelmanager_service: Arc<dyn ModelManagerServiceInPort>,
    models_service: Arc<dyn ModelsServiceInPort>,
    stable_diffusion_service: Arc<dyn StableDiffusionServiceInPort>,
    nonstream_json_keepalive_interval: Option<std::time::Duration>,
}

impl ApplicationConfig for MyAppState {
    fn openai_chat_completions_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
        self.openai_chat_completions_service.clone()
    }

    fn openai_embeddings_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
        self.openai_embeddings_service.clone()
    }

    fn languagemodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
        self.languagemodelmanager_service.clone()
    }

    fn embeddingmodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
        self.embeddingmodelmanager_service.clone()
    }

    fn models_service(&self) -> Arc<dyn ModelsServiceInPort> {
        self.models_service.clone()
    }

    fn stable_diffusion_service(&self) -> Arc<dyn StableDiffusionServiceInPort> {
        self.stable_diffusion_service.clone()
    }

    fn nonstream_json_keepalive_interval(&self) -> Option<std::time::Duration> {
        self.nonstream_json_keepalive_interval
    }
}

struct MySecurityConfig {
    apikey: Option<String>,
}

impl SecurityConfig for MySecurityConfig {
    fn get_apikey(&self) -> Option<std::borrow::Cow<'_, str>> {
        self.apikey
            .as_ref()
            .map(|apikey| Cow::Owned(apikey.clone()))
    }
}

/// The KV-cache outcome of startup handed to the app: the parsed policy and the canonical
/// directory the spawned LLM backend receives as `--slot-save-path` (`None` = persistence off
/// for this run), plus the identity of the llama.cpp build this run spawns (the manifest's
/// `llama_build` field, 3.3a; `None` = the binary did not answer `--version`). The store
/// itself stays in `main` — dropping it would release the flock.
#[derive(Clone)]
struct KvCacheStartup {
    config: KvCacheConfig,
    slot_save_path: Option<String>,
    llama_builds: Vec<(String, String)>,
    /// The store this run holds (`None` = persistence off/refused, D30). The **engine's** slot cache
    /// is built from it inside `create_app`, where the backend's api key is known; the `Arc` also
    /// keeps the directory lock alive for the life of the server (B1c).
    store: Option<Arc<inference_backends::llamacpp::slotcache::KvCacheStore>>,
    /// Where the gateway keeps its own state (the tracked chat model, P5.6): the cache **root**, not
    /// the engine's store directory.
    state_dir: Option<std::path::PathBuf>,
}

async fn create_app(
    provided_apikey: Option<String>,
    localhost: bool,
    log_request_info: bool,
    backend_config: LlamaCppBackendConfig,
    run_options: RunOptions,
    kv_startup: KvCacheStartup,
) -> (Router, Arc<dyn ApplicationConfig>) {
    let security_config = match provided_apikey {
        None if localhost => Arc::new(MySecurityConfig { apikey: None }),
        Some(apikey) => Arc::new(MySecurityConfig {
            apikey: Some(apikey),
        }),
        None => {
            const CHARSET: &[u8] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
            let mut rng = rand::rng();

            let apikey = (0..RANDOM_APIKEY_LEN)
                .map(|_| {
                    let idx = rng.random_range(0..CHARSET.len());
                    CHARSET[idx] as char
                })
                .collect();

            info!("your current api-key is '{apikey}'");
            Arc::new(MySecurityConfig {
                apikey: Some(apikey),
            })
        }
    };

    // init adapters
    let llamacpp_llm_client = LocalLlamaCppClientAdapter::create_adapter(
        backend_config.llm_port,
        security_config.clone(),
    );
    let llamacpp_embeddings_client = LocalLlamaCppClientAdapter::create_adapter(
        backend_config.embeddings_port,
        security_config.clone(),
    );

    // The catalogue is read **before** the backends are created: the cold-box page-cache sweep needs
    // every model file this box can serve, not just the one being started (handover §6.3).
    let model_loader = StaticModelLoader::create_adapter_with_profiles_dir(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../staticmodelconfig/static_config_files"),
        // P1.3b: the operator's own short list, next to the catalogue. Optional — absent means
        // "catalogue only", which is how every existing checkout behaves.
        Some(
            &std::env::var_os("MAISERVER_AGENTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../staticmodelconfig/profiles")
                }),
        ),
        security_config.clone(),
    )
    .unwrap();

    let catalogue_model_paths = catalogue_page_cache_paths(&model_loader);

    // **B1c**: the engine's slot cache — one object, two users. The models service asks it to save and
    // restore a slot through `SlotCacheOutPort`; the LLM controller tells it which configuration is
    // running, because a cache describes a *process* and only the code that starts it knows that.
    // `None` = persistence off or refused for this run (D30): nothing is saved, nothing is restored.
    let slot_cache = kv_startup
        .store
        .clone()
        .filter(|_| kv_startup.slot_save_path.is_some())
        .map(|store| {
            LlamaCppSlotCache::new(
                store,
                KvSlotClient::create_adapter(
                    backend_config.llm_port,
                    security_config.get_apikey().map(|key| key.into_owned()),
                ),
                kv_startup.llama_builds.clone(),
                kv_startup.config.min_tokens,
                kv_startup.config.max_gb,
            )
        });

    let llamacpp_llm_backend_controller = LlamaCppControllerAdapter::create_adapter(
        backend_config.llm_port,
        Some(LLAMACPP_LLM_TIMEOUT_SECS),
        LLAMACPP_FALLBACK_EXECUTABLE,
        backend_config.llm_execdir.clone(),
        kv_startup.slot_save_path.clone(),
        run_options.memfree_reserve_gib,
        catalogue_model_paths.clone(),
        slot_cache.clone(),
    )
    .await;
    let llamacpp_embeddings_backend_controller = LlamaCppControllerAdapter::create_adapter(
        backend_config.embeddings_port,
        None,
        LLAMACPP_FALLBACK_EXECUTABLE,
        backend_config.embeddings_execdir.clone(),
        // the embeddings server never saves slot KV (design §11: the LLM controller only)
        None,
        run_options.memfree_reserve_gib,
        catalogue_model_paths,
        // … and it has no slot cache either: `EngineTarget::Embeddings` carries no slot
        None,
    )
    .await;

    // init services
    let parallel_llamacpp_requests = 1_u8;
    // Physical cores instead of SMT siblings; env overrides keep the test instance flexible.
    let physical_cores = physical_core_count();
    let number_of_llamacpp_threads = env_thread_count(LLAMACPP_THREADS_ENV, physical_cores);
    let number_of_llamacpp_batch_threads =
        env_thread_count(LLAMACPP_THREADS_BATCH_ENV, physical_cores);
    info!(
        "llama.cpp threads: {number_of_llamacpp_threads} (batch {number_of_llamacpp_batch_threads}, physical cores {physical_cores})"
    );

    let openai_chat_completions_service =
        OpenAiClientRequestForwardService::create_service(llamacpp_llm_client);
    let openai_embeddings_service =
        OpenAiClientRequestForwardService::create_service(llamacpp_embeddings_client);
    let models_service = DefaultModelsService::create_service(
        llamacpp_llm_backend_controller.clone(),
        llamacpp_embeddings_backend_controller.clone(),
        model_loader,
        parallel_llamacpp_requests,
        number_of_llamacpp_threads,
        number_of_llamacpp_batch_threads,
        HashMap::new(),
        // **B1c**: the slot cache as a port. The gateway no longer knows a file name, a header or a
        // cache key — it asks the engine to persist or restore a slot and gets a token count back.
        slot_cache.clone().map(SlotCacheAdapter::create_adapter),
        // P5.6: where the *gateway's* own persisted state lives (the tracked chat model) — the cache
        // root, not the engine's store directory
        kv_startup.state_dir.clone(),
    );

    // P5.6: the tracked chat model survives a restart — restore it before any request can read
    // the (still empty) in-memory state
    models_service.restore_persisted_chat_model().await;

    if !run_options.eager_embeddings {
        // D65: Lazy by default. An embeddings backend costs ~3 GiB (declared) plus its device buffers
        // and its file pages, and it is idle 99 % of the time - starting it at boot spends that pool
        // before anyone asked for an embedding, and (with the LLM guard) can make the first big chat
        // request be refused for memory the user never asked to be used. It now starts on the first
        // embeddings request and is stopped again as soon as an LLM request arrives.
        info!(
            "embeddings are lazy: no embeddings backend is started at boot (--eager-embeddings to restore the old behaviour)"
        );
    } else {
        // start default embeddings-model
        let default_model = models_service.get_default_embeddingmodel_alias();
        // startup is not tied to an HTTP request: the cancellation signal never fires (D40)
        let no_cancel: std::sync::Arc<dyn RequestCancel> = std::sync::Arc::new(NeverCancelled);
        // a failure here must not kill the gateway: on machines without spare
        // ram (or without the model file) this is a degraded, not a dead server
        if models_service
            .ensure_requested_embeddingmodel_is_served(&default_model, &no_cancel)
            .await
            .is_err()
        {
            warn!(
                "error starting default embedding-model ('{default_model}') - continuing without it; embeddings requests will retry on demand"
            );
        }
    }

    let languagemodelmanager_service =
        InferenceBackendModelManagerService::create_service(llamacpp_llm_backend_controller);
    let embeddingmodelmanager_service =
        InferenceBackendModelManagerService::create_service(llamacpp_embeddings_backend_controller);

    // Image generation is not an engine (design §6c): one on-demand job, no supervised process, no
    // slot. Its binary is deployment configuration, not a gw-server concept - so it is a full path in
    // `SD_CLI_EXECUTABLE`, and *nothing* here knows about vulkan or rocm. Unset/unusable => the route
    // stays mounted and answers 503 with that reason; the rest of the gateway is unaffected.
    let path_to_stablediffusioncpp = stable_diffusion_executable();
    match &path_to_stablediffusioncpp {
        Some(path) => info!("stable diffusion: '{}'", path.display()),
        None => info!(
            "{STABLEDIFFUSION_EXECUTABLE_ENV} is not set to an executable file - the stable-diffusion route will answer 503"
        ),
    }
    let stable_diffusion_config_runner =
        StableDiffusionConfigRunnerAdapter::create_adapter(path_to_stablediffusioncpp);
    let stable_diffusion_service =
        DefaultStableDiffusionService::create_service(stable_diffusion_config_runner);

    let nonstream_json_keepalive_interval = run_options
        .nonstream_json_keepalive
        .then_some(gw_server::model::NONSTREAM_JSON_KEEPALIVE_INTERVAL);
    if let Some(interval) = nonstream_json_keepalive_interval {
        info!(
            "non-streaming JSON keepalive enabled: early 200 + chunked JSON whitespace every {}s",
            interval.as_secs()
        );
    }

    // build configuration(s)
    let config = Arc::new(MyAppState {
        openai_chat_completions_service,
        openai_embeddings_service,
        languagemodelmanager_service,
        embeddingmodelmanager_service,
        models_service,
        stable_diffusion_service,
        nonstream_json_keepalive_interval,
    });

    let router = Router::new()
        // the api surface
        .merge(application::open_ai_router(
            config.clone(),
            security_config.clone(),
        ))
        // the chat surface: the `/chat` ui proxy, the tracked chat model route, `/model` & `/stop`.
        // Merged separately because it is a self-contained module on its way out - when the chat
        // frontend becomes external (open-webui et al.), this line and `chat_router.rs` go, and the
        // api above is untouched.
        .merge(application::chat_router(
            config.clone(),
            security_config.clone(),
            application::chat_router::ChatUiOptions {
                ensure_chat_model_on_document: !run_options.skip_chatui_model_ensure,
                forward_pwa_service_worker: run_options.chat_pwa,
            },
        ))
        .merge(application::stable_diffusion_router(
            config.clone(),
            security_config.clone(),
        ));
    // D47 (P5.5, 2026-11-16): the admin API is **gone**, not disabled. `PUT /admin/llamacpp/llm`
    // accepted a full run config and started a backend with arbitrary argv, bypassing the profile
    // policy, the D40 activation lock, the §9 case table and the tracked chat alias — the one way to
    // make `current_slot` lie. Its read side lives at `POST /api/v1/chat/completions` with
    // `/model` (bare = state readout, P5.4) and its write side at `/model <alias>`. Deleting the
    // routes means an old client gets the router's own `404` (D46), which is the intended answer.

    let router = if log_request_info {
        router.layer(axum::middleware::from_fn(
            application::middleware::request_logger,
        ))
    } else {
        router
    };

    // the config is handed back with the router: the 4.1 shutdown hook needs the
    // models service and the two manager services from `main`
    (router, config)
}

/// 4.1 (design §14): the SIGTERM/SIGINT sequence — save the current profile (3.5
/// semantics: under the 3.2b activation lock, best-effort — a failed save logs
/// inside `save_kv` and the shutdown proceeds), then stop **both** backends so
/// the exit does not orphan them (D21: a signal-killed gateway otherwise leaves
/// `llama-server` children holding ports and GTT). The stops are idempotent
/// (`on_stop_process` returns early on `Stopped`/`Stopping`), so a signal that
/// follows a `/stop` (3.5) is a no-op save over stopped backends. A dead backend
/// fails the save promptly (connection refused) and never blocks the shutdown;
/// a save that is still running finishes (D20 — no wall-clock deadline).
async fn save_and_stop_backends(config: &Arc<dyn ApplicationConfig>) {
    config.models_service().save_current_before_stop().await;
    config
        .languagemodelmanager_service()
        .stop_llamacpp_process()
        .await;
    config
        .embeddingmodelmanager_service()
        .stop_llamacpp_process()
        .await;
}

fn init_logging() {
    use std::fs::File;
    use tracing_subscriber::{Registry, filter::LevelFilter, fmt, prelude::*};

    // 1. Log-Level als `LevelFilter` ermitteln
    let max_level = if let Ok(max_log_level) = std::env::var(MAISERVER_LOG_KEY) {
        match max_log_level.to_lowercase().as_str() {
            "info" => LevelFilter::INFO,
            "trace" => LevelFilter::TRACE,
            "debug" => LevelFilter::DEBUG,
            "error" => LevelFilter::ERROR,
            "warn" => LevelFilter::WARN,
            _ => LevelFilter::ERROR,
        }
    } else {
        LevelFilter::INFO
    };

    println!("max-level: {max_level}");

    // 2. Datei-Writer erstellen
    let file = File::options()
        .append(true)
        .create(true)
        .open("./log.txt")
        .expect("Konnte Logdatei nicht erstellen oder öffnen");

    // 3. Die Layer definieren
    let stdout_layer = fmt::layer().with_writer(std::io::stdout);
    let file_layer = fmt::layer().with_writer(file).with_ansi(false);

    // 4. Layer mit dem globalen LevelFilter kombinieren und initialisieren
    Registry::default()
        .with(stdout_layer)
        .with(file_layer)
        .with(max_level) // LevelFilter implementiert das `Layer`-Trait korrekt
        .init();
}

/// Keeps a stateful NAT/router mapping alive while a long generation has produced no HTTP bytes.
/// Linux inherits listener socket options into accepted connections.
fn configure_listener_keepalive(listener: &std::net::TcpListener) -> std::io::Result<()> {
    let socket = socket2::SockRef::from(listener);
    socket.set_keepalive(true)?;
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(std::time::Duration::from_secs(10))
        .with_interval(std::time::Duration::from_secs(10));
    socket.set_tcp_keepalive(&keepalive)
}

#[tokio::main]
async fn main() {
    /*
    if let Ok(max_log_level) = std::env::var(MAISERVER_LOG_KEY) {
        let max_level = match max_log_level.to_lowercase().as_str() {
            "info" => Level::INFO,
            "trace" => Level::TRACE,
            "debug" => Level::DEBUG,
            "error" => Level::ERROR,
            "warn" => Level::WARN,
            _ => Level::ERROR,
        };
        tracing_subscriber::fmt().with_max_level(max_level).init();
    } else {
        tracing_subscriber::fmt().init();
    }
    */
    init_logging();

    let mut args = std::env::args();
    let (
        host,
        port,
        tls,
        provided_api_key,
        provided_log_request_info,
        backend_config,
        run_options,
        kv_cache,
    ) = {
        let mut port = None;
        let mut api_key = None;
        let mut log_request_info = false;
        let mut no_https = false;
        let mut override_host = None;
        // env (or built-in defaults) provide the baseline; CLI flags below win
        let mut backend_config = LlamaCppBackendConfig::default();
        let mut run_options = RunOptions::default();
        // env (or built-in defaults) first, CLI flags below win; see `KvCacheConfig` for what
        // phase 2.1 does with it (parse + report only)
        let mut kv_cache = KvCacheConfig::default();
        // A3: `--kv-cache-root` and `--kv-cache-persistence-location` are both CLI and both touch
        // the store directory, so they are collected and resolved after the loop — an explicit
        // location wins over the root whatever the order on the command line
        let mut kv_root_cli: Option<String> = None;
        let mut kv_location_cli = false;
        // memory guard headroom (see `RunOptions::memfree_reserve_gib`).
        //
        // History, because the number looks arbitrary: the guard shipped with **8**, and on 2026-11-13
        // 06:35 a start passed at 115 GiB MemFree with that 8 GiB reserve and the Vulkan device was lost
        // during the 76 GiB upload (`amdgpu_vm_validate() failed` / `vk::Queue::submit:
        // ErrorDeviceLost`) — a hard freeze. `7e3afc8` then set 24 GiB (desktop + `bge-m3`) so that
        // "88 GiB mmap agent + live desktop" could not pass at all; that is what made the big profiles
        // cold-box-only (88 + 24 = 112 > any live-desktop MemFree).
        //
        // **Operator directive 2026-11-14: 24 -> 8** (D57), to be able to switch to the 104 GiB
        // Flash-Next agent without rebooting. Read the consequence: 88 + 8 = 96 GiB, i.e. it passes on
        // the measured best live-desktop state (106.2 GiB), which is *below* the 115 GiB at which the
        // same shape froze. The guard no longer protects that case; the log says so, once, at WARN
        // (`llamacpp/mod.rs`) — and the safe desktop path remains the `-lowram` (cpu-moe) profile.
        let mut memfree_reserve_gib: u32 = 8;

        while let Some(a) = args.next() {
            if port.is_none() && (a == "--port" || a == "-p") {
                if let Some(port_value) = args.next() {
                    if let Ok(provided_port) = port_value.parse::<u16>() {
                        port = Some(provided_port);
                    } else {
                        panic!("invalid value for \"-p\" (\"--port\") provided: {port_value}")
                    }
                } else {
                    panic!("no value for \"-p\" (\"--port\") provided")
                }
            } else if a == "--port" || a == "-p" {
                panic!("you must not provide \"-p\" (\"--port\") more than once")
            }

            if a == "--llamacpp-llm-port" {
                let value = args
                    .next()
                    .expect("no value for \"--llamacpp-llm-port\" provided");
                backend_config.llm_port = value.parse::<u16>().unwrap_or_else(|_| {
                    panic!("invalid value for \"--llamacpp-llm-port\": {value}")
                });
            }

            if a == "--llamacpp-embeddings-port" {
                let value = args
                    .next()
                    .expect("no value for \"--llamacpp-embeddings-port\" provided");
                backend_config.embeddings_port = value.parse::<u16>().unwrap_or_else(|_| {
                    panic!("invalid value for \"--llamacpp-embeddings-port\": {value}")
                });
            }

            if a == "--llamacpp-execdir" {
                let value = args
                    .next()
                    .expect("no value for \"--llamacpp-execdir\" provided");
                backend_config.llm_execdir = value.clone();
                backend_config.embeddings_execdir = value;
            }

            if a == "--eager-embeddings" {
                run_options.eager_embeddings = true;
            }

            if a == "--no-default-embedding-startup" {
                // Accepted for compatibility with existing launch scripts. Since D65 this is the
                // default, so the flag only records that somebody asked for it.
                info!(
                    "--no-default-embedding-startup is the default since D65 (embeddings are lazy)"
                );
            }

            // ---- KV-cache policy (phase 2.1: parsed, validated, logged; nothing else) ----
            if a == "--memfree-reserve-gib" {
                let value = args
                    .next()
                    .expect("no value for \"--memfree-reserve-gib\" provided");
                memfree_reserve_gib = cli_number::<u32>("--memfree-reserve-gib", &value);
            }

            if a == "--kv-cache-root" {
                let value = args
                    .next()
                    .expect("no value for \"--kv-cache-root\" provided (a directory)");
                kv_root_cli = Some(value);
            }

            if a == "--kv-cache-persistence-location" {
                let value = args.next().expect(
                    "no value for \"--kv-cache-persistence-location\" provided (a path, or 'none')",
                );
                // 'none', an absolute path, or a path relative to the executable's directory;
                // an unresolvable relative path warns and disables persistence (resolve_*)
                kv_cache.persistence_location = resolve_kv_cache_location(&value);
                kv_location_cli = true;
            }

            if a == "--kv-cache-max-gb" {
                let value = args
                    .next()
                    .expect("no value for \"--kv-cache-max-gb\" provided");
                kv_cache.max_gb = cli_number::<u64>("--kv-cache-max-gb", &value);
            }

            if a == "--kv-cache-max-age-days" {
                let value = args
                    .next()
                    .expect("no value for \"--kv-cache-max-age-days\" provided");
                kv_cache.max_age_days = cli_number::<u64>("--kv-cache-max-age-days", &value);
            }

            if a == "--kv-cache-min-tokens" {
                let value = args
                    .next()
                    .expect("no value for \"--kv-cache-min-tokens\" provided");
                kv_cache.min_tokens = cli_number::<usize>("--kv-cache-min-tokens", &value);
            }

            if a == "--no-chatui-model-ensure" {
                run_options.skip_chatui_model_ensure = true;
            }

            if a == "--chat-pwa" {
                run_options.chat_pwa = true;
            }

            if a == "--nonstream-json-keepalive" {
                run_options.nonstream_json_keepalive = true;
            }

            if api_key.is_none() && a == "--api-key" || a == "-k" {
                if let Some(api_key_value) = args.next() {
                    api_key = Some(api_key_value);
                } else {
                    panic!("no value for \"-k\" (\"--api-key\") provided")
                }
            } else if a == "--api-key" || a == "-k" {
                panic!("you must not provide \"-k\" (\"--api-key\") more than once")
            }

            if override_host.is_none() && a == "--override-host-ip" || a == "-H" {
                if let Some(override_host_val) = args.next() {
                    override_host = match IpAddr::try_from(override_host_val.as_str()) {
                        Ok(addr) => Some(addr),
                        Err(_) => {
                            panic!("invalid value for \"-H\" (\"-override-host-ip\") provided")
                        }
                    };
                } else {
                    panic!("no value for \"-H\" (\"-override-host-ip\") provided")
                }
            } else if a == "--override-host-ip" || a == "-H" {
                panic!("you must not provide \"-H\" (\"-override-host-ip\") more than once")
            }

            if a == "--log-request-info" || a == "-l" {
                log_request_info = true;
            }

            if a == "--no-https" {
                no_https = true;
            }

            // `--rocm` / `--vulkan` are **gone** (A2b, design §7): a profile names its binary, and the
            // path is what says which build it is. A launcher that still passes one is answered with
            // a warning below, not silently accepted.
            if a == "--rocm" || a == "--vulkan" {
                warn!(
                    "'{a}' is no longer a flag - each profile's backend.config.executable decides the binary (design §7)"
                );
            }
        }
        // A3: the root, last, so that CLI > env > OS default holds; a relative root resolves
        // against the executable's directory, never the cwd. An explicit location (flag *or* env)
        // keeps its own directory and only the reported root moves.
        let explicit_location =
            kv_location_cli || std::env::var(KV_CACHE_PERSISTENCE_LOCATION_ENV).is_ok();
        let root = kv_root_cli.as_deref().and_then(|raw| {
            let resolved = resolve_against_exe(raw);
            match &resolved {
                Some(path) => info!("--kv-cache-root '{raw}' -> cache root '{}'", path.display()),
                None => warn!(
                    "--kv-cache-root '{raw}' could not be resolved - the env/OS cache root stays in force"
                ),
            }
            resolved
        });
        kv_cache = kv_cache.with_cache_root(root, explicit_location);
        let port = match port {
            Some(p) => p,
            None if no_https => 8080,
            None => 8443,
        };
        let host = override_host.unwrap_or(IpAddr::V4(Ipv4Addr::from([0, 0, 0, 0])));
        // the memory guard's headroom, parsed above (RunOptions is the carrier to create_app)
        run_options.memfree_reserve_gib = memfree_reserve_gib;
        (
            host,
            port,
            !no_https,
            api_key,
            log_request_info,
            backend_config,
            run_options,
            kv_cache,
        )
    };

    // Reaping and the port wait run **before** the KV store is opened (review F2, D33): the
    // sweep below must not run while a backend is alive, and an orphan from a signal-killed
    // previous run is the only backend that can be alive at this point — its gateway's `flock`
    // died with that process, so this instance legitimately owns the lock while the old child
    // may still be writing to it.
    let backend_ports = [backend_config.llm_port, backend_config.embeddings_port];
    let reaped = reap_orphaned_backends(&backend_ports);
    if reaped > 0 {
        info!("reaped {reaped} orphaned backend process(es) from a previous run");
        if !wait_for_free_ports(
            "localhost",
            &backend_ports,
            std::time::Duration::from_secs(15),
        ) {
            warn!("backend ports are still in use after reaping - start may fail");
        }
    }

    // Phase 2.2: create the cache directory, take `.lock` and measure the filesystem. An unusable
    // directory warns and disables persistence for this run; it never stops the gateway, because
    // serving a model does not depend on the cache.
    //
    // `kv_store` must stay alive until the server shuts down: dropping it releases the flock, and
    // a second gateway would then start writing to the same directory. It is therefore not
    // moved into `create_app` — only its canonical directory path is (as `slot_save_path`).
    let kv_store = KvCacheStoreStatus::open(kv_cache.persistence_location.as_deref());
    log_kv_cache_store(&kv_store);
    // Phase 2.3: the §12 sweep of the directory we now hold — after the store report and before
    // the policy line (design §11), and above all before any controller exists, so no backend of
    // this run can be running while files are deleted. The build identity is asked of the
    // binary once and shared: the sweep's `llama_build` rule and the manifest's field (3.3a).
    let llama_builds = kv_store
        .store()
        .map(|_| catalogue_build_identities(&backend_config.llm_execdir))
        .unwrap_or_default();
    if let Some(store) = kv_store.store() {
        run_kv_cache_sweep(store, &kv_cache, &llama_builds);
    }
    log_kv_cache_policy(&kv_cache, &kv_store);

    // Phase 2.4: the spawned LLM backend gets the store's canonical directory as
    // `--slot-save-path` (the embeddings backend gets none). `None` when persistence is off
    // for this run — no directory, no flag. The orphan reaping above the store open is what
    // makes the sweep below safe (D33).
    // parsed above; the guard only consults it for profiles that declare `runtime.memory-gib`

    let kv_startup = KvCacheStartup {
        slot_save_path: kv_store.store().and_then(|store| {
            match store.dir().to_str() {
                Some(dir) => Some(dir.to_owned()),
                None => {
                    warn!(
                        "KV-cache store directory '{}' is not valid UTF-8 - the LLM backend gets no --slot-save-path",
                        store.dir().display()
                    );
                    None
                }
            }
        }),
        llama_builds,
        store: kv_store.store().cloned(),
        state_dir: kv_store.store().and(kv_cache.cache_root.clone()),
        config: kv_cache,
    };

    let (app, config) = create_app(
        provided_api_key,
        host == IpAddr::V4(Ipv4Addr::from([127, 0, 0, 1])),
        provided_log_request_info,
        backend_config,
        run_options,
        kv_startup,
    )
    .await;
    let addr = SocketAddr::from((host, port));
    let app_service = app.into_make_service();

    let tls_config = if tls {
        rustls::crypto::ring::default_provider()
            .install_default()
            .expect("Failed to install rustls crypto provider");

        // configure certificate and private key used by https
        let config = RustlsConfig::from_pem_file(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join(format!("letsencrypt/{SERVER_DOMAIN}"))
                .join("fullchain.pem"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join(format!("letsencrypt/{SERVER_DOMAIN}"))
                .join("privkey.pem"),
        )
        .await
        .unwrap();
        Some(config)
    } else {
        None
    };

    info!("server started on {addr}");

    // 4.1 (design §14): SIGTERM/SIGINT save the current profile and stop both
    // backends **before** the process exits — a manual kill must not silently
    // drop the current context. The hook runs on the tokio runtime (the save is
    // async); `kill -9` leaves no time for a save and is documented, not fixed.
    // The server drains in-flight requests only after the save and the stops
    // have completed.
    let server_handle = axum_server::Handle::new();
    {
        let config = config.clone();
        let handle = server_handle.clone();
        tokio::spawn(async move {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .expect("install the SIGTERM handler");
            let signal = tokio::select! {
                _ = tokio::signal::ctrl_c() => "SIGINT",
                _ = sigterm.recv() => "SIGTERM",
            };
            info!("{signal} received - saving the current profile and stopping the backends");
            save_and_stop_backends(&config).await;
            // `None` = indefinite grace period: the in-flight requests finish,
            // then `serve` returns and the process exits
            handle.graceful_shutdown(None);
        });
    }

    let listener = std::net::TcpListener::bind(addr)
        .unwrap_or_else(|error| panic!("error binding {addr}: {error}"));
    listener
        .set_nonblocking(true)
        .unwrap_or_else(|error| panic!("error setting listener non-blocking: {error}"));
    configure_listener_keepalive(&listener)
        .unwrap_or_else(|error| panic!("error configuring TCP keepalive on {addr}: {error}"));

    if let Some(tls_config) = tls_config {
        axum_server::from_tcp_rustls(listener, tls_config)
            .unwrap_or_else(|error| panic!("error serving via tls on {addr}: {error}"))
            .handle(server_handle)
            .serve(app_service)
            .await
            .unwrap_or_else(|_| panic!("error serving via tls on {addr}"));
    } else {
        axum_server::from_tcp(listener)
            .unwrap_or_else(|error| panic!("error serving without tls on {addr}: {error}"))
            .handle(server_handle)
            .serve(app_service)
            .await
            .unwrap_or_else(|_| panic!("error serving without tls on {addr}"));
    }

    info!("server shutdown");
}

#[cfg(test)]
/// `cargo test -p gw-server --bin gw-server` — these do NOT run under `--lib`.
mod kv_flag_tests {
    use super::*;

    fn exe_dir() -> PathBuf {
        std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    /// An injected environment for the pure resolver: `Some("")` is a var that *is* set but
    /// empty, which the resolver must treat like unset.
    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    }

    #[test]
    fn a_location_of_none_disables_and_an_absolute_path_is_taken_verbatim() {
        assert_eq!(resolve_kv_cache_location(KV_CACHE_DISABLED_VALUE), None);
        assert_eq!(
            resolve_kv_cache_location("/data0/inference/kv_caches"),
            Some(PathBuf::from("/data0/inference/kv_caches"))
        );
        // 'NONE' is a directory name, not the switch — the flag is exact-match on purpose
        assert_eq!(
            resolve_kv_cache_location("NONE"),
            Some(exe_dir().join("NONE"))
        );
    }

    #[test]
    fn a_relative_location_resolves_against_the_executable_directory_not_the_cwd() {
        assert_eq!(resolve_kv_cache_location("kv"), Some(exe_dir().join("kv")));
        // A3: the default is no longer next to the executable — it is the user's cache root's
        // `llama-cpp` subdirectory. A3 moved it for the reasons the old doc note gave (a
        // `target/release` default is deleted by `cargo clean` and shared by a probe instance).
        let root = temp_kv("root-derivation");
        let config = KvCacheConfig::default().with_cache_root(Some(root.clone()), false);
        assert_eq!(config.cache_root, Some(root.clone()));
        assert_eq!(
            config.persistence_location,
            Some(root.join(KV_CACHE_ENGINE_SUBDIR))
        );
    }

    /// A3: the pure per-OS resolver, all three conventions on one box.
    #[test]
    fn the_cache_root_follows_the_operating_systems_convention() {
        // XDG wins everywhere, and takes the app directory
        assert_eq!(
            cache_root_from(&env_of(&[("XDG_CACHE_HOME", "/a")]), CacheRootOs::Linux),
            Some(PathBuf::from("/a/mai-server"))
        );
        // Linux: $XDG_CACHE_HOME/mai-server -> ~/.cache/mai-server
        assert_eq!(
            cache_root_from(&env_of(&[("HOME", "/home/u")]), CacheRootOs::Linux),
            Some(PathBuf::from("/home/u/.cache/mai-server"))
        );
        // macOS: ~/Library/Caches/mai-server
        assert_eq!(
            cache_root_from(&env_of(&[("HOME", "/Users/u")]), CacheRootOs::MacOs),
            Some(PathBuf::from("/Users/u/Library/Caches/mai-server"))
        );
        // Windows: %LOCALAPPDATA%\mai-server\cache
        assert_eq!(
            cache_root_from(
                &env_of(&[("LOCALAPPDATA", "C:\\Users\\u\\AppData\\Local")]),
                CacheRootOs::Windows
            ),
            Some(
                PathBuf::from("C:\\Users\\u\\AppData\\Local")
                    .join("mai-server")
                    .join("cache")
            )
        );
        // an empty value is unset (an empty $HOME must never produce a `/`-relative cache)
        assert_eq!(
            cache_root_from(
                &env_of(&[("XDG_CACHE_HOME", ""), ("HOME", "/home/u")]),
                CacheRootOs::Linux
            ),
            Some(PathBuf::from("/home/u/.cache/mai-server")),
            "the empty XDG var must fall through to HOME"
        );
        assert_eq!(
            cache_root_from(
                &env_of(&[("XDG_CACHE_HOME", ""), ("HOME", "  ")]),
                CacheRootOs::Linux
            ),
            None
        );
        // nothing to derive from: a container without HOME (design §9b-5) — persistence then
        // stays off for the run instead of landing somewhere the operator cannot find
        assert_eq!(cache_root_from(&env_of(&[]), CacheRootOs::Linux), None);
        assert_eq!(cache_root_from(&env_of(&[]), CacheRootOs::MacOs), None);
        assert_eq!(cache_root_from(&env_of(&[]), CacheRootOs::Windows), None);
    }

    /// A3: `--kv-cache-root` supplies the *root*; the store directory is the engine's subdirectory
    /// of it. An explicit location names the directory itself and wins, whatever the flag order.
    #[test]
    fn the_root_supplies_the_store_directory_unless_a_location_is_explicit() {
        let root = temp_kv("cli-root");
        let derived = KvCacheConfig {
            cache_root: Some(PathBuf::from("/env/root")),
            persistence_location: Some(PathBuf::from("/env/root").join(KV_CACHE_ENGINE_SUBDIR)),
            ..policy(None)
        }
        .with_cache_root(Some(root.clone()), false);
        assert_eq!(derived.cache_root, Some(root.clone()));
        assert_eq!(
            derived.persistence_location,
            Some(root.join(KV_CACHE_ENGINE_SUBDIR))
        );

        // explicit: the root is reported, the directory is untouched
        let explicit = KvCacheConfig {
            cache_root: Some(PathBuf::from("/env/root")),
            persistence_location: Some(PathBuf::from("/explicit/dir")),
            ..policy(None)
        }
        .with_cache_root(Some(root.clone()), true);
        assert_eq!(explicit.cache_root, Some(root));
        assert_eq!(
            explicit.persistence_location,
            Some(PathBuf::from("/explicit/dir"))
        );

        // `none` (an explicit `None` location) stays off even with a root
        let disabled = KvCacheConfig {
            cache_root: Some(PathBuf::from("/env/root")),
            persistence_location: None,
            ..policy(None)
        }
        .with_cache_root(Some(PathBuf::from("/cli/root")), true);
        assert_eq!(disabled.persistence_location, None);
    }

    /// A3: the root line is printed on **every** start (design §4), enabled or not, and it spells
    /// out the cap and the age bound next to it.
    #[test]
    fn the_cache_root_line_appears_in_both_states() {
        let root = temp_kv("root-line");
        let config = KvCacheConfig {
            cache_root: Some(root.clone()),
            ..policy(Some(root.join(KV_CACHE_ENGINE_SUBDIR)))
        };
        let store = KvCacheStoreStatus::open(config.persistence_location.as_deref());
        let dir = store
            .store()
            .expect("a fresh temp path is usable")
            .dir()
            .to_path_buf();
        let on = cache_root_summary(&config, &store);
        assert_eq!(
            on,
            format!(
                "using cache_root '{}' (kv persistence: on, 64 GiB, 6 days)",
                root.display()
            )
        );
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);

        // `none` / no lock: the line still appears, and it says off
        let off = cache_root_summary(
            &KvCacheConfig {
                cache_root: Some(root.clone()),
                ..policy(None)
            },
            &KvCacheStoreStatus::NotConfigured,
        );
        assert_eq!(
            off,
            format!(
                "using cache_root '{}' (kv persistence: off, 64 GiB, 6 days)",
                root.display()
            )
        );

        // a configured-but-refused directory is `off` too (the store line carries the reason)
        let refused = cache_root_summary(
            &config,
            &KvCacheStoreStatus::Unavailable {
                location: root.clone(),
                reason: "another process holds the lock".to_string(),
            },
        );
        assert!(refused.contains("kv persistence: off"), "{refused}");

        // and without any derivable root the line says so instead of printing nothing
        let noroot = cache_root_summary(&policy(None), &KvCacheStoreStatus::NotConfigured);
        assert!(
            noroot.starts_with("using cache_root none (no XDG_CACHE_HOME, HOME or LOCALAPPDATA"),
            "{noroot}"
        );
        assert!(noroot.contains("kv persistence: off"), "{noroot}");
    }

    #[test]
    fn numeric_flag_values_are_parsed() {
        assert_eq!(cli_number::<u64>("--kv-cache-max-gb", "64"), 64);
        assert_eq!(cli_number::<usize>("--kv-cache-min-tokens", "2048"), 2048);
        assert_eq!(cli_number::<usize>("--kv-cache-profiles", "0"), 0);
    }

    #[test]
    #[should_panic(expected = "invalid value for \"--kv-cache-max-gb\": 64GiB")]
    fn a_non_numeric_flag_value_is_a_startup_error() {
        cli_number::<u64>("--kv-cache-max-gb", "64GiB");
    }

    #[test]
    fn the_build_identity_is_parsed_from_the_real_version_output() {
        // measured, build-rocm/bin/llama-server b11829: stderr line 1 of `--version`
        let real = "version: 0.7.0-dev (build 11829, commit 184f65360)\nbuilt with GNU 13.3.0 for Linux x86_64\n";
        assert_eq!(
            parse_build_identity_text(real).as_deref(),
            Some("b11829-184f65360"),
            "the manifest's llama_build form is llama.cpp's own llama_build_info()"
        );
        // the stale `build/` binary on this machine - a different identity from the same tree
        assert_eq!(
            parse_build_identity_text("version: 0.7.0-dev (build 10087, commit 1f66c3ce1)\n")
                .as_deref(),
            Some("b10087-1f66c3ce1")
        );
        // nothing parseable, nothing claimed
        for noise in [
            "",
            "build\n",
            "build , commit \n",
            "some help text mentioning build and commit words\n",
            "error: no such option\n",
        ] {
            assert_eq!(parse_build_identity_text(noise), None, "'{noise}'");
        }
    }

    fn policy(location: Option<PathBuf>) -> KvCacheConfig {
        KvCacheConfig {
            cache_root: None,
            persistence_location: location,
            max_gb: 64,
            max_age_days: 6,
            min_tokens: 2048,
        }
    }

    /// A uniquely named path under `$TMPDIR`, deliberately not created.
    fn temp_kv(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after 1970")
            .as_nanos();
        std::env::temp_dir().join(format!("gw-kv-policy-{tag}-{unique}"))
    }

    /// Everything after `location=` in the startup line, for the cases whose path is generated.
    fn policy_after_location(line: &str) -> String {
        line.split_once(", budget=")
            .map(|(_, rest)| format!("budget={rest}"))
            .unwrap_or_else(|| panic!("the startup line lost its budget field: {line}"))
    }

    #[test]
    fn the_startup_line_reports_the_whole_effective_policy() {
        let location = temp_kv("full-policy");
        let store = KvCacheStoreStatus::open(Some(&location));
        let dir = store
            .store()
            .expect("a fresh temp path is usable")
            .dir()
            .to_path_buf();
        let line = kv_cache_policy_summary(&policy(Some(location)), &store);
        println!("{line}");
        assert!(
            line.starts_with(&format!("kv-cache policy: location='{}', ", dir.display())),
            "{line}"
        );
        let budget = policy_after_location(&line);
        assert!(budget.starts_with("budget=64 GiB / effective "), "{budget}");
        assert!(budget.contains(" GiB available, "), "{budget}");
        assert!(budget.contains(" GiB reserve)"), "{budget}");
        assert!(
            budget.contains(
                ", max-age=6 days (from last use), min-tokens=2048, slots=10 table entries (fixed), \
                 routed: slot-1, slot-2, slot-3, slot-4, slot-5, slot-6, slot-7, slot-8, slot-9"
            ),
            "{budget}"
        );
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_startup_line_shows_the_canonical_directory_rather_than_the_string_typed() {
        let location = temp_kv("canonical").join("./deeper/../deeper");
        let store = KvCacheStoreStatus::open(Some(&location));
        let dir = store
            .store()
            .expect("a fresh temp path is usable")
            .dir()
            .to_path_buf();
        let line = kv_cache_policy_summary(&policy(Some(location.clone())), &store);
        println!("{line}");
        assert!(
            location.display().to_string().contains("./"),
            "{location:?}"
        );
        assert!(
            !line.contains("./"),
            "the typed path must not survive: {line}"
        );
        assert!(line.contains(&dir.display().to_string()), "{line}");
        drop(store);
        let _ = std::fs::remove_dir_all(dir.parent().and_then(|p| p.parent()).unwrap_or(&dir));
    }

    #[test]
    fn the_startup_line_says_disabled_without_a_location() {
        // `none` / no location: no directory, no lock, no filesystem - and the line says so in full
        let line = kv_cache_policy_summary(&policy(None), &KvCacheStoreStatus::NotConfigured);
        assert_eq!(
            line,
            "kv-cache policy: location=disabled, budget=64 GiB, max-age=6 days (from last use), \
             min-tokens=2048, slots=10 table entries (fixed), routed: slot-1, slot-2, slot-3, \
             slot-4, slot-5, slot-6, slot-7, slot-8, slot-9"
        );
    }

    /// The slot table is fixed at ten and all of it routes, so the line has no count to clamp and no
    /// `--kv-cache-profiles` to mention (operator decision 2026-11-19).
    #[test]
    fn the_startup_line_reports_the_fixed_slot_table() {
        let line = kv_cache_policy_summary(&policy(None), &KvCacheStoreStatus::NotConfigured);
        assert!(line.contains("slots=10 table entries (fixed)"), "{line}");
        for n in 1..=9 {
            assert!(
                line.contains(&format!("slot-{n}")),
                "slot-{n} must be routed: {line}"
            );
        }
        // slot 0 is the chat slot: named never (D43)
        assert!(!line.contains("routed: default"), "{line}");
        assert!(!line.contains("clamped"), "{line}");
        assert!(!line.contains("--kv-cache-profiles"), "{line}");
    }

    #[test]
    fn a_refused_directory_is_named_and_marked_off_for_this_run() {
        // a parent that is a regular file can never become a directory - that is how this test gets
        // an `Unavailable` store without starting a second gateway
        let blocker = temp_kv("refused-parent");
        std::fs::write(&blocker, b"x").unwrap();
        let location = blocker.join("kv-store");
        let store = KvCacheStoreStatus::open(Some(&location));
        assert!(store.store().is_none(), "{store:?}");
        let line = kv_cache_policy_summary(&policy(Some(location.clone())), &store);
        println!("{line}");
        assert!(
            line.contains(&format!(
                "location='{}' - off for this run",
                location.display()
            )),
            "{line}"
        );
        // no filesystem was measured, so no fs-bound budget may be claimed
        assert!(line.contains("budget=64 GiB,"), "{line}");
        assert!(!line.contains("effective"), "{line}");
        let _ = std::fs::remove_file(&blocker);
    }

    #[test]
    fn no_location_produces_no_store_report_and_no_budget_note() {
        let store = KvCacheStoreStatus::open(None);
        assert!(store.report_line().is_none());
        assert!(store.warnings().is_empty());
        assert!(store.budget_note(64).is_none());
    }
}

#[cfg(test)]
/// `cargo test -p gw-server --bin gw-server` — these do NOT run under `--lib`.
mod shutdown_hook_tests {
    use super::save_and_stop_backends;
    use async_trait::async_trait;
    use gw_server::domain::ports::{
        ActivationError, ModelManagerServiceInPort, ModelsServiceInPort,
        OpenAiRequestForwardPServiceInPort, RequestCancel, StableDiffusionServiceInPort,
    };
    use gw_server::domain::slot::Slot;
    use gw_server::model::ApplicationConfig;
    use inference_backends::{LlamaCppProcessState, LlamaCppRequestDefaults, LlamaCppRunConfig};
    use staticmodelconfig::ModelList;
    use std::sync::{Arc, Mutex};

    /// The call order the hook must produce — `save`, then the LLM stop, then the
    /// embeddings stop (design §14; the 3.5 `/stop` order, reused on the signal path).
    #[derive(Default)]
    struct Recorder(Mutex<Vec<&'static str>>);

    impl Recorder {
        fn record(&self, what: &'static str) {
            self.0.lock().unwrap().push(what);
        }
        fn take(&self) -> Vec<&'static str> {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }

    /// A `ModelsServiceInPort` whose only observable behaviour is `save_current_before_stop`
    /// (the 3.5 method the hook calls); `saving` false simulates its no-op branches
    /// (slot stopped, persistence off, …).
    struct RecordingModelsService {
        recorder: Arc<Recorder>,
        saving: bool,
    }

    #[async_trait]
    impl ModelsServiceInPort for RecordingModelsService {
        async fn ensure_any_languagemodel_is_served(
            &self,
            _profile: Slot,
            _default_model_alias: &str,
            _cancel: &Arc<dyn RequestCancel>,
        ) -> Result<(), ActivationError> {
            unimplemented!()
        }
        async fn ensure_requested_languagemodel_is_served(
            &self,
            _profile: Slot,
            _requested_model_variant: &str,
            _cancel: &Arc<dyn RequestCancel>,
        ) -> Result<(), ActivationError> {
            unimplemented!()
        }
        async fn ensure_chat_model_is_served(
            &self,
            command_alias: Option<String>,
            _cancel: &Arc<dyn RequestCancel>,
        ) -> Result<String, ActivationError> {
            let alias = command_alias.unwrap_or_else(|| self.get_default_languagemodel_alias());
            self.recorder.record("ensure-chat-model");
            Ok(alias)
        }

        async fn ensure_api_model_is_served(
            &self,
            _profile: Slot,
            _alias: &str,
            _cancel: &Arc<dyn RequestCancel>,
        ) -> Result<(), ActivationError> {
            self.recorder.record("ensure-api-model");
            Ok(())
        }

        async fn current_chat_model(&self) -> String {
            self.get_default_languagemodel_alias()
        }

        fn is_kv_persistence_enabled(&self) -> bool {
            false
        }

        async fn borrow_pool_for_render(
            &self,
        ) -> Result<gw_server::domain::ports::PoolBorrow, ActivationError> {
            unimplemented!()
        }

        async fn ensure_requested_embeddingmodel_is_served(
            &self,
            _requested_model_variant: &str,
            _cancel: &Arc<dyn RequestCancel>,
        ) -> Result<(), ActivationError> {
            unimplemented!()
        }
        async fn save_current_before_stop(&self) {
            if self.saving {
                self.recorder.record("save");
            }
        }
        fn get_models(&self) -> Arc<ModelList> {
            unimplemented!()
        }
        fn get_model_names(&self) -> String {
            unimplemented!()
        }
        fn get_default_languagemodel_alias(&self) -> String {
            unimplemented!()
        }
        fn get_default_embeddingmodel_alias(&self) -> String {
            unimplemented!()
        }
        async fn get_running_languagemodel_alias(&self) -> Option<String> {
            unimplemented!()
        }
        async fn get_request_defaults(
            &self,
            _requested_model: &str,
        ) -> Option<LlamaCppRequestDefaults> {
            unimplemented!()
        }
    }

    struct RecordingModelManager {
        recorder: Arc<Recorder>,
        tag: &'static str,
    }

    #[async_trait]
    impl ModelManagerServiceInPort for RecordingModelManager {
        async fn get_llamacpp_state(&self) -> LlamaCppProcessState {
            unimplemented!()
        }
        async fn stop_llamacpp_process(&self) {
            self.recorder.record(self.tag);
        }
        async fn start_llamacpp_process(
            &self,
            _llamacpp_run_config: LlamaCppRunConfig,
        ) -> LlamaCppProcessState {
            unimplemented!()
        }
    }

    struct TestConfig {
        models: Arc<dyn ModelsServiceInPort>,
        llm: Arc<dyn ModelManagerServiceInPort>,
        embeddings: Arc<dyn ModelManagerServiceInPort>,
    }

    impl ApplicationConfig for TestConfig {
        fn openai_chat_completions_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
            unimplemented!()
        }
        fn openai_embeddings_service(&self) -> Arc<dyn OpenAiRequestForwardPServiceInPort> {
            unimplemented!()
        }
        fn languagemodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
            self.llm.clone()
        }
        fn embeddingmodelmanager_service(&self) -> Arc<dyn ModelManagerServiceInPort> {
            self.embeddings.clone()
        }
        fn models_service(&self) -> Arc<dyn ModelsServiceInPort> {
            self.models.clone()
        }
        fn stable_diffusion_service(&self) -> Arc<dyn StableDiffusionServiceInPort> {
            unimplemented!()
        }
    }

    fn config_with(recorder: Arc<Recorder>, saving: bool) -> Arc<dyn ApplicationConfig> {
        Arc::new(TestConfig {
            models: Arc::new(RecordingModelsService {
                recorder: recorder.clone(),
                saving,
            }),
            llm: Arc::new(RecordingModelManager {
                recorder: recorder.clone(),
                tag: "stop-llm",
            }),
            embeddings: Arc::new(RecordingModelManager {
                recorder: recorder.clone(),
                tag: "stop-embeddings",
            }),
        })
    }

    #[tokio::test]
    async fn the_shutdown_hook_saves_before_stopping_both_backends() {
        let recorder = Arc::new(Recorder::default());
        let config = config_with(recorder.clone(), true);

        save_and_stop_backends(&config).await;

        // design §14: the save precedes the stops, and **both** backends are stopped,
        // so the exit does not orphan them (D21)
        assert_eq!(recorder.take(), vec!["save", "stop-llm", "stop-embeddings"]);
    }

    #[tokio::test]
    async fn a_no_op_save_still_stops_both_backends() {
        // the signal that follows a `/stop` (3.5): the slot is already stopped, so
        // `save_current_before_stop` takes its no-op branch — the hook must still
        // pass both stops (they are idempotent downstream)
        let recorder = Arc::new(Recorder::default());
        let config = config_with(recorder.clone(), false);

        save_and_stop_backends(&config).await;

        assert_eq!(recorder.take(), vec!["stop-llm", "stop-embeddings"]);
    }
}

#[cfg(test)]
mod tcp_keepalive_tests {
    use super::configure_listener_keepalive;
    use std::time::Duration;

    #[tokio::test]
    async fn listener_keepalive_is_inherited_by_accepted_connections() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        configure_listener_keepalive(&listener).unwrap();
        let addr = listener.local_addr().unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();

        let client =
            tokio::spawn(async move { tokio::net::TcpStream::connect(addr).await.unwrap() });
        let (stream, _) = listener.accept().await.unwrap();
        let _client = client.await.unwrap();

        let socket = socket2::SockRef::from(&stream);
        assert!(socket.keepalive().unwrap());
        assert_eq!(
            socket.tcp_keepalive_time().unwrap(),
            Duration::from_secs(10)
        );
        assert_eq!(
            socket.tcp_keepalive_interval().unwrap(),
            Duration::from_secs(10)
        );
    }
}
