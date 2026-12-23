//! The **store**: the directory blobs will live in, the lock that keeps a second gateway out of
//! it, the report of the filesystem underneath it, and the startup **sweep** that deletes
//! everything under that lock which could not be restored (§12). Moved here from `gw-server` by
//! step B1 — the engine owns its own layout (design note §4).
//!
//! Phase **2.2 + 2.3** of `docs/kv-cache-profiles.md`. 2.2: one directory created, one `flock`
//! held, one `statfs` reported. 2.3: [`KvCacheStore::sweep`] applies the §12 rule table to every
//! `*.slot` / `*.manifest.json` pair in the directory — missing / unparseable / unknown-format
//! manifests, foreign llama.cpp builds, changed or missing model files, self-inconsistent
//! manifests, and entries idle past `--kv-cache-max-age-days` — always **before the first
//! spawn**, which the ordering in `main` guarantees (the store is opened before any controller
//! exists, and its lock is what makes deleting safe). It still never *writes* a blob:
//! `--slot-save-path` is passed to the spawned LLM backend as of 2.4; saving and restoring
//! arrive in phase 3.
//!
//! # Why the lock exists (design D27)
//!
//! Two gateways writing the same `(profile, config)` blob corrupt it, and llama.cpp will happily
//! restore half a file: upstream validates a magic and a version and its `GGML_ASSERT` is compiled
//! out in Release builds. So the cache directory declares a single owner for the lifetime of a
//! process: `.lock`, `flock(LOCK_EX | LOCK_NB)`, held as long as the [`KvCacheStore`] lives and
//! released by dropping it. A second instance **warns and continues without persistence** — the
//! gateway's job (serve a model) does not depend on the cache, so an unusable cache directory may
//! never stop it from starting.
//!
//! # Why the filesystem is reported
//!
//! A blob is 1-16 GiB. Whether it survives a reboot (tmpfs / ramfs / overlay), and whether the
//! budget fits at all, are properties of the mount, not of the flags — so they are measured,
//! printed, and warned about once at startup instead of being discovered by a failed save at 3 am.

use super::manifest::{
    KV_CACHE_MANIFEST_FORMAT, KV_CACHE_MANIFEST_SUFFIX, KV_CACHE_SLOT_EXTENSION, KvCacheManifest,
    config_key_of, kv_cache_config_key, manifest_file_name, parse_slot_file_name,
};
use crate::LlamaCppConfigArgs;
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    ffi::{CString, OsStr, OsString},
    fmt,
    fs::{self, File, OpenOptions},
    io,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
        io::AsRawFd,
    },
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// Name of the instance lock inside the cache directory. A dot-file on purpose: the sweep walks
/// `*.slot` / `*.manifest.json` and must never consider the lock a blob or a sidecar.
pub const KV_CACHE_LOCK_FILE_NAME: &str = ".lock";

const GIB: u64 = 1024 * 1024 * 1024;
/// Floor of the headroom that stays free below the budget (design §10: *10 GiB or 2 % of the
/// filesystem, whichever is larger*).
const RESERVE_FLOOR_BYTES: u64 = 10 * GIB;
/// The other half of the reserve rule.
const RESERVE_FRACTION_PERCENT: u64 = 2;

// ---------------------------------------------------------------------------
// filesystem types
// ---------------------------------------------------------------------------
//
// The constants are the `*_SUPER_MAGIC` values of the **installed** `/usr/include/linux/magic.h`
// (this machine: Linux 7.0.0-38-generic headers, which agree with upstream `master`). A value that
// header does not define is not guessed at: it is printed as raw hex.

const MAGIC_TMPFS: u64 = 0x0102_1994;
const MAGIC_RAMFS: u64 = 0x8584_58F6;
const MAGIC_OVERLAYFS: u64 = 0x794C_7630;
const MAGIC_EXT: u64 = 0x0000_EF53;
const MAGIC_BTRFS: u64 = 0x9123_683E;
const MAGIC_XFS: u64 = 0x5846_5342;
const MAGIC_F2FS: u64 = 0xF2F5_2010;
const MAGIC_SQUASHFS: u64 = 0x7371_7368;
const MAGIC_EROFS: u64 = 0xE0F5_E1E2;
const MAGIC_FUSE: u64 = 0x6573_5546;
const MAGIC_NFS: u64 = 0x0000_6969;
const MAGIC_CIFS: u64 = 0xFF53_4D42;
const MAGIC_SMB2: u64 = 0xFE53_4D42;
const MAGIC_MSDOS: u64 = 0x0000_4D44;
const MAGIC_EXFAT: u64 = 0x2011_BAB0;

/// Human name for a `statfs` `f_type`, `None` when this table does not know it.
pub fn fs_magic_name(magic: u64) -> Option<&'static str> {
    match magic {
        MAGIC_TMPFS => Some("tmpfs"),
        MAGIC_RAMFS => Some("ramfs"),
        MAGIC_OVERLAYFS => Some("overlayfs"),
        MAGIC_EXT => Some("ext2/3/4"),
        MAGIC_BTRFS => Some("btrfs"),
        MAGIC_XFS => Some("xfs"),
        MAGIC_F2FS => Some("f2fs"),
        MAGIC_SQUASHFS => Some("squashfs"),
        MAGIC_EROFS => Some("erofs"),
        MAGIC_FUSE => Some("fuse"),
        MAGIC_NFS => Some("nfs"),
        MAGIC_CIFS => Some("cifs"),
        MAGIC_SMB2 => Some("smb2"),
        MAGIC_MSDOS => Some("msdos/vfat"),
        MAGIC_EXFAT => Some("exfat"),
        _ => None,
    }
}

/// Would a blob written here be gone after a reboot? tmpfs and ramfs are RAM; overlay is the
/// container/ephemeral-layer case the design names explicitly. Everything unknown is treated as
/// persistent (no warning) — a false alarm on a network mount would be worse than silence.
pub fn fs_magic_is_ephemeral(magic: u64) -> bool {
    matches!(magic, MAGIC_TMPFS | MAGIC_RAMFS | MAGIC_OVERLAYFS)
}

// ---------------------------------------------------------------------------
// statfs
// ---------------------------------------------------------------------------

/// What the filesystem under the cache directory can offer. Sizes are in bytes, from `statfs(2)`
/// (`f_blocks`/`f_bavail` × `f_frsize`, falling back to `f_bsize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsReport {
    /// raw `f_type`
    pub magic: u64,
    /// filesystem capacity (`f_blocks`)
    pub total_bytes: u64,
    /// free space **for an unprivileged writer** (`f_bavail`) — root's reserved blocks count as
    /// neither free nor spare, which is why the usage percentage can look high on a full disk
    pub available_bytes: u64,
}

impl FsReport {
    /// `f_type` as a name, or `unknown(0x…)` when this build does not know the magic.
    pub fn fs_type_name(&self) -> String {
        match fs_magic_name(self.magic) {
            Some(name) => name.to_string(),
            None => format!("unknown(0x{:08x})", self.magic),
        }
    }

    pub fn is_ephemeral(&self) -> bool {
        fs_magic_is_ephemeral(self.magic)
    }

    /// Percentage of `total_bytes` that is not in `available_bytes` — see the field comment for
    /// what that means (reserved blocks count as used).
    pub fn used_percent(&self) -> u8 {
        if self.total_bytes == 0 {
            return 0;
        }
        let free = self.available_bytes.min(self.total_bytes);
        (((self.total_bytes - free) * 100) / self.total_bytes) as u8
    }

    /// Headroom that must stay below the blob budget: 10 GiB or 2 % of the filesystem, whichever
    /// is larger (design §10).
    pub fn reserve_bytes(&self) -> u64 {
        let fraction = self.total_bytes / 100 * RESERVE_FRACTION_PERCENT;
        RESERVE_FLOOR_BYTES.max(fraction)
    }

    /// What the cache may actually consume: available space minus the reserve, never negative.
    pub fn available_for_cache_bytes(&self) -> u64 {
        self.available_bytes.saturating_sub(self.reserve_bytes())
    }

    /// `min(--kv-cache-max-gb, what the filesystem leaves after the reserve)`, in whole GiB —
    /// rounding **down** so the budget never claims space that is not there.
    pub fn effective_budget_gib(&self, max_gb: u64) -> u64 {
        (self.available_for_cache_bytes() / GIB).min(max_gb)
    }

    /// The startup report for this filesystem, without the path (see
    /// [`KvCacheStoreStatus::report_line`], which prefixes it).
    pub fn summary(&self) -> String {
        format!(
            "{} (0x{:08x}), {:.1} GiB total, {:.1} GiB available, {}% used",
            self.fs_type_name(),
            self.magic,
            gib(self.total_bytes),
            gib(self.available_bytes),
            self.used_percent()
        )
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Sizes the way the sweep reports them: GiB above a GiB, MiB above a MiB, bytes below that
/// (a manifest is a few hundred bytes, a blob is 1-16 GiB — one unit fits neither).
fn format_bytes(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    if bytes >= GIB {
        format!("{:.1} GiB", gib(bytes))
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// `statfs(2)` on a path that must exist.
/// Measure the filesystem under `path` fresh (the 2.2 report, recomputed on demand — 3.4's
/// pre-save gate and eviction work against the numbers as of *now*, not as of startup).
pub fn statfs(path: &Path) -> io::Result<FsReport> {
    let c_path = CString::new(OsStr::new(path.as_os_str()).as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL byte"))?;
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stat) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let block_size = {
        let frsize = stat.f_frsize as u64;
        if frsize == 0 {
            stat.f_bsize as u64
        } else {
            frsize
        }
    };
    Ok(FsReport {
        magic: stat.f_type as u64,
        total_bytes: (stat.f_blocks as u64).saturating_mul(block_size),
        available_bytes: (stat.f_bavail as u64).saturating_mul(block_size),
    })
}

// ---------------------------------------------------------------------------
// the store
// ---------------------------------------------------------------------------

/// Why the configured cache directory could not be used for this run.
#[derive(Debug)]
pub enum StoreError {
    CreateDirectory {
        path: PathBuf,
        source: io::Error,
    },
    Canonicalize {
        path: PathBuf,
        source: io::Error,
    },
    /// `.lock` could not be created for a reason other than contention (read-only fs, …)
    LockCreate {
        path: PathBuf,
        source: io::Error,
    },
    /// `.lock` is held by another process — contention, not a fault
    LockHeld {
        path: PathBuf,
    },
    LockFlock {
        path: PathBuf,
        source: io::Error,
    },
    StatFs {
        path: PathBuf,
        source: io::Error,
    },
}

impl StoreError {
    /// True for the expected "a second gateway owns this directory" case, which is a warning about
    /// another instance rather than a broken setup.
    pub fn is_lock_contention(&self) -> bool {
        matches!(self, StoreError::LockHeld { .. })
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::CreateDirectory { path, source } => {
                write!(f, "cannot create '{}' ({source})", path.display())
            }
            StoreError::Canonicalize { path, source } => {
                write!(
                    f,
                    "cannot resolve '{}' to a canonical path ({source})",
                    path.display()
                )
            }
            StoreError::LockCreate { path, source } => {
                write!(
                    f,
                    "cannot create the lock file '{}' ({source})",
                    path.display()
                )
            }
            StoreError::LockHeld { path } => write!(
                f,
                "another process holds the instance lock '{}'",
                path.display()
            ),
            StoreError::LockFlock { path, source } => write!(
                f,
                "cannot lock the instance lock '{}' ({source})",
                path.display()
            ),
            StoreError::StatFs { path, source } => {
                write!(
                    f,
                    "cannot stat the filesystem of '{}' ({source})",
                    path.display()
                )
            }
        }
    }
}

impl Error for StoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            StoreError::CreateDirectory { source, .. }
            | StoreError::Canonicalize { source, .. }
            | StoreError::LockCreate { source, .. }
            | StoreError::LockFlock { source, .. }
            | StoreError::StatFs { source, .. } => Some(source),
            StoreError::LockHeld { .. } => None,
        }
    }
}

/// An open cache directory: it exists, this process holds `.lock` **for as long as the value
/// lives**, and its filesystem has been measured. Not `Clone` and no public way to release the
/// lock — dropping the value is the only release, so the owner cannot be lost by accident.
#[derive(Debug)]
pub struct KvCacheStore {
    dir: PathBuf,
    /// the `flock` is tied to this open file description; dropping it unlocks
    _instance_lock: File,
    fs: FsReport,
}

impl KvCacheStore {
    /// Create the directory if needed, take the lock, measure the filesystem, and canonicalise —
    /// in that order, because the lock file needs the directory and the report needs a real path.
    /// Every failure is an operator-readable [`StoreError`]; the caller decides what to do with it
    /// (nothing fatal — see this module's doc comment).
    pub fn open(location: &Path) -> Result<Self, StoreError> {
        fs::create_dir_all(location).map_err(|source| StoreError::CreateDirectory {
            path: location.to_path_buf(),
            source,
        })?;

        // Canonicalise after creating: a blob path handed to llama.cpp must not depend on the cwd
        // or on a symlink that later moves.
        let dir = fs::canonicalize(location).map_err(|source| StoreError::Canonicalize {
            path: location.to_path_buf(),
            source,
        })?;

        let lock_path = dir.join(KV_CACHE_LOCK_FILE_NAME);
        let instance_lock = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|source| StoreError::LockCreate {
                path: lock_path.clone(),
                source,
            })?;

        let rc = unsafe { libc::flock(instance_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let source = io::Error::last_os_error();
            // EWOULDBLOCK == EAGAIN: somebody else owns the directory. Anything else is a fault.
            return Err(if source.raw_os_error() == Some(libc::EWOULDBLOCK) {
                StoreError::LockHeld { path: lock_path }
            } else {
                StoreError::LockFlock {
                    path: lock_path,
                    source,
                }
            });
        }

        let fs = statfs(&dir).map_err(|source| StoreError::StatFs {
            path: dir.clone(),
            source,
        })?;

        Ok(Self {
            dir,
            _instance_lock: instance_lock,
            fs,
        })
    }

    /// The canonical directory path. From 2.4 this is what `--slot-save-path` is given.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn fs(&self) -> &FsReport {
        &self.fs
    }

    // -----------------------------------------------------------------------
    // the startup sweep (design §12)
    // -----------------------------------------------------------------------

    /// Apply the §12 rule table to every `*.slot` / `*.manifest.json` in the directory and delete
    /// what fails it. Safe to call only while this value is alive — the `flock` is what guarantees
    /// no other writer (gateway instance or llama.cpp child) can be racing these deletions, and
    /// `main` calls this before any controller exists, so no backend of this run can be running
    /// either ("never delete anything while a backend is running").
    ///
    /// The rules, in table order, first match wins per blob:
    ///
    /// 1. manifest missing, unreadable, unparseable, or `format` unknown → delete blob (+ sidecar)
    /// 2. `llama_build` ≠ current build → delete (never restorable across builds); skipped with a
    ///    note in the report when this run could not determine the current build — keeping a stale
    ///    blob beats deleting every blob the sweep cannot match
    /// 3. model file gone, or its size/mtime differ from the manifest → delete (weights moved)
    /// 4. `config_key` inconsistent — with the manifest's own fields, or with the file name →
    ///    delete (corrupt); a name that is not `<stem>__<key>.slot` is corrupt too, since
    ///    [`slot_file_name`](crate::domain::model::slot_file_name) is the only writer
    /// 5. `max(blob mtime, last_used_at)` older than the policy's max age → delete (unused)
    /// 6. manifest whose blob is gone (never existed, or was deleted above) → delete the manifest
    ///
    /// Deletions are ordered by file name; an I/O error that is not "file is gone" (an
    /// unremovable file, a directory that cannot be read) aborts the sweep with the error — the
    /// next start simply sweeps again, deletion is idempotent.
    pub fn sweep(&self, policy: &SweepPolicy<'_>) -> io::Result<SweepReport> {
        let mut blobs: Vec<PathBuf> = Vec::new();
        let mut manifests: BTreeSet<OsString> = BTreeSet::new();
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            let Some(name) = path.file_name().map(|n| n.to_os_string()) else {
                continue;
            };
            // byte-level suffix tests, so even a non-UTF-8 file name cannot go unnoticed here
            if name
                .as_bytes()
                .ends_with(KV_CACHE_SLOT_EXTENSION.as_bytes())
            {
                blobs.push(path);
            } else if name
                .as_bytes()
                .ends_with(KV_CACHE_MANIFEST_SUFFIX.as_bytes())
            {
                manifests.insert(name);
            }
        }
        blobs.sort();

        let mut deleted: Vec<SweepDeletion> = Vec::new();
        let mut surviving: Vec<(String, u64)> = Vec::new();
        let mut saw_any_blob = false;

        for blob in blobs {
            saw_any_blob = true;
            let name = blob
                .file_name()
                .map(|n| n.to_os_string())
                .unwrap_or_default();
            let meta = fs::metadata(&blob)?;
            let manifest_name =
                swap_file_suffix(&name, KV_CACHE_SLOT_EXTENSION, KV_CACHE_MANIFEST_SUFFIX);
            let manifest_present = manifest_name
                .as_deref()
                .is_some_and(|m| manifests.contains(m));

            let reason = self.evaluate_blob(
                &name,
                &meta,
                manifest_name.as_deref(),
                manifest_present,
                policy,
            )?;

            let Some(reason) = reason else {
                surviving.push((name.to_string_lossy().into_owned(), meta.len()));
                continue;
            };

            let blob_name = name.to_string_lossy().into_owned();
            deleted.push(SweepDeletion {
                name: blob_name.clone(),
                bytes: meta.len(),
                reason,
            });
            fs::remove_file(&blob)?;
            // the sidecar goes with its blob ("delete blob (+ manifest)") — counted separately so
            // the summary's file count is the file count
            if let Some(manifest_name) = manifest_name.filter(|m| manifests.remove(m.as_os_str())) {
                let sidecar = self.dir.join(&manifest_name);
                let bytes = fs::metadata(&sidecar).map(|m| m.len()).unwrap_or(0);
                remove_file_if_present(&sidecar)?;
                deleted.push(SweepDeletion {
                    name: manifest_name.to_string_lossy().into_owned(),
                    bytes,
                    reason: format!("sidecar of '{blob_name}'"),
                });
            }
        }

        // rule 6: whatever sidecar is left whose blob is not there (never was, or just went)
        for manifest_name in manifests {
            let Some(blob_name) = swap_file_suffix(
                &manifest_name,
                KV_CACHE_MANIFEST_SUFFIX,
                KV_CACHE_SLOT_EXTENSION,
            ) else {
                continue;
            };
            if self.dir.join(&blob_name).metadata().is_ok() {
                continue;
            }
            let path = self.dir.join(&manifest_name);
            let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            remove_file_if_present(&path)?;
            deleted.push(SweepDeletion {
                name: manifest_name.to_string_lossy().into_owned(),
                bytes,
                reason: format!(
                    "manifest without a blob - '{}' is not there",
                    blob_name.to_string_lossy()
                ),
            });
        }

        // surviving blobs, counted per file stem for the startup line
        let mut remaining_by_stem: BTreeMap<String, usize> = BTreeMap::new();
        let mut remaining_bytes = 0u64;
        for (name, bytes) in &surviving {
            remaining_bytes += bytes;
            *remaining_by_stem
                .entry(
                    parse_slot_file_name(name)
                        .map(|(stem, _)| stem.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                )
                .or_insert(0) += 1;
        }

        Ok(SweepReport {
            deleted,
            remaining_blobs: surviving.len(),
            remaining_bytes,
            remaining_by_stem: remaining_by_stem.into_iter().collect(),
            build_rule_skipped: saw_any_blob && policy.current_builds.is_empty(),
        })
    }

    /// The §12 rules for one blob, as the first matching deletion reason or `None` to keep it.
    /// `manifest_name`/`manifest_present` come from the walk (the sidecar name is derived from
    /// the blob name byte-wise, so it exists even for names this code would never write).
    fn evaluate_blob(
        &self,
        name: &OsStr,
        meta: &fs::Metadata,
        manifest_name: Option<&OsStr>,
        manifest_present: bool,
        policy: &SweepPolicy<'_>,
    ) -> io::Result<Option<String>> {
        let blob_name = name.to_string_lossy().into_owned();
        let manifest_display = manifest_name
            .map(|m| m.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("{blob_name}{KV_CACHE_MANIFEST_SUFFIX}"));

        // rule 1: a blob without a readable, current-format manifest is never restorable — this
        // is also what makes the manifest-first write protocol (§8) survive a crash: the
        // half-written blob has no manifest and goes.
        if !manifest_present {
            return Ok(Some(format!(
                "no manifest '{manifest_display}' - a blob without a manifest is never restorable"
            )));
        }
        let contents = match fs::read(self.dir.join(manifest_name.unwrap())) {
            Ok(contents) => contents,
            Err(source) => {
                return Ok(Some(format!(
                    "manifest '{manifest_display}' cannot be read ({source}) - treated as unparseable, never restorable"
                )));
            }
        };
        let manifest: KvCacheManifest = match serde_json::from_slice(&contents) {
            Ok(manifest) => manifest,
            Err(error) => {
                return Ok(Some(format!(
                    "manifest '{manifest_display}' is not a readable manifest ({error})"
                )));
            }
        };
        if manifest.format != KV_CACHE_MANIFEST_FORMAT {
            return Ok(Some(format!(
                "manifest '{manifest_display}' declares format {}, this gateway understands format {} - never restorable",
                manifest.format, KV_CACHE_MANIFEST_FORMAT
            )));
        }

        // the blob must be the length its manifest claims (3.6): a save interrupted
        // mid-write leaves a short blob under a still-valid-looking sidecar, and this is
        // the only rule that can see it. `None` = written before the check existed.
        if let Some(expected) = manifest.n_blob_bytes {
            if meta.len() != expected {
                return Ok(Some(format!(
                    "blob '{blob_name}' is {} bytes, the manifest says {} - never restorable",
                    meta.len(),
                    expected
                )));
            }
        }

        // rule 2: build identity — a blob is not restorable across llama.cpp builds. When this
        // run cannot determine the build (the binary did not answer `--version`), the rule stays
        // silent: keeping one stale blob is recoverable, deleting every blob is not.
        // `filter` keeps the `Some` only on a mismatch — the same check without a nested if.
        let known = policy
            .current_builds
            .iter()
            .any(|cb| manifest.llama_build == *cb);
        if !known && !policy.current_builds.is_empty() {
            let started = policy.current_builds.join(", ");
            return Ok(Some(format!(
                "saved by llama.cpp '{}', this run starts one of [{started}] - never restorable",
                manifest.llama_build
            )));
        }

        // rule 3: the weights the blob belongs to must still be the same bytes
        match fs::metadata(&manifest.model_path) {
            Err(_) => {
                return Ok(Some(format!(
                    "model file '{}' is gone - the weights this blob was saved from are no longer there",
                    manifest.model_path
                )));
            }
            Ok(model) => {
                if model.len() != manifest.model_bytes {
                    return Ok(Some(format!(
                        "model file changed since the blob was saved: {} -> {} bytes",
                        manifest.model_bytes,
                        model.len()
                    )));
                }
                let mtime_ns = model
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos() as u64);
                if mtime_ns != Some(manifest.model_mtime_ns) {
                    return Ok(Some(match mtime_ns {
                        Some(actual) => format!(
                            "model file mtime changed since the blob was saved: {} -> {} ns",
                            manifest.model_mtime_ns, actual
                        ),
                        None => format!(
                            "model file '{}' has no readable mtime - the manifest's claim cannot be checked",
                            manifest.model_path
                        ),
                    }));
                }
            }
        }

        // rule 4: the manifest must be consistent with itself, and with the name it sits in
        let expected_key = kv_cache_config_key(
            &manifest.model_path,
            manifest.ctx_size,
            &manifest.cache_type_k,
            &manifest.cache_type_v,
            &manifest.flash_attn,
            &manifest.lora_identity(),
        );
        if expected_key != manifest.config_key {
            return Ok(Some(format!(
                "manifest config_key '{}' does not match its own fields (they hash to '{expected_key}') - corrupt",
                manifest.config_key
            )));
        }
        match parse_slot_file_name(&blob_name) {
            Some((_, key)) if key == manifest.config_key => {}
            Some((_, key)) => {
                return Ok(Some(format!(
                    "file name key '{key}' disagrees with the manifest config_key '{}' - corrupt",
                    manifest.config_key
                )));
            }
            None => {
                return Ok(Some(format!(
                    "file name '{blob_name}' is not '<stem>__<key>.slot' - this gateway never writes such a name"
                )));
            }
        }

        // rule 5: age measured from last *use* — max(blob mtime, last_used_at); a future-dated
        // manifest (clock skew) simply never trips the comparison. The clock is read per blob;
        // a sweep looks at a handful of files, so per-blob accuracy costs nothing measurable
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let max_age_secs =
            i64::try_from(policy.max_age_days.saturating_mul(86_400)).unwrap_or(i64::MAX);
        let blob_mtime_secs = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64);
        let last_use_secs = blob_mtime_secs
            .unwrap_or(i64::MIN)
            .max(manifest.last_used_at.timestamp());
        let idle_secs = now_secs.saturating_sub(last_use_secs);
        if idle_secs > max_age_secs {
            return Ok(Some(format!(
                "unused for {} days (limit {} days, measured from last use)",
                idle_secs / 86_400,
                policy.max_age_days
            )));
        }

        Ok(None)
    }
}

/// `X.slot` ↔ `X.manifest.json` at the byte level, so a name this code would never write still
/// gets its documented counterpart name (and then fails the rules it deserves to fail).
fn swap_file_suffix(name: &OsStr, remove: &str, append: &str) -> Option<OsString> {
    let bytes = name.as_bytes();
    let stem = bytes.strip_suffix(remove.as_bytes())?;
    let mut out = Vec::with_capacity(stem.len() + append.len());
    out.extend_from_slice(stem);
    out.extend_from_slice(append.as_bytes());
    Some(OsString::from_vec(out))
}

// ---------------------------------------------------------------------------
// the §8 manifest write protocol (phase 3.3a)
// ---------------------------------------------------------------------------

/// Step 3 of the §8 write protocol: serialize the manifest to
/// `<blob>.manifest.json.tmp` and `rename` it into place. The rename is atomic on the
/// store filesystem, so the sidecar is ever observed as the old manifest or the new one,
/// never half-written. A crash between the blob save and the rename leaves a manifest-less
/// blob, which sweep rule 1 deletes — the protocol is crash-safe by construction.
pub fn write_manifest_atomic(
    dir: &Path,
    slot_name: &str,
    manifest: &KvCacheManifest,
) -> io::Result<PathBuf> {
    let sidecar_name = manifest_file_name(slot_name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{slot_name}' is not a blob name"),
        )
    })?;
    let final_path = dir.join(&sidecar_name);
    let tmp_path = dir.join(format!("{sidecar_name}.tmp"));
    let bytes = serde_json::to_vec(manifest)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    fs::write(&tmp_path, &bytes)?;
    fs::rename(&tmp_path, &final_path)?;
    Ok(final_path)
}

/// Step 1 of the §8 write protocol: the previous sidecar of one blob, if there is one.
/// `NotFound`-tolerant — a fresh entry has no manifest to remove, and a sidecar whose blob
/// is already gone is exactly the orphan rule 6 deletes at the next sweep.
pub fn remove_manifest_if_present(dir: &Path, slot_name: &str) -> io::Result<()> {
    let Some(sidecar_name) = manifest_file_name(slot_name) else {
        return Ok(());
    };
    remove_file_if_present(&dir.join(sidecar_name))
}

/// The design §9 "on manifest mismatch" cleanup: the blob and its sidecar go together.
/// `NotFound`-tolerant on both, so a repeated call is a no-op.
pub fn delete_blob_and_manifest(dir: &Path, slot_name: &str) -> io::Result<()> {
    remove_file_if_present(&dir.join(slot_name))?;
    remove_manifest_if_present(dir, slot_name)
}

// ---------------------------------------------------------------------------
// the restore-time manifest check (phase 3.3b)
// ---------------------------------------------------------------------------

/// The §8/§9 restore-time check of one blob's manifest: is this blob restorable into a
/// slot that will run `cfg` on `current_build`? The field rules are the same ones the
/// startup sweep applies (design §12) — format, build identity, model file, a
/// self-consistent `config_key` — plus agreement with the configuration being restored.
/// A match is what makes a restore *safe*, not just *possible*.
#[derive(Debug)]
pub enum ManifestCheck {
    /// The manifest is present, parseable, current-format, and matches the configuration
    /// being restored — the blob may be handed to the backend.
    Restorable(KvCacheManifest),
    /// Missing, unreadable, unparseable, unknown format, foreign build, weights changed,
    /// or a config-key disagreement — the caller logs, deletes blob + sidecar
    /// ([`delete_blob_and_manifest`]) and proceeds with an empty slot (design §9).
    Rejected(String),
    /// The current build could not be determined — nothing is deleted (the sweep's
    /// rule 2 skips the same way: keeping beats deleting what cannot be matched), the
    /// restore is simply not performed.
    UnverifiableBuild(String),
}

/// Check the sidecar of `slot_name` in `dir` against the configuration being restored
/// (`cfg`) on `current_build` — see [`ManifestCheck`] for the three outcomes. The
/// sidecar name is derived from the blob name, so a missing sidecar is a `Rejected`,
/// not an I/O error.
pub fn check_manifest_for_restore(
    dir: &Path,
    slot_name: &str,
    current_builds: &[String],
    cfg: &LlamaCppConfigArgs,
) -> io::Result<ManifestCheck> {
    let sidecar_name = manifest_file_name(slot_name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{slot_name}' is not a blob name"),
        )
    })?;
    let contents = match fs::read(dir.join(&sidecar_name)) {
        Ok(contents) => contents,
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            return Ok(ManifestCheck::Rejected(format!(
                "no manifest '{sidecar_name}' - a blob without a manifest is never restorable"
            )));
        }
        Err(source) => {
            return Ok(ManifestCheck::Rejected(format!(
                "manifest '{sidecar_name}' cannot be read ({source}) - treated as unparseable, never restorable"
            )));
        }
    };
    let manifest: KvCacheManifest = match serde_json::from_slice(&contents) {
        Ok(manifest) => manifest,
        Err(error) => {
            return Ok(ManifestCheck::Rejected(format!(
                "manifest '{sidecar_name}' is not a readable manifest ({error})"
            )));
        }
    };
    if manifest.format != KV_CACHE_MANIFEST_FORMAT {
        return Ok(ManifestCheck::Rejected(format!(
            "manifest '{sidecar_name}' declares format {}, this gateway understands format {} - never restorable",
            manifest.format, KV_CACHE_MANIFEST_FORMAT
        )));
    }
    // the blob must be the length its manifest claims (3.6): a save interrupted mid-write
    // leaves a short blob under a still-valid-looking sidecar, and this is the only check
    // that can see it. `None` = written before the check existed.
    if let Some(expected) = manifest.n_blob_bytes {
        match fs::metadata(dir.join(slot_name)) {
            Err(source) => {
                return Ok(ManifestCheck::Rejected(format!(
                    "blob '{slot_name}' cannot be stat'd ({source}) - the manifest's length claim cannot be checked"
                )));
            }
            Ok(blob) if blob.len() != expected => {
                return Ok(ManifestCheck::Rejected(format!(
                    "blob '{slot_name}' is {} bytes, the manifest says {} - never restorable",
                    blob.len(),
                    expected
                )));
            }
            Ok(_) => {}
        }
    }
    if current_builds.is_empty() {
        return Ok(ManifestCheck::UnverifiableBuild(format!(
            "this run could not read a llama.cpp build - the manifest of '{slot_name}' cannot be matched to a build; the restore is skipped and nothing is deleted"
        )));
    }
    if !current_builds.iter().any(|cb| manifest.llama_build == *cb) {
        let started = current_builds.join(", ");
        return Ok(ManifestCheck::Rejected(format!(
            "saved by llama.cpp '{}', this run starts one of [{started}] - never restorable",
            manifest.llama_build
        )));
    }
    // the weights the blob belongs to must still be the same bytes
    match fs::metadata(&manifest.model_path) {
        Err(_) => {
            return Ok(ManifestCheck::Rejected(format!(
                "model file '{}' is gone - the weights this blob was saved from are no longer there",
                manifest.model_path
            )));
        }
        Ok(model) => {
            if model.len() != manifest.model_bytes {
                return Ok(ManifestCheck::Rejected(format!(
                    "model file changed since the blob was saved: {} -> {} bytes",
                    manifest.model_bytes,
                    model.len()
                )));
            }
            let mtime_ns = model
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as u64);
            if mtime_ns != Some(manifest.model_mtime_ns) {
                return Ok(ManifestCheck::Rejected(match mtime_ns {
                    Some(actual) => format!(
                        "model file mtime changed since the blob was saved: {} -> {} ns",
                        manifest.model_mtime_ns, actual
                    ),
                    None => format!(
                        "model file '{}' has no readable mtime - the manifest's claim cannot be checked",
                        manifest.model_path
                    ),
                }));
            }
        }
    }
    // self-consistent (the sweep's rule 4, first half) …
    let expected_key = kv_cache_config_key(
        &manifest.model_path,
        manifest.ctx_size,
        &manifest.cache_type_k,
        &manifest.cache_type_v,
        &manifest.flash_attn,
        &manifest.lora_identity(),
    );
    if expected_key != manifest.config_key {
        return Ok(ManifestCheck::Rejected(format!(
            "manifest config_key '{}' does not match its own fields (they hash to '{expected_key}') - corrupt",
            manifest.config_key
        )));
    }
    // … and agreeing with the configuration being restored (second half)
    let wanted_key = config_key_of(cfg);
    if manifest.config_key != wanted_key {
        return Ok(ManifestCheck::Rejected(format!(
            "manifest config_key '{}' does not match the configuration being restored (key '{wanted_key}')",
            manifest.config_key
        )));
    }
    Ok(ManifestCheck::Restorable(manifest))
}

fn remove_file_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// the §13 budget policy: pre-save gate + post-save LRU eviction (phase 3.4)
// ---------------------------------------------------------------------------

/// Below this much free space (after the reserve) a save is skipped (design §13): never
/// start a multi-GiB write the disk cannot finish.
pub const MIN_FREE_BEFORE_SAVE_BYTES: u64 = GIB;

/// The pre-save space gate (design §13): may a save start against this filesystem report?
/// `available_for_cache_bytes` is `f_bavail` minus the reserve, so an exhausted disk and a
/// disk full of reserves both refuse.
pub fn pre_save_space_ok(fs: &FsReport) -> bool {
    fs.available_for_cache_bytes() >= MIN_FREE_BEFORE_SAVE_BYTES
}

/// One eviction, for the per-file `info` line and the report. `profile`/`n_tokens`/
/// `last_used_at` come from the entry's manifest when it can be read; a manifest-less
/// entry is reported by its blob mtime alone (the §13 age fallback).
#[derive(Clone, Debug)]
pub struct EvictionDeletion {
    /// bare blob name (blobs live in the store directory; the log adds no path)
    pub file_name: String,
    pub profile: Option<String>,
    pub n_tokens: Option<u64>,
    /// manifest `last_used_at`, falling back to the blob mtime
    pub last_used_at: Option<chrono::DateTime<chrono::Utc>>,
    pub bytes: u64,
}

impl EvictionDeletion {
    /// The entry's age at `now`, human-readable (the sweep's `max(mtime, last_used_at)` is the
    /// age *rule*; the LRU key is the manifest time with the mtime fallback, §13).
    pub fn display_age(&self, now: chrono::DateTime<chrono::Utc>) -> String {
        display_last_use_age(self.last_used_at, now)
    }

    /// The entry's size, human-readable.
    pub fn display_size(&self) -> String {
        format_bytes(self.bytes)
    }
}

fn display_last_use_age(
    used: Option<chrono::DateTime<chrono::Utc>>,
    now: chrono::DateTime<chrono::Utc>,
) -> String {
    match used {
        Some(used) if used <= now => {
            let secs = (now - used).num_seconds();
            if secs >= 86_400 {
                format!("{:.1} days", secs as f64 / 86_400.0)
            } else if secs >= 3_600 {
                format!("{:.1} hours", secs as f64 / 3_600.0)
            } else {
                format!("{secs} seconds")
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// The outcome of one [`enforce_budget`] pass: what was evicted and the totals it worked with.
#[derive(Clone, Debug, Default)]
pub struct EvictionReport {
    /// evictions in the order they happened (oldest `last_used_at` first)
    pub deleted: Vec<EvictionDeletion>,
    /// total blob bytes before the pass
    pub total_bytes_before: u64,
    /// the fs-bound budget the pass worked against (`effective_budget_gib(max_gb)`, bytes)
    pub budget_bytes: u64,
}

impl EvictionReport {
    pub fn total_bytes_after(&self) -> u64 {
        self.total_bytes_before
            .saturating_sub(self.deleted.iter().map(|d| d.bytes).sum())
    }

    /// The `info` summary of one pass: nothing when the budget held, evictions and the
    /// before/after totals when it did not.
    pub fn summary_line(&self) -> String {
        if self.deleted.is_empty() {
            format!(
                "kv-budget: {} within the {} GiB budget - nothing evicted",
                format_bytes(self.total_bytes_before),
                self.budget_bytes / GIB
            )
        } else {
            format!(
                "kv-budget: evicted {} file(s) ({}), total {} -> {} against the {} GiB budget",
                self.deleted.len(),
                format_bytes(self.deleted.iter().map(|d| d.bytes).sum()),
                format_bytes(self.total_bytes_before),
                format_bytes(self.total_bytes_after()),
                self.budget_bytes / GIB
            )
        }
    }
}

/// One blob as the eviction pass sees it: the size from the filesystem (the source of
/// truth) and the LRU key from the manifest, with the §13 mtime fallback.
struct BudgetEntry {
    file_name: String,
    bytes: u64,
    profile: Option<String>,
    n_tokens: Option<u64>,
    last_used_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Scan the store directory for `*.slot` blobs the way the sweep does (byte-level suffix
/// test, so a non-UTF-8 name cannot go unnoticed), reading each manifest for the LRU key.
/// A manifest that is missing or unreadable is not an error here — the sweep deletes it at
/// the next start, the eviction only needs the mtime fallback.
fn scan_budget_entries(dir: &Path) -> io::Result<Vec<BudgetEntry>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let Some(name) = path.file_name() else {
            continue;
        };
        if !name
            .as_bytes()
            .ends_with(KV_CACHE_SLOT_EXTENSION.as_bytes())
        {
            continue;
        }
        let meta = match fs::metadata(&path) {
            Ok(meta) if meta.is_file() => meta,
            _ => continue,
        };
        // the §13 age fallback: the blob's own mtime, when there is no usable manifest time
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| chrono::DateTime::UNIX_EPOCH + d);
        let sidecar =
            dir.join(manifest_file_name(name.to_string_lossy().as_ref()).unwrap_or_default());
        let (profile, n_tokens, used) = match fs::read(&sidecar) {
            Ok(contents) => match serde_json::from_slice::<KvCacheManifest>(&contents) {
                Ok(manifest) => (
                    Some(manifest.profile),
                    Some(manifest.n_tokens),
                    Some(manifest.last_used_at),
                ),
                Err(_) => (None, None, None),
            },
            Err(source) if source.kind() == io::ErrorKind::NotFound => (None, None, None),
            Err(_) => (None, None, None),
        };
        entries.push(BudgetEntry {
            file_name: name.to_string_lossy().into_owned(),
            bytes: meta.len(),
            profile,
            n_tokens,
            last_used_at: used.or(mtime),
        });
    }
    Ok(entries)
}

/// The post-save budget policy (design §13): while the total of all `*.slot` blobs in `dir`
/// exceeds the fs-bound budget — `effective_budget_gib(max_gb)` of a **fresh** `statfs`, never
/// the startup number — delete the entry with the **oldest `last_used_at`** (manifest time,
/// mtime fallback), never `just_written`: the blob this save just wrote must not be evicted by
/// the save that triggered the pass. The report carries one entry per eviction (profile,
/// tokens, age key, size) and a `summary_line`; the caller does the logging, the way it does
/// for the sweep.
///
/// The filesystem is the source of truth: the directory is re-scanned after every deletion, so
/// an entry that vanished in the meantime (a delete race) is simply not there on the next
/// pass and the loop converges on the next-oldest. An I/O error that is not "the file is
/// gone" aborts with the error — the save itself already succeeded; the caller logs and the
/// next save tries again (deletion is idempotent).
///
/// Call this only while the instance owns the directory lock — as of 3.4 it is called from
/// `save_kv`, which runs under the 3.2b activation lock, and this gateway is the only writer.
pub fn enforce_budget(dir: &Path, max_gb: u64, just_written: &str) -> io::Result<EvictionReport> {
    let fs = statfs(dir)?;
    let budget_bytes = fs.effective_budget_gib(max_gb) * GIB;
    let mut report = EvictionReport {
        total_bytes_before: 0,
        budget_bytes,
        deleted: Vec::new(),
    };
    let mut entries = scan_budget_entries(dir)?;
    report.total_bytes_before = entries.iter().map(|e| e.bytes).sum();
    loop {
        let total: u64 = entries.iter().map(|e| e.bytes).sum();
        if total <= budget_bytes {
            break;
        }
        let Some(victim) = entries
            .iter()
            .filter(|e| e.file_name != just_written)
            .min_by_key(|e| e.last_used_at)
        else {
            // over budget, but the only entry left is the one just written — nothing else may go
            break;
        };
        let victim_name = victim.file_name.clone();
        delete_blob_and_manifest(dir, &victim_name)?;
        report.deleted.push(EvictionDeletion {
            file_name: victim_name,
            profile: victim.profile.clone(),
            n_tokens: victim.n_tokens,
            last_used_at: victim.last_used_at,
            bytes: victim.bytes,
        });
        // the filesystem is the source of truth: re-scan, so a delete race converges on the
        // next-oldest instead of chasing a name that is already gone
        entries = scan_budget_entries(dir)?;
    }
    Ok(report)
}

/// What one startup sweep should enforce. `current_builds` are the identities of **every** llama.cpp
/// binary this run can spawn (the profile decides the binary, so several build trees may be pinned at
/// once), in `llama_build_info()` form (`b<build>-<commit>`). A blob survives when its manifest's build
/// is *any* of them; an empty set means this run could not read a build and the rule is skipped
/// (reported, never guessed at).
#[derive(Clone, Copy, Debug)]
pub struct SweepPolicy<'a> {
    /// `--kv-cache-max-age-days`: entries whose last use is older than this are deleted
    pub max_age_days: u64,
    /// the current llama.cpp build, `None` = unknown (skip the build rule)
    pub current_builds: &'a [String],
}

/// One file the sweep removed, with the reason the startup log shows.
#[derive(Clone, Debug)]
pub struct SweepDeletion {
    /// bare file name (blobs and sidecars live in the store directory; the log adds no path)
    pub name: String,
    pub bytes: u64,
    pub reason: String,
}

impl SweepDeletion {
    pub fn display_size(&self) -> String {
        format_bytes(self.bytes)
    }
}

/// The outcome of one sweep: what went, what stayed, and the line for the startup log.
#[derive(Clone, Debug)]
pub struct SweepReport {
    /// one entry per deleted file, blob and sidecar counted separately, in deletion order
    pub deleted: Vec<SweepDeletion>,
    pub remaining_blobs: usize,
    pub remaining_bytes: u64,
    /// surviving blobs per file stem (`p0`, `p1`, …), sorted
    pub remaining_by_stem: Vec<(String, usize)>,
    /// true when blobs were looked at but the current build was unknown, so rule 2 did not run
    pub build_rule_skipped: bool,
}

impl SweepReport {
    pub fn deleted_bytes(&self) -> u64 {
        self.deleted.iter().map(|d| d.bytes).sum()
    }

    /// The `info` summary of §11/§12: deleted files and bytes, remaining blobs and bytes, the
    /// per-profile remainder, and the honesty note when the build rule stood down.
    pub fn summary_line(&self) -> String {
        let per_profile = if self.remaining_by_stem.is_empty() {
            "none".to_string()
        } else {
            self.remaining_by_stem
                .iter()
                .map(|(stem, count)| format!("{stem}: {count}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "kv-cache sweep: deleted {} file(s) ({}); {} blob(s) / {} remaining ({}){}",
            self.deleted.len(),
            format_bytes(self.deleted_bytes()),
            self.remaining_blobs,
            format_bytes(self.remaining_bytes),
            per_profile,
            if self.build_rule_skipped {
                " - llama_build rule skipped (this run could not read a llama.cpp build)"
            } else {
                ""
            }
        )
    }
}

// ---------------------------------------------------------------------------
// the outcome of one startup
// ---------------------------------------------------------------------------

/// What phase 2.2 produced for this run. `Ready` means the directory and the lock are usable —
/// it does **not** mean anything is saved yet: the LLM backend receives `--slot-save-path`
/// as of 2.4, but the save/restore calls arrive in phase 3.
#[derive(Debug)]
pub enum KvCacheStoreStatus {
    /// `--kv-cache-persistence-location none`: nothing was created, nothing is locked, the
    /// operator asked for no persistence.
    NotConfigured,
    /// A location was configured but this run cannot use it (unwritable path, a second instance
    /// holding `.lock`, …). Persistence is off **for this run**; the gateway serves models anyway.
    Unavailable { location: PathBuf, reason: String },
    /// Directory exists and is locked by this process. An `Arc`, because **two** owners need it:
    /// the startup/policy code in the gateway and the engine's slot cache, which lives as long as
    /// the server does (B1c). Dropping either keeps the lock alive through the other.
    Ready(std::sync::Arc<KvCacheStore>),
}

impl KvCacheStoreStatus {
    /// Run phase 2.2 for the configured location (`None` = disabled = [`Self::NotConfigured`]).
    pub fn open(location: Option<&Path>) -> Self {
        let Some(location) = location else {
            return Self::NotConfigured;
        };
        match KvCacheStore::open(location) {
            Ok(store) => Self::Ready(std::sync::Arc::new(store)),
            Err(error) => Self::Unavailable {
                // the *directory* is what the operator configured and what the policy line names;
                // the reason carries the exact file that refused us (e.g. `'<dir>/.lock'`)
                location: location.to_path_buf(),
                reason: error.to_string(),
            },
        }
    }

    /// The open store, if there is one. This is what step 2.4 reads `dir()` from, and what the
    /// engine's slot cache is built from (B1c).
    pub fn store(&self) -> Option<&std::sync::Arc<KvCacheStore>> {
        match self {
            Self::Ready(store) => Some(store),
            _ => None,
        }
    }

    /// One `info` line for the startup log, `None` when persistence is not configured (then there
    /// is no path, no lock and no filesystem to report).
    pub fn report_line(&self) -> Option<String> {
        match self {
            Self::NotConfigured => None,
            Self::Unavailable { location, reason } => Some(format!(
                "kv-cache store: '{}' is not usable for this run - {reason}",
                location.display()
            )),
            Self::Ready(store) => Some(format!(
                "kv-cache store: '{}' on {} - instance lock held",
                store.dir().display(),
                store.fs().summary()
            )),
        }
    }

    /// Lines that belong in a `warn`: an ephemeral filesystem, and a directory that was configured
    /// and could not be used.
    pub fn warnings(&self) -> Vec<String> {
        match self {
            Self::NotConfigured => Vec::new(),
            Self::Unavailable { location, reason } => vec![format!(
                "KV-cache persistence is off for this run - '{}' could not be used as the cache directory ({reason}); no blobs are read or written",
                location.display()
            )],
            Self::Ready(store) if store.fs().is_ephemeral() => vec![format!(
                "'{}' is on {} (0x{:08x}) - KV caches written there do not survive a reboot; move them to a disk-backed filesystem if the context must outlive a restart",
                store.dir().display(),
                store.fs().fs_type_name(),
                store.fs().magic
            )],
            Self::Ready(_) => Vec::new(),
        }
    }

    /// The part of the policy line that only the filesystem can answer: the budget the cache will
    /// really get, `None` while no filesystem has been measured.
    ///
    /// [`FsReport::effective_budget_gib`] caps `--kv-cache-max-gb` by what is left after the
    /// reserve, which is the number the eviction loop of step 3.4 will work against.
    pub fn budget_note(&self, max_gb: u64) -> Option<String> {
        let fs = self.store()?.fs();
        Some(format!(
            " / effective {} GiB ({:.1} GiB available, {:.1} GiB reserve)",
            fs.effective_budget_gib(max_gb),
            gib(fs.available_bytes),
            gib(fs.reserve_bytes())
        ))
    }
}

#[cfg(test)]
/// `cargo test -p gw-server --lib` — these create real directories under `$TMPDIR`, each in its own
/// uniquely named path, and remove them on drop. Nothing here touches the model or a port.
mod store_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// A uniquely named temp path that is **not** created: the store has to create it, and some
    /// cases want it to be missing or to sit below a regular file.
    struct TempPath(PathBuf);

    impl TempPath {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after 1970")
                .as_nanos();
            TempPath(
                std::env::temp_dir()
                    .join(format!("gw-kv-store-{}-{nanos}-{tag}", std::process::id())),
            )
        }
        /// a path below this one, for the "parent is not a directory" case
        fn join(&self, child: &str) -> PathBuf {
            self.0.join(child)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fs_report(magic: u64, total_bytes: u64, available_bytes: u64) -> FsReport {
        FsReport {
            magic,
            total_bytes,
            available_bytes,
        }
    }

    fn ext4(total_gib: u64, available_gib: u64) -> FsReport {
        fs_report(MAGIC_EXT, total_gib * GIB, available_gib * GIB)
    }

    #[test]
    fn no_location_means_no_line_no_warning_and_no_budget_note() {
        let status = KvCacheStoreStatus::open(None);
        assert!(matches!(status, KvCacheStoreStatus::NotConfigured));
        assert!(status.report_line().is_none());
        assert!(status.warnings().is_empty());
        assert!(status.budget_note(64).is_none());
        assert!(status.store().is_none());
    }

    #[test]
    fn opening_creates_a_missing_directory_and_reports_the_canonical_path() {
        let base = TempPath::new("create");
        let nested = base.join("deeper").join("kv");
        assert!(!nested.exists());

        let store = KvCacheStore::open(&nested).expect("the store must create its directory");
        assert!(store.dir().is_absolute(), "{:?}", store.dir());
        assert!(store.dir().is_dir(), "{:?}", store.dir());
        // a relative or symlinked input must not survive into the reported path
        assert_eq!(store.dir(), fs::canonicalize(&nested).unwrap().as_path());
        // the report is about a real filesystem: non-zero capacity, sane usage
        let fs = store.fs();
        assert!(fs.total_bytes > 0, "{fs:?}");
        assert!(fs.available_bytes <= fs.total_bytes, "{fs:?}");
        assert!(fs.used_percent() <= 100, "{fs:?}");
        assert!(!fs.fs_type_name().is_empty());
    }

    #[test]
    fn the_lock_file_lives_in_the_directory_and_is_not_a_blob() {
        let base = TempPath::new("lockfile");
        let store = KvCacheStore::open(base.path()).unwrap();
        let lock = store.dir().join(KV_CACHE_LOCK_FILE_NAME);
        assert!(lock.is_file(), "{lock:?}");
        // the 2.3 sweep walks *.slot - the lock must never look like a blob
        assert!(
            !lock
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".slot")
        );
    }

    #[test]
    fn a_second_open_of_the_same_directory_is_refused_while_the_first_is_alive() {
        let base = TempPath::new("contended");
        let store = KvCacheStore::open(base.path()).unwrap();

        let second = KvCacheStoreStatus::open(Some(base.path()));
        match &second {
            KvCacheStoreStatus::Unavailable { location, reason } => {
                assert_eq!(
                    location,
                    base.path(),
                    "the report names the configured directory"
                );
                assert!(
                    reason.contains("another process holds the instance lock"),
                    "{reason}"
                );
                assert!(
                    reason.contains(KV_CACHE_LOCK_FILE_NAME),
                    "the reason names the file that refused us: {reason}"
                );
                assert!(
                    second.warnings()[0].contains("KV-cache persistence is off for this run"),
                    "{:?}",
                    second.warnings()
                );
            }
            other => panic!("a held lock must not produce {other:?}"),
        }

        // dropping the owner releases the lock, so the directory is usable again
        drop(store);
        assert!(matches!(
            KvCacheStoreStatus::open(Some(base.path())),
            KvCacheStoreStatus::Ready(_)
        ));
    }

    #[test]
    fn contention_is_recognisable_as_such_and_a_broken_path_is_not() {
        let base = TempPath::new("contention-vs-fault");
        let held = KvCacheStore::open(base.path()).unwrap();
        let contention = KvCacheStore::open(base.path()).unwrap_err();
        assert!(contention.is_lock_contention(), "{contention}");
        drop(held);

        // a path whose parent is a regular file can never become a directory
        let blocker = base.join("not-a-directory");
        fs::create_dir_all(base.path()).unwrap();
        fs::write(&blocker, b"x").unwrap();
        let fault = KvCacheStore::open(&blocker.join("kv")).unwrap_err();
        assert!(!fault.is_lock_contention(), "{fault}");
        assert!(fault.to_string().contains("cannot create"), "{fault}");
    }

    #[test]
    fn the_report_line_names_the_path_the_filesystem_and_both_sizes() {
        let base = TempPath::new("report-line");
        let status = KvCacheStoreStatus::open(Some(base.path()));
        let dir = status
            .store()
            .expect("a fresh temp path is usable")
            .dir()
            .to_path_buf();
        let line = status.report_line().expect("an open store always reports");
        println!("{line}");
        assert!(line.contains(&dir.display().to_string()), "{line}");
        assert!(line.contains("0x"), "{line}");
        assert!(line.contains("GiB total"), "{line}");
        assert!(line.contains("GiB available"), "{line}");
        assert!(line.contains("instance lock held"), "{line}");
        assert!(status.warnings().is_empty(), "{:?}", status.warnings());
    }

    #[test]
    fn tmpfs_ramfs_and_overlay_do_not_survive_a_reboot_and_ext4_does() {
        assert!(fs_magic_is_ephemeral(MAGIC_TMPFS));
        assert!(fs_magic_is_ephemeral(MAGIC_RAMFS));
        assert!(fs_magic_is_ephemeral(MAGIC_OVERLAYFS));
        assert!(!fs_magic_is_ephemeral(MAGIC_EXT));
        assert!(!fs_magic_is_ephemeral(MAGIC_BTRFS));
        // an unknown magic is never guessed at, in either direction
        assert!(!fs_magic_is_ephemeral(0xDEAD_BEEF));
        assert_eq!(fs_magic_name(0xDEAD_BEEF), None);
        assert_eq!(
            fs_report(0xDEAD_BEEF, GIB, GIB).fs_type_name(),
            "unknown(0xdeadbeef)"
        );
        assert_eq!(fs_magic_name(MAGIC_TMPFS), Some("tmpfs"));
        assert_eq!(fs_magic_name(MAGIC_EXT), Some("ext2/3/4"));
    }

    #[test]
    fn an_ephemeral_filesystem_is_warned_about_once_with_its_path() {
        let status = KvCacheStoreStatus::Ready(std::sync::Arc::new(KvCacheStore {
            dir: PathBuf::from("/run/gw/kv"),
            _instance_lock: File::open("/dev/null").unwrap(),
            fs: fs_report(MAGIC_TMPFS, 64 * GIB, 60 * GIB),
        }));
        let warnings = status.warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("/run/gw/kv"), "{warnings:?}");
        assert!(warnings[0].contains("tmpfs"), "{warnings:?}");
        assert!(
            warnings[0].contains("do not survive a reboot"),
            "{warnings:?}"
        );
        assert!(
            status.report_line().unwrap().contains("tmpfs (0x01021994)"),
            "the raw magic stays in the line so an unknown one is still identifiable"
        );
    }

    #[test]
    fn the_reserve_is_ten_gib_or_two_percent_of_the_filesystem_whichever_is_larger() {
        // 500 GiB disk: 2 % is 10 GiB - the floor and the fraction meet
        assert_eq!(ext4(500, 400).reserve_bytes(), 10 * GIB);
        // a small disk keeps the 10 GiB floor
        assert_eq!(ext4(100, 50).reserve_bytes(), 10 * GIB);
        // a big disk pays the fraction instead: 2 % of 2.5 TiB is 50 GiB
        assert_eq!(ext4(2500, 2000).reserve_bytes(), 50 * GIB);
    }

    #[test]
    fn the_effective_budget_is_the_flag_or_what_the_disk_leaves_after_the_reserve() {
        // plenty of room: the flag wins
        assert_eq!(ext4(1106, 582).effective_budget_gib(64), 64);
        // a nearly full 100 GiB disk leaves 4 GiB after the 10 GiB reserve
        assert_eq!(ext4(100, 14).effective_budget_gib(64), 4);
        // the reserve is never negative space: an exhausted disk budgets 0, not -6
        assert_eq!(ext4(100, 3).effective_budget_gib(64), 0);
        // rounding is down: 4.9 GiB of room budgets 4 GiB
        assert_eq!(
            fs_report(MAGIC_EXT, 100 * GIB, 149 * GIB / 10).effective_budget_gib(64),
            4
        );
        // a smaller flag is still the cap on a huge disk
        assert_eq!(ext4(2048, 2000).effective_budget_gib(7), 7);
    }

    #[test]
    fn the_budget_note_shows_the_cap_the_eviction_loop_will_work_against() {
        let status = KvCacheStoreStatus::Ready(std::sync::Arc::new(KvCacheStore {
            dir: PathBuf::from("/data0/kv"),
            _instance_lock: File::open("/dev/null").unwrap(),
            fs: ext4(100, 14),
        }));
        let note = status
            .budget_note(64)
            .expect("a measured filesystem always answers");
        println!("budget=64 GiB{note}");
        assert!(note.contains("effective 4 GiB"), "{note}");
        assert!(note.contains("14.0 GiB available"), "{note}");
        assert!(note.contains("10.0 GiB reserve"), "{note}");
    }

    #[test]
    fn usage_percent_counts_reserved_blocks_as_used_and_never_exceeds_one_hundred() {
        assert_eq!(ext4(100, 0).used_percent(), 100);
        assert_eq!(ext4(100, 100).used_percent(), 0);
        assert_eq!(ext4(100, 25).used_percent(), 75);
        // available > total cannot happen from statfs, but must not underflow either
        assert_eq!(fs_report(MAGIC_EXT, GIB, 2 * GIB).used_percent(), 0);
        assert_eq!(fs_report(MAGIC_EXT, 0, 0).used_percent(), 0);
    }

    // -----------------------------------------------------------------------
    // the startup sweep (design §12)
    //
    // Real files in a real store directory: plant what a previous run (or a crash, or a
    // curious operator) could have left, sweep, assert what survived and what the log said.
    // -----------------------------------------------------------------------

    use crate::llamacpp::slotcache::manifest::{
        KV_CACHE_MANIFEST_FORMAT, KvCacheManifest, kv_cache_config_key, manifest_file_name,
        slot_file_name,
    };

    const TEST_BUILD: &str = "b11829-184f65360";

    fn sweep_policy<'a>(current_builds: &'a [String]) -> SweepPolicy<'a> {
        SweepPolicy {
            max_age_days: 6,
            current_builds,
        }
    }

    /// a fake model file below the temp root — deliberately **outside** the store directory,
    /// like a real GGUF is
    fn write_model(base: &Path, bytes: usize) -> PathBuf {
        let model = base.join("model.gguf");
        fs::write(&model, vec![b'x'; bytes]).unwrap();
        model
    }

    fn size_and_mtime_ns(path: &Path) -> (u64, u64) {
        let meta = fs::metadata(path).unwrap();
        (
            meta.len(),
            meta.modified()
                .unwrap()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64,
        )
    }

    /// a manifest that is true about `model` right now — size, mtime, and the config key over
    /// exactly those fields
    fn honest_manifest(model: &Path) -> KvCacheManifest {
        let (model_bytes, model_mtime_ns) = size_and_mtime_ns(model);
        let model_path = model.to_string_lossy().into_owned();
        let config_key = kv_cache_config_key(&model_path, 4096, "q8_0", "q8_0", "on", "");
        KvCacheManifest {
            format: KV_CACHE_MANIFEST_FORMAT,
            llama_build: TEST_BUILD.to_string(),
            config_key,
            profile: "default".to_string(),
            model_path,
            model_bytes,
            model_mtime_ns,
            ctx_size: 4096,
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            flash_attn: "on".to_string(),
            lora_path: String::new(),
            lora_scale: None,
            n_tokens: 4096,
            // `None` = written before the length check existed; the length-specific tests
            // set the field explicitly
            n_blob_bytes: None,
            saved_at: chrono::Utc::now(),
            last_used_at: chrono::Utc::now(),
        }
    }

    fn plant_blob(dir: &Path, name: &str, bytes: usize) -> PathBuf {
        let blob = dir.join(name);
        fs::write(&blob, vec![b'k'; bytes]).unwrap();
        blob
    }

    fn plant_manifest(dir: &Path, blob_name: &str, manifest: &KvCacheManifest) -> PathBuf {
        let path = dir.join(manifest_file_name(blob_name).unwrap());
        fs::write(&path, serde_json::to_vec(manifest).unwrap()).unwrap();
        path
    }

    /// a fresh store plus the honest manifest matching it, as a correct entry looks after 3.x
    fn plant_valid_entry(dir: &Path, stem: &str, model: &Path) -> (PathBuf, PathBuf) {
        let manifest = honest_manifest(model);
        let name = slot_file_name(stem, &manifest.config_key);
        let blob = plant_blob(dir, &name, 4096);
        let sidecar = plant_manifest(dir, &name, &manifest);
        (blob, sidecar)
    }

    fn names(report: &SweepReport) -> Vec<&str> {
        report.deleted.iter().map(|d| d.name.as_str()).collect()
    }

    #[test]
    fn an_empty_store_sweeps_quietly_and_reports_zero_everything() {
        let base = TempPath::new("sweep-empty");
        let store = KvCacheStore::open(base.path()).unwrap();
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(report.deleted.is_empty(), "{:?}", report.deleted);
        assert_eq!(report.remaining_blobs, 0);
        assert_eq!(report.remaining_bytes, 0);
        assert!(!report.build_rule_skipped);
        let line = report.summary_line();
        println!("{line}");
        assert!(line.contains("deleted 0 file(s)"), "{line}");
        assert!(line.contains("0 blob(s)"), "{line}");
        assert!(line.contains("(none)"), "{line}");
    }

    #[test]
    fn a_valid_entry_survives_with_both_files_and_shows_up_under_its_stem() {
        let base = TempPath::new("sweep-valid");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let model = write_model(base.path(), 8192);
        let (blob, sidecar) = plant_valid_entry(&store.dir().to_path_buf(), "p0", &model);

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(report.deleted.is_empty(), "{:?}", report.deleted);
        assert_eq!(report.remaining_blobs, 1);
        assert_eq!(report.remaining_bytes, 4096);
        assert_eq!(report.remaining_by_stem, vec![("p0".to_string(), 1)]);
        assert!(
            blob.exists() && sidecar.exists(),
            "a valid entry must not be touched"
        );
        let line = report.summary_line();
        println!("{line}");
        assert!(line.contains("p0: 1"), "{line}");
    }

    /// 3.6 (the P3.3 review's F1): a blob that is not the length its manifest claims is a
    /// save interrupted mid-write under a previous, still-valid-looking sidecar — the only
    /// rule that can see it is the length check.
    #[test]
    fn a_blob_whose_length_disagrees_with_its_manifest_is_swept() {
        let base = TempPath::new("sweep-len-mismatch");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        // the blob is the usual 4096; the sidecar claims 8192 (the shape a save that died
        // mid-write under the previous sidecar leaves)
        manifest.n_blob_bytes = Some(8192);
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 4096);
        let sidecar = plant_manifest(&dir, &name, &manifest);

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert_eq!(report.deleted.len(), 2, "blob and sidecar");
        assert!(
            report.deleted[0]
                .reason
                .contains("is 4096 bytes, the manifest says 8192"),
            "{:?}",
            report.deleted
        );
        assert!(!blob.exists() && !sidecar.exists(), "the pair went");
        assert_eq!(report.remaining_blobs, 0);
    }

    #[test]
    fn a_blob_without_a_manifest_and_a_manifest_without_a_blob_both_go() {
        let base = TempPath::new("sweep-orphans");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let orphan_blob = plant_blob(&dir, "p0__0000000000000000.slot", 1024);
        let orphan_manifest = {
            let path = dir.join("p1__1111111111111111.manifest.json");
            fs::write(&path, b"{}").unwrap();
            path
        };

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert_eq!(report.remaining_blobs, 0);
        assert_eq!(report.deleted.len(), 2, "{:?}", report.deleted);
        assert!(!orphan_blob.exists());
        assert!(!orphan_manifest.exists());
        let blob_reason = &report
            .deleted
            .iter()
            .find(|d| d.name.ends_with(".slot"))
            .unwrap()
            .reason;
        assert!(blob_reason.contains("never restorable"), "{blob_reason}");
        assert!(blob_reason.contains("no manifest"), "{blob_reason}");
        let manifest_reason = &report
            .deleted
            .iter()
            .find(|d| d.name.ends_with(".manifest.json"))
            .unwrap()
            .reason;
        assert!(
            manifest_reason.contains("manifest without a blob"),
            "{manifest_reason}"
        );
    }

    /// P5.6: the persisted chat model (`chat_model.json`) lives in the same directory as the
    /// blobs — the sweep matches only `*.slot` / `*.manifest.json`, so it must leave it alone.
    /// A2c: the binary is per profile, so several build trees may be pinned at once. A blob is only
    /// stale when its manifest's build is in **none** of them - a single-value rule would delete the
    /// other build's valid cache (cache loss, not a save). Each row gets its own ctx so the blob names
    /// differ; the build is the only thing the rule under test reads.
    #[test]
    fn a_blob_from_any_pinned_build_survives_and_a_third_one_does_not() {
        let base = TempPath::new("sweep-multi-build");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);

        let pinned = ["b12557-b94959a64", "b12315-dd6b945be"];
        let mut names = Vec::new();
        for (build, ctx) in [
            ("b12557-b94959a64", 4096u64),
            ("b12315-dd6b945be", 2048u64),
            ("b99999-deadbeef", 8192u64),
        ] {
            let mut manifest = honest_manifest(&model);
            manifest.llama_build = build.to_string();
            manifest.ctx_size = ctx;
            manifest.config_key = kv_cache_config_key(
                &manifest.model_path,
                ctx,
                &manifest.cache_type_k,
                &manifest.cache_type_v,
                &manifest.flash_attn,
                &manifest.lora_identity(),
            );
            let name = format!("p0__{}.slot", manifest.config_key);
            plant_blob(&dir, &name, 1024);
            plant_manifest(&dir, &name, &manifest);
            names.push((name, build));
        }

        let known: Vec<String> = pinned.iter().map(|b| b.to_string()).collect();
        let report = store
            .sweep(&SweepPolicy {
                max_age_days: 6,
                current_builds: &known,
            })
            .unwrap();

        for (name, build) in &names {
            let exists = dir.join(name).exists();
            if pinned.contains(build) {
                assert!(exists, "a blob of pinned build {build} must survive");
            } else {
                assert!(
                    !exists,
                    "a blob of build {build} is neither pinned build and must go"
                );
            }
        }
        // only the unpinned build goes - its blob and the sidecar are both reported
        assert_eq!(report.deleted.len(), 2, "{:?}", report.deleted);
    }

    #[test]
    fn the_sweep_ignores_the_persisted_chat_model_file() {
        let base = TempPath::new("sweep-chat-model");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let chat_model = dir.join("chat_model.json");
        fs::write(&chat_model, "{\"alias\": \"modelA\"}").unwrap();

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();

        assert!(
            chat_model.exists(),
            "the sweep must not touch chat_model.json"
        );
        assert!(
            !report.deleted.iter().any(|d| d.name == "chat_model.json"),
            "{:?}",
            report.deleted
        );
    }

    #[test]
    fn an_unparseable_or_unknown_format_manifest_takes_the_blob_and_its_sidecar() {
        let base = TempPath::new("sweep-bad-manifest");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);

        let garbage_name = slot_file_name("p0", "2222222222222222");
        plant_blob(&dir, &garbage_name, 10);
        fs::write(
            dir.join(manifest_file_name(&garbage_name).unwrap()),
            b"this is not even json",
        )
        .unwrap();

        let future_name = slot_file_name("p1", "3333333333333333");
        plant_blob(&dir, &future_name, 10);
        let mut from_the_future = honest_manifest(&model);
        from_the_future.format = KV_CACHE_MANIFEST_FORMAT + 1;
        // the format-99 manifest must otherwise be perfectly valid, so the only rule that can
        // fire is the format check (its key/config still match)
        from_the_future.config_key = kv_cache_config_key(
            &from_the_future.model_path,
            from_the_future.ctx_size,
            &from_the_future.cache_type_k,
            &from_the_future.cache_type_v,
            &from_the_future.flash_attn,
            &from_the_future.lora_identity(),
        );
        let future_sidecar = plant_manifest(&dir, &future_name, &from_the_future);

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert_eq!(report.remaining_blobs, 0, "both entries are untrustworthy");
        // 4 files: two blobs + two sidecars, the sidecars logged as "sidecar of …"
        assert_eq!(report.deleted.len(), 4, "{:?}", report.deleted);
        assert!(
            names(&report)
                .iter()
                .all(|n| n.starts_with("p0__") || n.starts_with("p1__"))
        );
        let reasons: String = report
            .deleted
            .iter()
            .map(|d| d.reason.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        assert!(reasons.contains("not a readable manifest"), "{reasons}");
        assert!(reasons.contains("declares format 2"), "{reasons}");
        assert!(!future_sidecar.exists());
    }

    #[test]
    fn a_blob_from_another_llama_build_is_never_restorable() {
        let base = TempPath::new("sweep-build");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        manifest.llama_build = "b99999-123456789".to_string();
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 10);
        plant_manifest(&dir, &name, &manifest);

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists(), "another build's blob must not survive");
        let reason = &report.deleted[0].reason;
        assert!(reason.contains("b99999-123456789"), "{reason}");
        assert!(reason.contains(TEST_BUILD), "{reason}");
        assert!(!report.build_rule_skipped);
    }

    #[test]
    fn an_unknown_current_build_skips_the_build_rule_instead_of_deleting_everything() {
        let base = TempPath::new("sweep-build-unknown");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        manifest.llama_build = "b99999-123456789".to_string();
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 10);
        plant_manifest(&dir, &name, &manifest);

        let report = store.sweep(&sweep_policy(&[])).unwrap();
        assert!(
            blob.exists(),
            "with no build to compare against, the sweep must keep, not clear the store"
        );
        assert!(report.deleted.is_empty(), "{:?}", report.deleted);
        assert!(report.build_rule_skipped);
        assert!(
            report.summary_line().contains("llama_build rule skipped"),
            "{}",
            report.summary_line()
        );
    }

    #[test]
    fn a_missing_or_changed_model_file_deletes_the_entry() {
        // the model file is gone
        let base = TempPath::new("sweep-model-gone");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let model = write_model(base.path(), 8192);
        let (blob, _) = plant_valid_entry(&store.dir().to_path_buf(), "p0", &model);
        fs::remove_file(&model).unwrap();
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0].reason.contains("is gone"),
            "{:?}",
            report.deleted
        );

        // the weights changed size
        let base = TempPath::new("sweep-model-size");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let model = write_model(base.path(), 8192);
        let (blob, _) = plant_valid_entry(&store.dir().to_path_buf(), "p0", &model);
        fs::write(&model, vec![b'y'; 9000]).unwrap();
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0].reason.contains("8192 -> 9000 bytes"),
            "{:?}",
            report.deleted
        );

        // same size, new mtime — recorded honestly, then falsified by rewriting in place
        let base = TempPath::new("sweep-model-mtime");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let model = write_model(base.path(), 8192);
        let (blob, _) = plant_valid_entry(&store.dir().to_path_buf(), "p0", &model);
        let file = OpenOptions::new().write(true).open(&model).unwrap();
        file.set_modified(SystemTime::now() + std::time::Duration::from_secs(3600))
            .unwrap();
        drop(file);
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0].reason.contains("mtime changed"),
            "{:?}",
            report.deleted
        );
    }

    #[test]
    fn a_manifest_lying_about_itself_or_its_file_name_is_corrupt() {
        // config_key does not match the manifest's own fields
        let base = TempPath::new("sweep-lie-fields");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        manifest.config_key = "dead000000000001".to_string();
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 10);
        plant_manifest(&dir, &name, &manifest);
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0]
                .reason
                .contains("does not match its own fields"),
            "{:?}",
            report.deleted
        );

        // internally consistent manifest, but filed under a different key — unreachable garbage
        let base = TempPath::new("sweep-lie-name");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let manifest = honest_manifest(&model);
        let wrong_name = slot_file_name("p0", "4444444444444444");
        let blob = plant_blob(&dir, &wrong_name, 10);
        plant_manifest(&dir, &wrong_name, &manifest);
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0]
                .reason
                .contains("disagrees with the manifest config_key"),
            "{:?}",
            report.deleted
        );

        // a name this gateway would never write, with an otherwise-valid manifest behind it
        let base = TempPath::new("sweep-lie-shape");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let manifest = honest_manifest(&model);
        let blob = plant_blob(&dir, "my_backup.slot", 10);
        fs::write(
            dir.join("my_backup.manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        assert!(
            report.deleted[0]
                .reason
                .contains("this gateway never writes such a name"),
            "{:?}",
            report.deleted
        );
    }

    /// backdate a blob's mtime so the age rule has something real to measure
    fn age_blob(blob: &Path, days: i64) {
        let file = OpenOptions::new().write(true).open(blob).unwrap();
        let when = SystemTime::now() - std::time::Duration::from_secs(86_400 * days as u64);
        file.set_modified(when).unwrap();
    }

    fn utc_days_ago(days: i64) -> chrono::DateTime<chrono::Utc> {
        chrono::Utc::now() - chrono::Duration::days(days)
    }

    #[test]
    fn the_age_rule_measures_the_time_since_last_use_not_since_creation() {
        // old blob, recent last_used_at → used lately, stays
        let base = TempPath::new("sweep-age-used-recently");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let (blob, _) = plant_valid_entry(&dir, "p0", &model);
        age_blob(&blob, 30);
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(blob.exists(), "a restored entry is young, not 30 days old");
        assert!(report.deleted.is_empty(), "{:?}", report.deleted);

        // blob old **and** last_used_at long past → idle past the limit; a fresh blob mtime alone
        // would shield it (max(mtime, last_used_at) is the point of the rule)
        let base = TempPath::new("sweep-age-stale-use");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        manifest.last_used_at = utc_days_ago(30);
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 10);
        plant_manifest(&dir, &name, &manifest);
        age_blob(&blob, 30);
        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert!(!blob.exists());
        let reason = &report.deleted[0].reason;
        assert!(reason.contains("unused for 30 days"), "{reason}");
        assert!(reason.contains("limit 6 days"), "{reason}");

        // a one-day-old entry with max_age_days = 0 goes (the flag means exactly this)
        let base = TempPath::new("sweep-age-zero");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut manifest = honest_manifest(&model);
        manifest.last_used_at = utc_days_ago(1);
        let name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &name, 4096);
        plant_manifest(&dir, &name, &manifest);
        age_blob(&blob, 1);
        let report = store
            .sweep(&SweepPolicy {
                max_age_days: 0,
                current_builds: &[TEST_BUILD.to_owned()],
            })
            .unwrap();
        assert!(
            !blob.exists(),
            "an age limit of 0 days deletes any entry older than a second"
        );
        assert_eq!(report.remaining_blobs, 0);
    }

    #[test]
    fn the_sidecar_of_a_deleted_blob_is_counted_once_and_the_summary_adds_up() {
        let base = TempPath::new("sweep-summary");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        // two valid entries (p0, p2)
        plant_valid_entry(&dir, "p0", &model);
        plant_valid_entry(&dir, "p2", &model);
        // one manifest-only entry (deleted, with its sidecar) → 2 files
        let doomed_name = slot_file_name("p1", "5555555555555555");
        plant_blob(&dir, &doomed_name, 2048);
        let doomed_sidecar = dir.join(manifest_file_name(&doomed_name).unwrap());
        fs::write(&doomed_sidecar, b"{}").unwrap();

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        assert_eq!(report.remaining_blobs, 2);
        assert_eq!(report.remaining_bytes, 8192);
        assert_eq!(report.deleted.len(), 2, "{:?}", report.deleted);
        assert_eq!(report.remaining_by_stem.len(), 2);
        let line = report.summary_line();
        println!("{line}");
        assert!(line.contains("deleted 2 file(s)"), "{line}");
        assert!(line.contains("2 blob(s) / 8192 B remaining"), "{line}");
        assert!(line.contains("p0: 1, p2: 1"), "{line}");
        let sidecar_reason = report
            .deleted
            .iter()
            .find(|d| d.name.ends_with(".manifest.json"))
            .map(|d| d.reason.clone())
            .unwrap();
        assert!(
            sidecar_reason.starts_with("sidecar of 'p1__"),
            "{sidecar_reason}"
        );
    }

    #[test]
    fn the_sweep_ignores_everything_that_is_neither_blob_nor_sidecar() {
        let base = TempPath::new("sweep-ignores");
        let store = KvCacheStore::open(&base.join("kv")).unwrap();
        let dir = store.dir().to_path_buf();
        // the lock, a half-written sidecar tmp (the §8 write protocol's crash leftover), a
        // non-UTF-8 name, and a blob-shaped file without any claim to be one
        fs::write(dir.join("X.manifest.json.tmp"), b"half written").unwrap();
        fs::write(
            dir.join(OsStr::from_bytes(b"ba\xffd.slot")),
            b"non-utf8 name",
        )
        .unwrap();
        let model = write_model(base.path(), 8192);
        let (blob, sidecar) = plant_valid_entry(&dir, "p0", &model);

        let report = store
            .sweep(&sweep_policy(&[TEST_BUILD.to_owned()]))
            .unwrap();
        // the non-UTF-8 blob has no readable manifest → gone as "no manifest"; its sidecar name
        // does not exist, nothing else goes; the .tmp and the lock stay (not in any rule)
        assert_eq!(report.remaining_blobs, 1, "{:?}", report.deleted);
        assert!(blob.exists() && sidecar.exists());
        assert!(dir.join("X.manifest.json.tmp").exists());
        assert!(dir.join(KV_CACHE_LOCK_FILE_NAME).exists());
        assert_eq!(
            report.deleted.len(),
            1,
            "only the non-UTF-8 blob goes: {:?}",
            report.deleted
        );
        assert!(
            report.deleted[0].reason.contains("never restorable"),
            "{:?}",
            report.deleted
        );
    }

    // -----------------------------------------------------------------------
    // the §8 manifest write protocol (phase 3.3a)
    // -----------------------------------------------------------------------

    #[test]
    fn write_manifest_atomic_lands_the_sidecar_and_leaves_no_tmp_behind() {
        let base = TempPath::new("manifest-write");
        let store = KvCacheStore::open(base.path()).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let manifest = honest_manifest(&model);
        let blob_name = slot_file_name("p0", &manifest.config_key);

        let final_path = write_manifest_atomic(&dir, &blob_name, &manifest).unwrap();
        assert_eq!(
            final_path,
            dir.join(manifest_file_name(&blob_name).unwrap()),
            "the rename lands on the documented sidecar name"
        );
        assert!(final_path.is_file(), "{final_path:?}");
        assert!(
            !dir.join(format!(
                "{}{}{}",
                blob_name, KV_CACHE_MANIFEST_SUFFIX, ".tmp"
            ))
            .exists(),
            "no .tmp leftover"
        );
        // the landed manifest round-trips to what was written
        let landed: KvCacheManifest =
            serde_json::from_slice(&fs::read(&final_path).unwrap()).unwrap();
        assert_eq!(landed, manifest);
    }

    #[test]
    fn write_manifest_atomic_replaces_an_existing_sidecar() {
        let base = TempPath::new("manifest-replace");
        let store = KvCacheStore::open(base.path()).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let mut old = honest_manifest(&model);
        old.n_tokens = 42;
        let mut new = honest_manifest(&model);
        new.n_tokens = 43;
        let blob_name = slot_file_name("p0", &new.config_key);
        plant_manifest(&dir, &blob_name, &old);

        write_manifest_atomic(&dir, &blob_name, &new).unwrap();

        let landed: KvCacheManifest = serde_json::from_slice(
            &fs::read(dir.join(manifest_file_name(&blob_name).unwrap())).unwrap(),
        )
        .unwrap();
        assert_eq!(landed.n_tokens, 43, "the rename replaced the old sidecar");
    }

    #[test]
    fn remove_manifest_if_present_removes_only_the_sidecar_and_tolerates_absence() {
        let base = TempPath::new("manifest-remove");
        let store = KvCacheStore::open(base.path()).unwrap();
        let dir = store.dir().to_path_buf();
        let model = write_model(base.path(), 8192);
        let manifest = honest_manifest(&model);
        let blob_name = slot_file_name("p0", &manifest.config_key);
        let blob = plant_blob(&dir, &blob_name, 16);
        let sidecar = plant_manifest(&dir, &blob_name, &manifest);

        remove_manifest_if_present(&dir, &blob_name).unwrap();
        assert!(!sidecar.exists(), "the sidecar went");
        assert!(blob.exists(), "the blob is untouched");

        // a second call on the now-absent sidecar is not an error
        remove_manifest_if_present(&dir, &blob_name).unwrap();
        // a name with no sidecar at all is tolerated too
        remove_manifest_if_present(&dir, "p9__0000000000000000.slot").unwrap();
    }

    // --- 3.4: the §13 pre-save gate and the post-save LRU eviction -------------

    /// A sparse blob: `set_len` reserves the apparent size without writing it, so the
    /// GiB-scale entries the eviction tests need land in microseconds.
    fn plant_sparse_blob(dir: &Path, name: &str, size_bytes: u64) -> PathBuf {
        let blob = dir.join(name);
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&blob)
            .unwrap();
        file.set_len(size_bytes).unwrap();
        blob
    }

    /// A valid entry whose `last_used_at` (the LRU key under test) is `used` and whose blob
    /// is the sparse `size_bytes`.
    fn plant_dated_entry(
        dir: &Path,
        stem: &str,
        model: &Path,
        used: chrono::DateTime<chrono::Utc>,
        size_bytes: u64,
    ) -> String {
        let mut manifest = honest_manifest(model);
        manifest.saved_at = used;
        manifest.last_used_at = used;
        let name = slot_file_name(stem, &manifest.config_key);
        plant_sparse_blob(dir, &name, size_bytes);
        plant_manifest(dir, &name, &manifest);
        name
    }

    /// Push a file's mtime back to `secs` since the epoch — the §13 age fallback under test.
    fn set_mtime(path: &Path, secs: i64) {
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let times = [libc::timeval {
            tv_sec: secs,
            tv_usec: 0,
        }; 2];
        assert_eq!(
            unsafe { libc::utimes(c_path.as_ptr(), times.as_ptr()) },
            0,
            "utimes"
        );
    }

    #[test]
    fn the_pre_save_gate_needs_a_full_gib_free_after_the_reserve() {
        // 100 GiB disk, 14 GiB free → 10 GiB reserve → 4 GiB for the cache: yes
        assert!(pre_save_space_ok(&ext4(100, 14)));
        // 11 GiB free → 10 GiB reserve → exactly 1 GiB: the gate is `>=`, so yes
        assert!(pre_save_space_ok(&ext4(100, 11)));
        // 10.5 GiB free → 0.5 GiB for the cache: no
        assert!(!pre_save_space_ok(&fs_report(
            MAGIC_EXT,
            100 * GIB,
            10_500 * 1024 * 1024
        )));
        // an exhausted disk budgets 0: no
        assert!(!pre_save_space_ok(&ext4(100, 3)));
    }

    #[test]
    fn enforce_budget_evicts_oldest_last_use_first_and_never_the_just_written() {
        // assumes the test filesystem leaves at least 1 GiB free after its reserve, so
        // `effective_budget_gib(1)` is 1 GiB (this machine: hundreds of GiB)
        let base = TempPath::new("budget-evict");
        fs::create_dir_all(base.path()).unwrap();
        let dir = base.path().to_path_buf();
        let model = write_model(base.path(), 8192);
        let now = chrono::Utc::now();
        let day = chrono::Duration::days(1);
        let a = plant_dated_entry(&dir, "p0", &model, now - day * 3, 2 * GIB);
        let b = plant_dated_entry(&dir, "p1", &model, now - day * 2, 2 * GIB);
        let c = plant_dated_entry(&dir, "p2", &model, now - day, 2 * GIB);
        let d = plant_dated_entry(&dir, "p3", &model, now, 2 * GIB);

        let report = enforce_budget(&dir, 1, &d).unwrap();
        assert_eq!(
            report
                .deleted
                .iter()
                .map(|e| e.file_name.as_str())
                .collect::<Vec<_>>(),
            vec![a.as_str(), b.as_str(), c.as_str()],
            "the oldest `last_used_at` goes first; the just-written one is excluded even though it alone is over budget"
        );
        assert!(dir.join(&d).exists(), "the just-written blob survives");
        assert!(!dir.join(&a).exists() && !dir.join(&b).exists() && !dir.join(&c).exists());
        assert!(
            !dir.join(manifest_file_name(&a).unwrap()).exists(),
            "sidecars go with blobs"
        );
        assert_eq!(report.budget_bytes, GIB);
        assert_eq!(report.total_bytes_before, 8 * GIB);
        assert_eq!(report.total_bytes_after(), 2 * GIB);
        // the report carries the manifest facts for the log line
        assert_eq!(report.deleted[0].profile.as_deref(), Some("default"));
        assert_eq!(report.deleted[0].n_tokens, Some(4096));
        assert!(report.deleted[0].display_age(now).ends_with("days"));
        let line = report.summary_line();
        println!("{line}");
        assert!(line.contains("evicted 3 file(s)"), "{line}");
        assert!(line.contains("8.0 GiB -> 2.0 GiB"), "{line}");
    }

    #[test]
    fn enforce_budget_does_nothing_within_the_budget() {
        let base = TempPath::new("budget-within");
        fs::create_dir_all(base.path()).unwrap();
        let dir = base.path().to_path_buf();
        let model = write_model(base.path(), 8192);
        let now = chrono::Utc::now();
        let a = plant_dated_entry(&dir, "p0", &model, now - chrono::Duration::days(2), GIB);
        let d = plant_dated_entry(&dir, "p3", &model, now, GIB);

        let report = enforce_budget(&dir, 4, &d).unwrap();
        assert!(report.deleted.is_empty(), "{:?}", report.deleted);
        assert_eq!(report.total_bytes_before, 2 * GIB);
        assert!(dir.join(&a).exists() && dir.join(&d).exists());
        let line = report.summary_line();
        println!("{line}");
        assert!(line.contains("nothing evicted"), "{line}");
    }

    #[test]
    fn a_vanished_oldest_entry_is_skipped_and_the_next_oldest_goes() {
        // the delete race, made deterministic: the oldest entry is gone (deleted by
        // somebody else) before the pass starts — the re-scan simply does not see it
        let base = TempPath::new("budget-race");
        fs::create_dir_all(base.path()).unwrap();
        let dir = base.path().to_path_buf();
        let model = write_model(base.path(), 8192);
        let now = chrono::Utc::now();
        let day = chrono::Duration::days(1);
        let a = plant_dated_entry(&dir, "p0", &model, now - day * 3, 2 * GIB);
        let b = plant_dated_entry(&dir, "p1", &model, now - day * 2, 2 * GIB);
        let d = plant_dated_entry(&dir, "p3", &model, now, 2 * GIB);
        delete_blob_and_manifest(&dir, &a).unwrap();

        let report = enforce_budget(&dir, 1, &d).unwrap();
        assert_eq!(report.deleted.len(), 1, "{:?}", report.deleted);
        assert_eq!(
            report.deleted[0].file_name, b,
            "the next-oldest goes, the race converges"
        );
        assert!(dir.join(&d).exists());
    }

    #[test]
    fn a_manifest_less_blob_uses_its_mtime_as_the_lru_key() {
        let base = TempPath::new("budget-fallback");
        fs::create_dir_all(base.path()).unwrap();
        let dir = base.path().to_path_buf();
        let model = write_model(base.path(), 8192);
        let now = chrono::Utc::now();
        // the orphan (no sidecar) is older by mtime than the dated entry's `last_used_at`
        let orphan = plant_sparse_blob(&dir, "p9__0000000000000000.slot", 2 * GIB);
        set_mtime(&orphan, 1_700_000_000);
        let d = plant_dated_entry(&dir, "p3", &model, now - chrono::Duration::days(1), 2 * GIB);

        let report = enforce_budget(&dir, 1, &d).unwrap();
        assert_eq!(report.deleted.len(), 1, "{:?}", report.deleted);
        assert_eq!(
            report.deleted[0].file_name,
            orphan.file_name().unwrap().to_string_lossy().into_owned(),
            "the mtime fallback orders the orphan first"
        );
        // a manifest-less entry is reported without the manifest facts
        assert!(report.deleted[0].profile.is_none());
        assert!(report.deleted[0].n_tokens.is_none());
        assert!(report.deleted[0].display_age(now).ends_with("days"));
        assert!(dir.join(&d).exists());
    }
}
