//! The KV-cache **store**: the directory blobs will live in, the lock that keeps a second gateway
//! out of it, and the report of the filesystem underneath it.
//!
//! Phase **2.2** of `docs/kv-cache-profiles.md` §11 — deliberately the *only* thing this module
//! does. It creates one directory, holds one `flock`, and measures one `statfs`. It does not scan,
//! sweep, name, write or delete a single blob (2.3-2.5, phase 3), and nothing here changes what the
//! spawned `llama-server` is asked to do (`--slot-save-path` arrives in 2.4).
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

use std::{
    error::Error,
    ffi::{CString, OsStr},
    fmt,
    fs::{self, File, OpenOptions},
    io,
    os::unix::{ffi::OsStrExt, fs::OpenOptionsExt, io::AsRawFd},
    path::{Path, PathBuf},
};

/// Name of the instance lock inside the cache directory. A dot-file on purpose: the 2.3 sweep will
/// walk `*.slot` and must never consider the lock an orphaned blob.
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

/// `statfs(2)` on a path that must exist.
fn statfs(path: &Path) -> io::Result<FsReport> {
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

    /// The canonical directory path. From 2.4 this is what `--slot-save-path` will be given.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn fs(&self) -> &FsReport {
        &self.fs
    }
}

// ---------------------------------------------------------------------------
// the outcome of one startup
// ---------------------------------------------------------------------------

/// What phase 2.2 produced for this run. `Ready` means the directory and the lock are usable —
/// it does **not** mean anything is saved yet: writing starts with `--slot-save-path` (2.4) and the
/// save/restore calls (phase 3).
#[derive(Debug)]
pub enum KvCacheStoreStatus {
    /// `--kv-cache-persistence-location none`: nothing was created, nothing is locked, the
    /// operator asked for no persistence.
    NotConfigured,
    /// A location was configured but this run cannot use it (unwritable path, a second instance
    /// holding `.lock`, …). Persistence is off **for this run**; the gateway serves models anyway.
    Unavailable { location: PathBuf, reason: String },
    /// Directory exists and is locked by this process.
    Ready(KvCacheStore),
}

impl KvCacheStoreStatus {
    /// Run phase 2.2 for the configured location (`None` = disabled = [`Self::NotConfigured`]).
    pub fn open(location: Option<&Path>) -> Self {
        let Some(location) = location else {
            return Self::NotConfigured;
        };
        match KvCacheStore::open(location) {
            Ok(store) => Self::Ready(store),
            Err(error) => Self::Unavailable {
                // the *directory* is what the operator configured and what the policy line names;
                // the reason carries the exact file that refused us (e.g. `'<dir>/.lock'`)
                location: location.to_path_buf(),
                reason: error.to_string(),
            },
        }
    }

    /// The open store, if there is one. This is what step 2.4 will read `dir()` from.
    pub fn store(&self) -> Option<&KvCacheStore> {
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
mod kv_cache_store_tests {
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
        let status = KvCacheStoreStatus::Ready(KvCacheStore {
            dir: PathBuf::from("/run/gw/kv"),
            _instance_lock: File::open("/dev/null").unwrap(),
            fs: fs_report(MAGIC_TMPFS, 64 * GIB, 60 * GIB),
        });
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
        let status = KvCacheStoreStatus::Ready(KvCacheStore {
            dir: PathBuf::from("/data0/kv"),
            _instance_lock: File::open("/dev/null").unwrap(),
            fs: ext4(100, 14),
        });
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
}
