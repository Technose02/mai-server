//! Drop a model's page cache right before the memory guard reads `MemFree`.
//!
//! Why this exists: on this box the guard's big-agent tier is `MemFree`, and the thing that makes
//! `MemFree` small is usually **the model file itself**. An `mmap` (or `cpu-moe`) run reads the GGUF
//! through the page cache and the pages stay there — measured 2026-11-14: one `-lowram` run left
//! **80.9 GiB of 124.9 GiB in `Cached`**, `MemFree` 36.1 GiB, `MemAvailable` 118.5 GiB. The next
//! start of a big agent was then refused by a number that was 90 % its own cache, with a hint telling
//! a human to run `./dropfile` — which the *scripts* have always done as preflight
//! (`llama_serve.sh:125`) and the gateway never did (D58).
//!
//! `llama.cpp` cannot do this for itself, and the gateway is the only place that knows the moment it
//! is safe: the previous backend has just been stopped (its port is free), so no live `GTT`/userptr
//! mapping is still backed by these pages. Evicting them earlier — while an `mmap` model is running —
//! is exactly the `amdgpu_vm_validate()` failure this project has paid for twice, so it must happen
//! here, after the stop and before the spawn, and nowhere else.
//!
//! What it costs: the pages are clean file-backed pages, so nothing is lost — the load re-reads them
//! from disk, which it does anyway. What it buys: `MemFree` reflects the truth instead of the last
//! model's leftovers.

use std::path::{Path, PathBuf};

/// Expand a GGUF path into the shard files that exist on disk.
///
/// Split shards are named `...-00002-of-00004.gguf`; dropping only the file the config names would
/// reclaim ~10 MB (shard 1 of the 104 GiB model is 10 MB) and is worse than useless. A path that is
/// not part of a split stays itself. Missing members are skipped: a stale config must not panic here.
pub fn shard_set(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let Some(stem) = name.strip_suffix(".gguf") else {
        return existing(path).into_iter().collect();
    };

    // prefix-00002-of-00004 -> ("prefix", 2, 4, 5)
    let Some((head, total)) = stem.rsplit_once("-of-") else {
        return existing(path).into_iter().collect();
    };
    let Some((prefix, index)) = head.rsplit_once('-') else {
        return existing(path).into_iter().collect();
    };
    let (Ok(_), Ok(total), true) = (
        index.parse::<u32>(),
        total.parse::<u32>(),
        !index.is_empty() && index.chars().all(|c| c.is_ascii_digit()),
    ) else {
        return existing(path).into_iter().collect();
    };
    if total < 2 || total > 1024 {
        return existing(path).into_iter().collect();
    }

    let width = index.len();
    (1..=total)
        .map(|n| {
            let dir = path.parent().unwrap_or(Path::new("."));
            dir.join(format!(
                "{prefix}-{:0width$}-of-{:0width$}.gguf",
                n,
                total,
                width = width
            ))
        })
        .filter(|candidate| candidate.is_file())
        .collect()
}

fn existing(path: &Path) -> Option<PathBuf> {
    path.is_file().then(|| path.to_path_buf())
}

/// Every `*.gguf` file that some **running** process currently has mapped.
///
/// Why this exists: the sweep drops the *whole catalogue's* pages, and a second gateway on this box can
/// be serving one of those models right now — production runs from its own checkout (`AGENTS.md` §3),
/// and `run_*.sh` can be started in any terminal. In `cpu-moe` the expert bytes live in the page cache
/// and are mapped into the process (dropping them is a re-read on every fault, minutes of decode), and
/// in `mmap` the weights *are* device userptr pages, where eviction is the `amdgpu_vm_validate()`
/// failure this project paid for twice. Dropping a page nobody is using is free; dropping one under a
/// live mapping is at best a stall and at worst a lost device. So: never drop a file that is mapped.
///
/// Read from `/proc/<pid>/maps`; unreadable processes (another user, a kernel thread) are skipped, and
/// a path is reported only when it still resolves, so the comparison is against canonical paths — the
/// same form `load_profiles` (D41) puts into an agent's configuration.
pub fn mapped_model_files() -> Vec<PathBuf> {
    let mut mapped: Vec<PathBuf> = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return mapped;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(maps) = std::fs::read_to_string(entry.path().join("maps")) else {
            continue;
        };
        for line in maps.lines() {
            let Some(path) = line.split_whitespace().last() else {
                continue;
            };
            if !path.ends_with(".gguf") {
                continue;
            }
            // a mapped path may carry " (deleted)" or be a device-inode without a path
            let path = Path::new(path);
            if let Ok(canonical) = std::fs::canonicalize(path)
                && !mapped.contains(&canonical)
            {
                mapped.push(canonical);
            }
        }
    }
    mapped
}

/// `posix_fadvise(POSIX_FADV_DONTNEED)` on every existing shard of every path.
///
/// Returns `(files_dropped, files_failed, files_left_mapped)`. Never fails the spawn: this is an
/// optimisation of the guard's *input*, and a boot from disk is always still allowed. A file that some
/// process has mapped is **kept** (see [`mapped_model_files`]) — that is the difference between a sweep
/// and pulling the floor out from under a live backend.
pub fn drop_page_cache(paths: &[&str]) -> (usize, usize, usize) {
    let mut dropped = 0;
    let mut failed = 0;
    let mut mapped = 0;
    let in_use = mapped_model_files();
    for path in paths {
        for shard in shard_set(Path::new(path)) {
            if in_use.contains(&shard) {
                mapped += 1;
                continue;
            }
            match std::fs::File::open(&shard) {
                Ok(file) => {
                    use std::os::unix::io::AsRawFd;
                    // SAFETY: `file` owns a valid descriptor for the duration of the call; the
                    // offset/length 0 mean "the whole file" and DONTNEED only drops clean pages.
                    let rc = unsafe {
                        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                    };
                    if rc == 0 {
                        dropped += 1;
                    } else {
                        failed += 1;
                    }
                }
                Err(_) => failed += 1,
            }
        }
    }
    (dropped, failed, mapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mai-pagecache-{label}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_split_model_expands_to_its_whole_shard_set() {
        let dir = tempdir("split");
        for n in 1..=4 {
            std::fs::write(dir.join(format!("M-{n:05}-of-00004.gguf")), b"x").unwrap();
        }
        let set = shard_set(&dir.join("M-00002-of-00004.gguf"));
        assert_eq!(set.len(), 4, "all shards, not just the one named: {set:?}");
        assert!(set[0].ends_with("M-00001-of-00004.gguf"));
        assert!(set[3].ends_with("M-00004-of-00004.gguf"));
    }

    #[test]
    fn a_missing_shard_is_skipped_and_a_plain_file_stays_itself() {
        let dir = tempdir("plain");
        std::fs::write(dir.join("solo.gguf"), b"x").unwrap();
        assert_eq!(shard_set(&dir.join("solo.gguf")).len(), 1);

        // shards 2 and 3 absent: only the existing ones are returned, no panic
        std::fs::write(dir.join("P-00001-of-00003.gguf"), b"x").unwrap();
        assert_eq!(shard_set(&dir.join("P-00001-of-00003.gguf")).len(), 1);

        // a path outside a split and a file that does not exist
        assert!(shard_set(&dir.join("nope.gguf")).is_empty());
        assert!(shard_set(&dir.join("weird-of-name.gguf")).is_empty());
    }

    #[test]
    fn dropping_the_cache_of_a_real_file_succeeds_and_ignores_the_rest() {
        let dir = tempdir("drop");
        let model = dir.join("D-00001-of-00002.gguf");
        std::fs::write(&model, vec![b'q'; 4096]).unwrap();
        std::fs::read(&model).unwrap(); // get it into the page cache first

        let (dropped, failed, mapped) =
            drop_page_cache(&[model.to_str().unwrap(), "/nonexistent/model.gguf"]);
        assert_eq!(dropped, 1, "the existing shard is dropped");
        assert_eq!(
            failed, 0,
            "a path that is not on disk is skipped by `shard_set`, not counted as a failure — \
             the spawn reports a missing model itself"
        );
        assert_eq!(mapped, 0, "nothing maps it");
    }

    /// The sweep must never evict a page under a live mapping (a second gateway can be serving one of
    /// these very files: `cpu-moe` keeps its experts mapped, and `mmap` weights *are* device userptr
    /// pages, where eviction is the `amdgpu_vm_validate()` failure this project paid for twice).
    #[test]
    fn a_file_some_process_has_mapped_is_detected_and_kept() {
        let dir = tempdir("mapped");
        let model = dir.join("mapped.gguf");
        std::fs::write(&model, vec![b'm'; 4096]).unwrap();
        let file = std::fs::File::open(&model).unwrap();

        // map it read-only for the duration of this test: from here on /proc/self/maps names it
        let length = 4096usize;
        let address = unsafe {
            use std::os::unix::io::AsRawFd;
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(address, libc::MAP_FAILED, "mmap of the temp file failed");

        let detected = mapped_model_files();
        let canonical = std::fs::canonicalize(&model).unwrap();
        assert!(
            detected.contains(&canonical),
            "a mapped .gguf must be visible in /proc/<pid>/maps: {detected:?}"
        );
        let (dropped, _failed, mapped) = drop_page_cache(&[model.to_str().unwrap()]);
        assert_eq!(dropped, 0, "a mapped file is never dropped");
        assert_eq!(mapped, 1, "and it is reported as kept");

        unsafe { libc::munmap(address, length) };
    }
}
