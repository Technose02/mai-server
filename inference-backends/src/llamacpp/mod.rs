//! The `llama-server` backend: command line, child process, readiness detection.
//!
//! A process counts as ready when its stderr contains `listening on http`; until then the
//! gateway only knows it is `Starting`. The child is spawned with `kill_on_drop`, so a panic in
//! the owning task terminates it — which also means the state machine must be told; see
//! `managed_process`.
//!
//! Nothing here decides *whether* to restart; that is `LlamaCppConfigArgs::group_key`'s job.

use managed_process::{BackendController, ProcessProtocol, RunBackendProcess};
use std::process::Stdio;
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
    spawn,
};
use tracing::{error, info, warn};

mod llamacppconfig;
pub use llamacppconfig::{
    ContextSize, LlamaCppConfigArgs, LlamaCppRequestDefaults, LlamaCppRunConfig, OnOffAutoValue,
};

mod loadmode;

/// Drop a model's page cache before the memory guard reads `MemFree` (D58).
pub mod pagecache;
pub use loadmode::LoadMode;

pub type LlamaCppProtocol = ProcessProtocol<LlamaCppRunConfig>;
pub type LlamaCppBackendController = BackendController<LlamaCppRunConfig>;

pub struct LlamaCppBackend {
    pub host: String,
    pub port: u16,
    pub timeout: Option<u16>,
    pub llama_cpp_command: String,
    pub llama_cpp_execdir: String,
    /// Directory the spawned `llama-server` is allowed to write slot KV blobs to
    /// (`--slot-save-path`, design §11 step 3 — phase 2.4). `None` = persistence disabled for
    /// this backend: the flag is not passed and `POST /slots?action=…` answers 501 upstream.
    /// The gateway only ever passes the canonical directory of its KV-cache store, and only
    /// to the **language-model** backend (the embeddings server gets no save path).
    pub slot_save_path: Option<String>,
    /// Headroom the memory guard insists on, in GiB, on top of an agent's declared footprint
    /// (`runtime.memory-gib`). Only consulted for agents that declare one.
    ///
    /// **It has to cover the desktop and the other backend, not just slack.** Measured 2026-11-13: an
    /// 82 GiB agent passed a 8 GiB reserve at 115 GiB `MemFree`, and the 76 GiB upload then competed
    /// with the page cache it was streaming through plus the embeddings backend and the compositor —
    /// `amdgpu_vm_validate() failed`, `vk::Queue::submit: ErrorDeviceLost`, machine frozen. 24 GiB is
    /// the empirically safe floor for a desktop session plus `bge-m3`; raise it with
    /// `--memfree-reserve-gib` on a busy box, lower it only on a headless one.
    pub memfree_reserve_gib: u32,
}

impl LlamaCppBackend {
    /// The `--slot-save-path` argument pair in spawn order, empty when persistence is disabled.
    /// Pure so the construction is unit-testable without spawning a process.
    fn slot_save_path_args(&self) -> Vec<std::ffi::OsString> {
        match &self.slot_save_path {
            Some(path) => vec![
                std::ffi::OsString::from("--slot-save-path"),
                std::ffi::OsString::from(path.as_str()),
            ],
            None => vec![],
        }
    }
}

impl RunBackendProcess for LlamaCppBackend {
    type ProcessConfig = LlamaCppRunConfig;

    fn run_backend_process(
        &self,
        process_config: Self::ProcessConfig,
        cancel_receiver: tokio::sync::oneshot::Receiver<bool>,
        notifier: tokio::sync::mpsc::Sender<ProcessProtocol<Self::ProcessConfig>>,
    ) {
        // prepare llama-cpp-command:
        let mut cmd = Command::new(&self.llama_cpp_command);
        cmd.current_dir(&self.llama_cpp_execdir);

        // set environment variables
        process_config.apply_env(&mut cmd);

        // set params
        cmd.arg("--host");
        cmd.arg(&self.host);

        cmd.arg("--port");
        cmd.arg(self.port.to_string());

        cmd.arg("--threads-http");
        cmd.arg(1.to_string());

        if let Some(timeout) = self.timeout {
            cmd.arg("--timeout");
            cmd.arg(timeout.to_string());
        }

        for arg in self.slot_save_path_args() {
            cmd.arg(arg);
        }

        process_config.apply_args(&mut cmd);

        // A port that is already bound makes llama-server exit with status 1 and (usually) no
        // output at all - indistinguishable from a crash. Say it plainly instead.
        if let Err(error) = std::net::TcpListener::bind((self.host.as_str(), self.port)) {
            error!(
                "refusing to start a backend on {}:{} - the port is already in use ({error}); \
                 another gateway or llama-server is still running",
                self.host, self.port
            );
            tokio::spawn(async move {
                let _ = notifier.send(LlamaCppProtocol::ProcessFinished(None)).await;
            });
            return;
        }

        // Memory guard (fail closed) for agents that declare `runtime.memory-gib`: the gateway is the
        // only thing between a 104 GiB model and a box that will thrash for minutes before failing.
        //
        // Before reading it: a >1/3-of-RAM agent is gated on `MemFree`, and on this box `MemFree` is
        // usually small because of *this model's own file pages* left by the previous `mmap`/`cpu-moe`
        // run (measured 2026-11-14: 80.9 of 124.9 GiB in `Cached`, `MemFree` 36.1, `MemAvailable`
        // 118.5 — the start was refused by a number that was 90 % its own cache). The scripts have
        // always dropped it as preflight (`llama_serve.sh`); the gateway did not (D58). It is safe
        // here and nowhere earlier: the previous backend has been stopped and its port is free (the
        // bind check above passed), so no live userptr mapping is backed by these pages any more.
        let total_gib = mem_total_gib();
        if let (Some(need_gib), Some(total)) = (process_config.args_handle.memory_gib, total_gib) {
            if gate_for(need_gib, total) == "MemFree" {
                let free_before = mem_free_gib();
                let paths = [
                    Some(process_config.args_handle.model_path.clone()),
                    process_config.args_handle.mmproj_path.clone(),
                    process_config.args_handle.model_draft.clone(),
                ];
                let paths: Vec<&str> = paths.iter().filter_map(|p| p.as_deref()).collect();
                let (dropped, failed) = pagecache::drop_page_cache(&paths);
                info!(
                    "memory guard: dropped the page cache of {dropped} model file(s) ({failed} skipped) for '{}' — MemFree {} -> {} GiB",
                    process_config.args_handle.alias,
                    free_before
                        .map(|g| format!("{g:.1}"))
                        .unwrap_or_else(|| "?".to_owned()),
                    mem_free_gib()
                        .map(|g| format!("{g:.1}"))
                        .unwrap_or_else(|| "?".to_owned()),
                );
            }
        }
        info!(
            "memory guard: agent '{}' declares {} GiB, reserve {} GiB",
            process_config.args_handle.alias,
            process_config
                .args_handle
                .memory_gib
                .map(|g| format!("{g}"))
                .unwrap_or_else(|| "no footprint (unguarded)".to_owned()),
            self.memfree_reserve_gib,
        );
        if let Some(need_gib) = process_config.args_handle.memory_gib {
            let (free, available, total) = (mem_free_gib(), mem_available_gib(), mem_total_gib());
            if let (Some(free), Some(available), Some(total)) = (free, available, total) {
                let gate = gate_for(need_gib, total);
                let headroom = if gate == "MemFree" { free } else { available };
                if let Some(shortfall) = shortfall(headroom, need_gib, self.memfree_reserve_gib) {
                    let hint = if gate == "MemFree" {
                        "That is a cold-box agent (> 1/3 of RAM): drop the page cache (posix_fadvise DONTNEED on the model files) or boot fresh."
                    } else {
                        "Free memory or stop another backend."
                    };
                    error!(
                        "refusing to start '{}': it declares {need_gib} GiB resident + {} GiB reserve, but {gate} is only {headroom:.1} GiB (short by {shortfall:.1} GiB; MemFree {free:.1}, MemAvailable {available:.1}, MemTotal {total:.0}). {hint}",
                        process_config.args_handle.alias,
                        self.memfree_reserve_gib,
                    );
                    tokio::spawn(async move {
                        let _ = notifier.send(LlamaCppProtocol::ProcessFinished(None)).await;
                    });
                    return;
                }
                info!(
                    "memory guard: '{}' needs {need_gib} GiB + {} GiB reserve; {gate} {headroom:.1} GiB - ok",
                    process_config.args_handle.alias, self.memfree_reserve_gib
                );
                // A cold-box agent (>1/3 of RAM) that only passes because the reserve is small is
                // exactly the shape that lost the device on 2026-11-13: it passed at 115 GiB MemFree
                // with an 8 GiB reserve and the 76 GiB upload killed the session. Say it once, so a
                // later freeze has its explanation in this log instead of in a post-mortem.
                if gate == "MemFree" && self.memfree_reserve_gib < DESKTOP_RESERVE_GIB {
                    warn!(
                        "memory guard: '{}' declares {need_gib} GiB (> 1/3 of RAM) and passes only with a {} GiB reserve, which is below the {} GiB measured safe for a desktop + embeddings session. An mmap upload this size loses the Vulkan device when the loader competes with the page cache (measured: device lost at 115 GiB MemFree with an 8 GiB reserve, 2026-11-13). A `load-mode: mlock` agent cannot lose validation; a cpu-moe (`-lowram`) agent does not upload the experts at all.",
                        process_config.args_handle.alias,
                        self.memfree_reserve_gib,
                        DESKTOP_RESERVE_GIB
                    );
                }
            }
        }
        if let (Some(available_gib), Some(free_gib)) = (mem_available_gib(), mem_free_gib()) {
            info!(
                "spawning backend with {available_gib:.1} GiB available ({free_gib:.1} GiB actually free)"
            );
        }

        // provide std-streams
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        cmd.kill_on_drop(true);

        // spawn process
        info!("spawning llama-server with command: {:#?}", cmd);
        let mut proc_handle = cmd.spawn().unwrap();

        // spawn std-out observing task
        let stdout = proc_handle.stdout.take().unwrap();
        spawn(async move {
            let mut outlines = BufReader::new(stdout).lines();
            loop {
                if let Ok(Some(outline)) = outlines.next_line().await {
                    info!("llama-server [stdout]: {outline}");
                }
            }
        });

        // spawn std-err observing task
        let stderr = proc_handle.stderr.take().unwrap();
        let notifier_cloned = notifier.clone();
        spawn(async move {
            let mut errlines = BufReader::new(stderr).lines();
            loop {
                if let Ok(Some(errline)) = errlines.next_line().await {
                    info!("llama-server [stderr]: {errline}");
                    if errline.contains("listening on http") {
                        notifier_cloned
                            .send(LlamaCppProtocol::ProcessStarted)
                            .await
                            .unwrap();
                    }
                }
            }
        });

        spawn(async move {
            tokio::select! {
                s = proc_handle.wait() => {
                    let exit_status = s.unwrap();
                    if exit_status.success() {
                        info!("llama-cpp-process ended successfully");
                        notifier.send(LlamaCppProtocol::ProcessFinished(None)).await.unwrap();
                    } else {
                        error!("llama-cpp-process ended unsuccessfully with error exit_status {exit_status}");
                        notifier.send(LlamaCppProtocol::ProcessFinished(Some(exit_status))).await.unwrap();
                    }
                },
                _ = cancel_receiver => {
                    info!("killing llama-cpp-process");
                    proc_handle.kill().await.unwrap();
                    notifier.send(LlamaCppProtocol::ProcessFinished(None)).await.unwrap();
                }
            }
        });
    }
}

/// Why an agent's declared footprint does not fit, or `None` when it does.
///
/// Deliberately keyed on **MemFree**, not `MemAvailable`: on a unified-memory APU the device-visible
/// memory (GTT) is carved out of *physically free* pages, and the amdgpu allocator does not reclaim
/// the model's page cache to satisfy it. Measured on this box: a 32 GiB device allocation failed
/// while `MemAvailable` reported 105 GB and only 6.8 GB were actually free.
/// The reserve a **>1/3-of-RAM** agent was measured to need: a desktop session plus the embeddings
/// backend. 24 was set by `7e3afc8` after the 2026-11-13 06:35 freeze (an 88 GiB `mmap` agent passed
/// at 115 GiB MemFree with an 8 GiB reserve and lost the device during its upload). It is no longer the
/// default — the operator lowered it to 8 (D57) — so it survives only as the warn threshold above.
const DESKTOP_RESERVE_GIB: u32 = 24;

fn gate_for(need_gib: u32, mem_total_gib: f64) -> &'static str {
    if need_gib as f64 > mem_total_gib / 3.0 { "MemFree" } else { "MemAvailable" }
}

fn shortfall(headroom_gib: f64, need_gib: u32, reserve_gib: u32) -> Option<f64> {
    let required = need_gib as f64 + reserve_gib as f64;
    (headroom_gib < required).then(|| required - headroom_gib)
}

/// `MemFree` from `/proc/meminfo`, in GiB.
fn mem_free_gib() -> Option<f64> {
    read_meminfo_gib("MemFree:")
}

/// `MemAvailable` from `/proc/meminfo`, in GiB.
///
/// Informational only: the gateway deliberately does not refuse to load a model because memory
/// looks tight. It logs the number so that a slow load or a thrashing machine can be explained
/// afterwards instead of guessed at.
fn mem_available_gib() -> Option<f64> {
    read_meminfo_gib("MemAvailable:")
}

fn mem_total_gib() -> Option<f64> {
    read_meminfo_gib("MemTotal:")
}

fn read_meminfo_gib(field: &str) -> Option<f64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = meminfo
        .lines()
        .find(|line| line.starts_with(field))?
        .split_whitespace()
        .nth(1)?
        .parse::<f64>()
        .ok()?;
    Some(kib / 1024.0 / 1024.0)
}

#[cfg(test)]
mod memory_guard_tests {
    use super::{gate_for, shortfall};

    const RAM: f64 = 125.0; // MemTotal of this box, GiB

    /// The reported regression (2026-11-13 17:04): a healthy box has `MemFree` ~1 GiB and ~118 GiB
    /// available. Small agents must start — gating them on free pages refused even `bge-m3`.
    #[test]
    fn a_small_agent_is_gated_on_available_memory() {
        assert_eq!(gate_for(3, RAM), "MemAvailable");
        assert_eq!(gate_for(22, RAM), "MemAvailable");
        assert_eq!(shortfall(117.8, 3, 24), None);
        assert_eq!(shortfall(117.1, 22, 24), None);
    }

    /// Above a third of RAM the loader streams the file through the page cache it would have to
    /// reclaim: demand a cold box (free pages).
    #[test]
    fn a_large_agent_is_gated_on_free_pages() {
        assert_eq!(gate_for(88, RAM), "MemFree");
        assert_eq!(shortfall(115.2, 88, 24), None, "a cold box passes");
        assert!(shortfall(1.0, 88, 24).is_some(), "a warm box is refused");
    }

    #[test]
    fn a_shortfall_is_reported_in_gib() {
        assert_eq!(shortfall(60.0, 82, 24), Some(46.0));
        assert_eq!(shortfall(0.0, 28, 24), Some(52.0));
    }

    /// D57 (operator directive 2026-11-14): the shipped reserve went back to 8 GiB, so the 88 GiB
    /// agent passes from the best `MemFree` a **live desktop** produces — 106.2 GiB, measured on
    /// 2026-11-14 after `./dropfile` reclaimed the model's own page cache — with ~10 GiB of margin,
    /// and is still refused at the 83.4 GiB the operator actually saw. The `115.2 / 24` rows above
    /// are why 24 existed: at 8 GiB the same shape passed at 115 GiB and lost the device (`7e3afc8`).
    #[test]
    fn the_smaller_reserve_lets_a_cold_box_agent_pass_on_a_desktop() {
        assert_eq!(shortfall(106.2, 88, 8), None, "starts, ~10 GiB margin");
        assert_eq!(
            shortfall(115.2, 88, 8),
            None,
            "the value at the 06:35 freeze"
        );
        assert!(shortfall(83.4, 88, 8).is_some(), "what the operator saw");
        let refused_by_24 = shortfall(106.2, 88, 24).expect("the old default still refuses it");
        assert!(
            (refused_by_24 - 5.8).abs() < 1e-6,
            "24 GiB is short by 5.8 GiB at 106.2, got {refused_by_24}"
        );
    }
}

#[cfg(test)]
mod slot_save_path_tests {
    use super::LlamaCppBackend;

    fn backend(slot_save_path: Option<&str>) -> LlamaCppBackend {
        LlamaCppBackend {
            host: "localhost".to_owned(),
            port: 11440,
            timeout: None,
            llama_cpp_command: "./build-rocm/bin/llama-server".to_owned(),
            llama_cpp_execdir: "/data0/inference/llama.cpp".to_owned(),
            slot_save_path: slot_save_path.map(str::to_owned),
            memfree_reserve_gib: 8,
        }
    }

    #[test]
    fn a_configured_store_directory_is_passed_to_llama_cpp() {
        let args: Vec<String> = backend(Some("/data0/kv"))
            .slot_save_path_args()
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["--slot-save-path", "/data0/kv"]);
    }

    #[test]
    fn a_disabled_persistence_passes_nothing() {
        assert!(backend(None).slot_save_path_args().is_empty());
    }
}
