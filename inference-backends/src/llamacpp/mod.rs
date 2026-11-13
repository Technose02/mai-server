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
use tracing::{error, info};

mod llamacppconfig;
pub use llamacppconfig::{
    ContextSize, LlamaCppConfigArgs, LlamaCppRequestDefaults, LlamaCppRunConfig, OnOffAutoValue,
};

mod loadmode;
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
            let mem_free = mem_free_gib();
            let available_gib = mem_available_gib();
            if let (Some(mem_free), Some(shortfall)) = (
                mem_free,
                mem_free.map(|mf| memfree_shortfall(mf, need_gib, self.memfree_reserve_gib)),
            ) && let Some(shortfall) = shortfall
            {
                error!(
                    "refusing to start '{}': it declares {need_gib} GiB resident + {} GiB reserve, but MemFree is only {mem_free:.1} GiB (short by {shortfall:.1} GiB). MemAvailable ({:.1} GiB) is not usable here - device memory comes from physically free pages and amdgpu will not reclaim the model page cache. Free the cache (e.g. posix_fadvise DONTNEED on the model files) or stop another backend.",
                    process_config.args_handle.alias,
                    self.memfree_reserve_gib,
                    available_gib.unwrap_or(0.0),
                );
                tokio::spawn(async move {
                    let _ = notifier.send(LlamaCppProtocol::ProcessFinished(None)).await;
                });
                return;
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
fn memfree_shortfall(mem_free_gib: f64, need_gib: u32, reserve_gib: u32) -> Option<f64> {
    let required = need_gib as f64 + reserve_gib as f64;
    (mem_free_gib < required).then(|| required - mem_free_gib)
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
    use super::memfree_shortfall;

    #[test]
    fn a_declared_footprint_that_fits_is_allowed() {
        assert_eq!(memfree_shortfall(120.0, 82, 8), None);
        assert_eq!(
            memfree_shortfall(90.0, 82, 8),
            None,
            "exactly at the limit fits"
        );
    }

    #[test]
    fn a_shortfall_is_reported_in_gib() {
        assert_eq!(memfree_shortfall(60.0, 82, 8), Some(30.0));
        assert_eq!(memfree_shortfall(0.0, 28, 8), Some(36.0));
    }

    /// The guard reads `MemFree`; `MemAvailable` is what it must *not* trust. This pins the
    /// measured trap: 105 GB "available" while a 32 GiB device allocation failed.
    #[test]
    fn available_memory_is_not_evidence_that_a_device_allocation_will_fit() {
        // memfree 6.8 GiB, agent declares 82 GiB -> refuse, whatever MemAvailable says
        assert!(memfree_shortfall(6.8, 82, 8).is_some());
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
