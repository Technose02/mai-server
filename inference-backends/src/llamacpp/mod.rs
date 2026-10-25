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
                let _ = notifier
                    .send(LlamaCppProtocol::ProcessFinished(None))
                    .await;
            });
            return;
        }

        if let Some(available_gib) = mem_available_gib() {
            info!("spawning backend with {available_gib:.1} GiB RAM available");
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

/// `MemAvailable` from `/proc/meminfo`, in GiB.
///
/// Informational only: the gateway deliberately does not refuse to load a model because memory
/// looks tight. It logs the number so that a slow load or a thrashing machine can be explained
/// afterwards instead of guessed at.
fn mem_available_gib() -> Option<f64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = meminfo
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<f64>()
        .ok()?;
    Some(kib / 1024.0 / 1024.0)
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
