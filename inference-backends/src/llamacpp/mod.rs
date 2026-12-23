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
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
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

/// The engine's own slot-cache persistence: header, store, wire (step B1, design §9).
pub mod slotcache;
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
    /// (`runtime.memory-gib`). Only consulted for profiles that declare one.
    ///
    /// **It has to cover the desktop and the other backend, not just slack.** Measured 2026-11-13: an
    /// 82 GiB agent passed a 8 GiB reserve at 115 GiB `MemFree`, and the 76 GiB upload then competed
    /// with the page cache it was streaming through plus the embeddings backend and the compositor —
    /// `amdgpu_vm_validate() failed`, `vk::Queue::submit: ErrorDeviceLost`, machine frozen. 24 GiB is
    /// the empirically safe floor for a desktop session plus `bge-m3`; raise it with
    /// `--memfree-reserve-gib` on a busy box, lower it only on a headless one.
    pub memfree_reserve_gib: u32,
    /// **Every** model file this box can ever serve — model path, projector and draft of every loaded
    /// agent, deduplicated. Used by the page-cache sweep before a cold-box start: a `cpu-moe`/`mmap` run
    /// leaves its own GGUF pages behind (measured **78-80 GiB** reclaimed by one `./dropfile`), so
    /// dropping only the *target's* pages leaves the next big start fighting the previous model's
    /// cache. The set is fixed for the life of the process (the catalogue is read once at startup),
    /// which is why it lives on the backend and not in the per-request config — that one has to stay
    /// comparable for the group key.
    pub catalogue_model_paths: Vec<String>,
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
        // A2: the configuration names its binary (design §7). The backend's own command is only the
        // kind's internal fallback, used by test fixtures and legacy entries - every shipped profile
        // names one, because the path is what selects the build.
        let llama_cpp_command = process_config
            .args_handle
            .executable
            .clone()
            .unwrap_or_else(|| self.llama_cpp_command.clone());
        let mut cmd = Command::new(&llama_cpp_command);
        cmd.current_dir(&self.llama_cpp_execdir);

        // set environment variables
        process_config.apply_env(&mut cmd);
        sanitize_vulkan_env(&mut cmd, &process_config.env_handle);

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
        // output at all - indistinguishable from a crash. Say it plainly instead — and report it as
        // a **refusal** (D68), not a crash: retrying the same start cannot help.
        if let Err(error) = std::net::TcpListener::bind((self.host.as_str(), self.port)) {
            let reason = format!(
                "the backend port {}:{} is already in use ({error}); another gateway or \
                 llama-server is still running",
                self.host, self.port
            );
            error!("refusing to start a backend: {reason}");
            tokio::spawn(async move {
                let _ = notifier
                    .send(LlamaCppProtocol::ProcessRefused {
                        reason,
                        retryable: false,
                    })
                    .await;
            });
            return;
        }

        // Memory guard (fail closed) for profiles that declare `runtime.memory-gib`: the gateway is the
        // only thing between a 104 GiB model and a box that will thrash for minutes before failing.
        //
        // **The gate is `MemAvailable`, for every agent (D59).** It used to be `MemFree` above 1/3 of
        // RAM, as a proxy for "do not let the loader fight the page cache". Two measured facts killed
        // that proxy: (a) this box almost always holds 20-80 GiB of *reclaimable* cache, so a correct
        // start was refused by its own leftovers — `MemFree` 36.2 with `MemAvailable` 118.5, and then
        // 94.9 against a 96 GiB requirement once the leftovers were gone: three refusals in a row on an
        // agent that fitted comfortably; and (b) the failure the proxy aimed at happened at `MemFree`
        // **115 GiB**, so it never predicted it — the real mechanism is the mmap *userptr* path
        // (`amdgpu_vm_validate()`), which froze a 22 GiB model with the box nearly empty (incident #4).
        // `MemFree` as a gate refused working configurations and missed the broken one. Its replacement
        // is direct: drop the target model's page cache (D58) — but *after* the refusal checks below,
        // so a refused start costs nothing (it used to evict the target's whole shard set and then
        // refuse, four times over on the retry loop), and removes the competition instead of guessing
        // at it. Nothing here can make `mmap` safe — `load-mode: mlock` does, and the warning below
        // says so.
        //
        // Order (§2.1 of the handover): port check → D64 → D60 → D62 → D58 drop → MemAvailable gate.
        let total_gib = mem_total_gib();
        // D64: the ROCm backend hangs at ctx init on `mmap` with the experts on the GPU (KB §7.1).
        // Refuse it here — a refusal with a reason beats a spin that ends in a timeout, and the same
        // agent still works on Vulkan or as `cpu-moe`.
        if rocm_hang_shape(
            &llama_cpp_command,
            process_config.args_handle.load_mode.as_ref(),
            process_config.args_handle.cpu_moe,
        ) {
            let reason = format!(
                "`load-mode: mmap` with the experts on the GPU hangs the ROCm backend at context init \
                 (it spins, /health never answers, and only the gateway's timeout ends it - KB §7.1). \
                 Use `load-mode: mlock`, `cpu-moe` for a model too big to pin, or serve '{}' on the \
                 Vulkan backend.",
                process_config.args_handle.alias,
            );
            error!(
                "refusing to start '{}': {reason}",
                process_config.args_handle.alias
            );
            tokio::spawn(async move {
                let _ = notifier
                    .send(LlamaCppProtocol::ProcessRefused {
                        reason,
                        retryable: false,
                    })
                    .await;
            });
            return;
        }

        // **D60: the configuration, not a memory number, is what loses the device.** Measured twice
        // (incidents #2 and #4) and again on 2026-11-14 05:5x: an agent with `load-mode: mmap` above the
        // pinnable size, started while a desktop session is live, makes the model's weights
        // `CPU_Mapped` **userptr** pages. The driver cannot keep those ranges validated under desktop
        // pressure and the device is lost — the sign-out is the desktop dying, not the model. No memory
        // threshold predicts it (115 GiB free was not enough; a 22 GiB model with the box nearly empty
        // was not enough either), so the previous designs — a `MemFree` tier, then D59's `MemAvailable`
        // gate plus a warning — could not work. What can: refuse the shape. `mlock` below ~60 GiB and
        // `cpu-moe` at any size are the safe configurations; a genuinely cold box says so once with
        // `ALLOW_LARGE_MMAP=1`.
        if mmap_without_cpu_moe(
            process_config.args_handle.load_mode.as_ref(),
            process_config.args_handle.cpu_moe,
        ) {
            let need_gib = process_config.args_handle.memory_gib;
            if needs_large_mmap_opt_in(
                process_config.args_handle.load_mode.as_ref(),
                process_config.args_handle.cpu_moe,
                need_gib,
            ) && !allow_large_mmap()
            {
                let reason = format!(
                    "`load-mode: mmap` with {} GiB of weights on the GPU is refused: those weights become \
                     CPU_Mapped userptr pages, the shape that lost the desktop session on 2026-11-14 \
                     05:5x (and froze this box twice before) - no amount of free memory makes it safe. \
                     Use `load-mode: mlock` or `cpu-moe`; a genuine cold box sets ALLOW_LARGE_MMAP=1.",
                    need_gib
                        .map(|g| g.to_string())
                        .unwrap_or_else(|| "an undeclared amount of".to_owned()),
                );
                error!(
                    "refusing to start '{}': {reason}",
                    process_config.args_handle.alias
                );
                tokio::spawn(async move {
                    let _ = notifier
                        .send(LlamaCppProtocol::ProcessRefused {
                            reason,
                            retryable: false,
                        })
                        .await;
                });
                return;
            }
            warn!(
                "memory guard: '{}' is starting with `load-mode: mmap` and no `cpu-moe`, so its weights are \
                 CPU_Mapped userptr pages. That is the shape that lost the device twice on 2026-11-13/14 — \
                 including a 22 GiB model with the box nearly empty — so prefer `mlock` unless the box is \
                 genuinely cold.",
                process_config.args_handle.alias,
            );
        }
        info!(
            "memory guard: profile '{}' declares {} GiB, reserve {} GiB",
            process_config.args_handle.alias,
            process_config
                .args_handle
                .memory_gib
                .map(|g| format!("{g}"))
                .unwrap_or_else(|| "no footprint (unguarded)".to_owned()),
            self.memfree_reserve_gib,
        );
        if let Some(need_gib) = process_config.args_handle.memory_gib {
            // D62: a fully resident agent cannot hold more than its declaration. Checked before the
            // memory gate, because a wrong declaration makes every later number meaningless.
            let floor = resident_floor_gib(&process_config.args_handle.model_path);
            if footprint_below_weights(
                process_config.args_handle.load_mode.as_ref(),
                process_config.args_handle.cpu_moe,
                Some(need_gib),
                floor,
            ) {
                let reason = format!(
                    "it declares {need_gib} GiB but its weights alone are {} GiB, and `load-mode: {}` keeps \
                     them all in memory (a fully resident agent cannot stream its lazy table). Fix the \
                     declaration, or use `mmap`/`cpu-moe` if the box really cannot hold it.",
                    floor
                        .map(|g| g.to_string())
                        .unwrap_or_else(|| "?".to_owned()),
                    process_config
                        .args_handle
                        .load_mode
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| "default".to_owned()),
                );
                error!(
                    "refusing to start '{}': {reason}",
                    process_config.args_handle.alias
                );
                tokio::spawn(async move {
                    let _ = notifier
                        .send(LlamaCppProtocol::ProcessRefused {
                            reason,
                            retryable: false,
                        })
                        .await;
                });
                return;
            }
            // D58: the guard's input has to be honest. This box almost always holds 20-80 GiB of the
            // *last* model's GGUF pages in `Cached`, so `MemFree` used to look exhausted while 118 GiB
            // were realistically available (measured: `MemFree` 36.2 next to `MemAvailable` 118.5).
            // `llama_serve.sh` has always run `./dropfile` here; the gateway never inherited it. Safe
            // only at this point: the previous backend has been stopped (its port is free — the bind
            // check above passed), so no live `mmap`/GTT mapping is still backed by these pages.
            if is_cold_box_agent(need_gib, total_gib.unwrap_or(f64::INFINITY)) {
                let free_before = mem_free_gib();
                let target = [
                    Some(process_config.args_handle.model_path.as_str()),
                    process_config.args_handle.mmproj_path.as_deref(),
                    process_config.args_handle.model_draft.as_deref(),
                    process_config.args_handle.lora_path.as_deref(),
                ];
                let swept = page_cache_targets(&target, &self.catalogue_model_paths);
                let paths: Vec<&str> = swept.iter().map(String::as_str).collect();
                let (dropped, failed, mapped) = pagecache::drop_page_cache(&paths);
                info!(
                    "memory guard: dropped the page cache of {dropped} model file(s) ({failed} skipped, {mapped} kept because a process maps them) for '{}' — the target plus the rest of the catalogue ({} path(s)); MemFree {} -> {} GiB",
                    process_config.args_handle.alias,
                    swept.len(),
                    free_before
                        .map(|g| format!("{g:.1}"))
                        .unwrap_or_else(|| "?".to_owned()),
                    mem_free_gib()
                        .map(|g| format!("{g:.1}"))
                        .unwrap_or_else(|| "?".to_owned()),
                );
            }
            let (free, available, total) = (mem_free_gib(), mem_available_gib(), mem_total_gib());
            if let (Some(free), Some(available), Some(total)) = (free, available, total) {
                // `need + reserve` must be *allocatable*, which is what MemAvailable means (the kernel
                // guarantees it can hand this out by reclaiming cache). `MemFree` is reported in the
                // message for the operator's benefit, not used as the gate.
                if let Some(shortfall) = shortfall(available, need_gib, self.memfree_reserve_gib) {
                    let hint = if is_cold_box_agent(need_gib, total) {
                        "That is a cold-box agent (> 1/3 of RAM): stop another backend, drop the page cache (./dropfile), or boot fresh."
                    } else {
                        "Free memory or stop another backend."
                    };
                    let reason = format!(
                        "it declares {need_gib} GiB + {} GiB reserve, but MemAvailable is only {available:.1} GiB \
                         (short by {shortfall:.1} GiB; MemFree {free:.1}, MemTotal {total:.0}). {hint}",
                        self.memfree_reserve_gib,
                    );
                    error!(
                        "refusing to start '{}': {reason}",
                        process_config.args_handle.alias
                    );
                    tokio::spawn(async move {
                        let _ = notifier
                            .send(LlamaCppProtocol::ProcessRefused {
                                reason,
                                // D68: a shortfall can resolve by itself — the backend that was just
                                // stopped is still handing its pages back to `MemAvailable`
                                retryable: true,
                            })
                            .await;
                    });
                    return;
                }
                info!(
                    "memory guard: '{}' needs {need_gib} GiB + {} GiB reserve; MemAvailable {available:.1} GiB - ok",
                    process_config.args_handle.alias, self.memfree_reserve_gib
                );
                // A >1/3-of-RAM agent is not unsafe because of capacity — it is unsafe when its weights
                // are `mmap` (userptr) and a desktop shares the GPU. Say that once, so a later freeze
                // has its explanation in this log instead of in a post-mortem. A warning, not a
                // refusal: no free-memory number predicts that failure (115 GiB free was not enough on
                // 2026-11-13) and `mlock` is the answer.
                if is_cold_box_agent(need_gib, total) {
                    let mode = process_config
                        .args_handle
                        .load_mode
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| "default".to_owned());
                    warn!(
                        "memory guard: '{}' declares {need_gib} GiB (> 1/3 of RAM) and starts with {available:.1} GiB available, `load-mode: {mode}` — {left:.1} GiB stay available for the desktop. A fully resident model of this size is only comfortable on a quiet box; if the desktop starts to swap, stop another backend or use the cpu-moe (`-lowram`) profile.",
                        process_config.args_handle.alias,
                        left = available - need_gib as f64,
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
        let fatal_backend_error = Arc::new(AtomicBool::new(false));
        let fatal_flag = fatal_backend_error.clone();
        let (fatal_tx, mut fatal_rx) = tokio::sync::mpsc::channel::<()>(1);
        let fatal_tx_cloned = fatal_tx.clone();
        spawn(async move {
            let mut errlines = BufReader::new(stderr).lines();
            loop {
                if let Ok(Some(errline)) = errlines.next_line().await {
                    info!("llama-server [stderr]: {errline}");
                    if is_fatal_backend_error_line(&errline)
                        && !fatal_flag.swap(true, Ordering::SeqCst)
                    {
                        error!(
                            "llama-server reported a lost Vulkan device or compute error; terminating the backend so the next request starts a fresh process"
                        );
                        let _ = fatal_tx_cloned.try_send(());
                    }
                    if !fatal_flag.load(Ordering::SeqCst) && errline.contains("listening on http") {
                        notifier_cloned
                            .send(LlamaCppProtocol::ProcessStarted)
                            .await
                            .unwrap();
                    }
                }
            }
        });

        spawn(async move {
            // Keep the channel's original sender alive until this task ends: otherwise
            // `fatal_rx.recv()` resolves to `None` as soon as the stderr task exits and kills a
            // process that has simply closed stderr.
            let _keep_fatal_sender = fatal_tx;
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
                _ = fatal_rx.recv() => {
                    error!("killing llama-cpp-process after a fatal backend error (lost Vulkan device / compute error)");
                    let _ = proc_handle.kill().await;
                    notifier.send(LlamaCppProtocol::ProcessFinished(None)).await.unwrap();
                }
            }
        });
    }
}

/// Every file whose pages a cold-box start drops: the target's own files first, then the rest of the
/// catalogue, deduplicated and in a stable order (so the log and a test can rely on it).
///
/// Empty entries are skipped rather than passed on: `drop_page_cache` counts a path it cannot open as
/// "skipped", and a draft-less agent would otherwise log that on every start.
fn page_cache_targets(target: &[Option<&str>], catalogue: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let own: Vec<String> = target
        .iter()
        .flatten()
        .map(|path| (*path).to_owned())
        .collect();
    for path in own.iter().chain(catalogue.iter()) {
        if !path.is_empty() && !out.contains(path) {
            out.push(path.clone());
        }
    }
    out
}

/// Above a third of RAM an agent is a *cold-box* agent: it needs its own page cache gone (D58) and,
/// if it is `mmap`, its userptr ranges to stay valid — which is not a function of free memory
/// (incident #4 froze a 22 GiB `mmap` model with the box nearly empty). Since D59 this decides (a)
/// whether to drop the page cache — the target's and the rest of the catalogue's (handover §6.3) — and
/// (b) whether to warn; never whether to start. The start is gated on `MemAvailable`, like every other
/// agent.
fn is_cold_box_agent(need_gib: u32, mem_total_gib: f64) -> bool {
    need_gib as f64 > mem_total_gib / 3.0
}

/// The size above which `mmap` must be an explicit decision (D55's "fits pinned" line): below it,
/// `mlock` is the correct configuration and `mmap` is a hazard with no benefit; above it, `mmap` is
/// legitimate **only** on a cold box.
const MMAP_PINNABLE_GIB: u32 = 60;

/// `load-mode: mmap` without `cpu-moe`: the weights become `CPU_Mapped` userptr file pages, which the
/// amdgpu driver cannot keep validated while a desktop shares the GPU. These two predicates are what
/// the backend refuses on (D60); `cpu-moe` is exempt because there the CPU reads the file and nothing
/// is made device-accessible, and `mlock`/`MmapPlusMlock`/`None`/`Dio` never create userptr weights.
fn mmap_without_cpu_moe(load_mode: Option<&LoadMode>, cpu_moe: bool) -> bool {
    matches!(load_mode, Some(LoadMode::Mmap)) && !cpu_moe
}

/// `mmap` + no `cpu-moe` + a declared footprint above the pinnable line = a cold-box configuration.
/// Only an explicit `ALLOW_LARGE_MMAP=1` lets it start, because no memory reading can tell whether a
/// desktop is about to lose its session.
fn needs_large_mmap_opt_in(
    load_mode: Option<&LoadMode>,
    cpu_moe: bool,
    memory_gib: Option<u32>,
) -> bool {
    mmap_without_cpu_moe(load_mode, cpu_moe)
        && memory_gib.is_some_and(|gib| gib > MMAP_PINNABLE_GIB)
}

/// Mesa's `RADV_PERFTEST=nogttspill` disables the GTT fallback for `DEVICE_LOCAL` allocations on
/// APUs: every allocation must fit the 512 MiB VRAM carveout, so a long-context prefill fails at
/// command submission with `radv/amdgpu: Not enough memory for command submission` and loses the
/// Vulkan device (2026-12-22). The launchers no longer export it, but an inherited value or a
/// profile's `env` must not reach `llama-server`.
const RADV_PERFTEST_HAZARD: &str = "nogttspill";

/// Drop the `nogttspill` token from a `RADV_PERFTEST` value. `None` means the value is already
/// safe (and must be left alone); `Some("")` means the variable should be removed entirely.
fn strip_nogttspill(value: &str) -> Option<String> {
    let tokens: Vec<&str> = value
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .collect();
    let kept: Vec<&str> = tokens
        .iter()
        .copied()
        .filter(|token| !token.eq_ignore_ascii_case(RADV_PERFTEST_HAZARD))
        .collect();
    if kept.len() == tokens.len() {
        None
    } else {
        Some(kept.join(","))
    }
}

fn sanitize_vulkan_env(cmd: &mut Command, profile_env: &std::collections::HashMap<String, String>) {
    let inherited = profile_env
        .get("RADV_PERFTEST")
        .cloned()
        .or_else(|| std::env::var("RADV_PERFTEST").ok());
    let Some(raw) = inherited else {
        return;
    };
    let Some(sanitized) = strip_nogttspill(&raw) else {
        return;
    };
    warn!(
        "stripping RADV_PERFTEST=nogttspill from llama-server environment (was '{raw}'): it disables Mesa's GTT spill and turns VRAM pressure during long-context prefill into a lost Vulkan device"
    );
    if sanitized.is_empty() {
        cmd.env_remove("RADV_PERFTEST");
    } else {
        cmd.env("RADV_PERFTEST", sanitized);
    }
}

/// llama.cpp build `d0a75b311e` (2026-12-20) records a lost Vulkan device instead of aborting: the
/// HTTP server stays up and every later request fails with `Compute error`. The gateway treats
/// those lines as terminal, kills the process and lets the managed state go `Stopped` so the next
/// request spawns a fresh one.
fn is_fatal_backend_error_line(line: &str) -> bool {
    line.contains("device lost on ") || line.contains("Compute error")
}

fn allow_large_mmap() -> bool {
    std::env::var("ALLOW_LARGE_MMAP")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// The ROCm binary spins at context init when the experts sit on the GPU and the weights are a
/// userptr mapping (KB §7.1, D52) — a **hang**, not a failure: `/health` never answers, the process
/// burns a core, and only the gateway's timeout ends it. On Vulkan the same shape is a device loss
/// instead (D60). So on ROCm the shape is refused rather than attempted (D64).
///
/// Detected from the configured binary path because that is what selects the backend for this
/// process (`./build-rocm/bin/llama-server` vs `./build-vulkan/bin/llama-server`).
fn is_rocm_backend(command: &str) -> bool {
    command.contains("build-rocm")
}

/// `true` when the backend is ROCm and the agent would take the path that hangs there.
fn rocm_hang_shape(command: &str, load_mode: Option<&LoadMode>, cpu_moe: bool) -> bool {
    is_rocm_backend(command) && mmap_without_cpu_moe(load_mode, cpu_moe)
}

/// A **fully resident** agent (`mlock` / `none`) must declare at least the weights it will hold.
///
/// In those modes the whole shard set is read into memory — the lazy table cannot stay file-backed
/// (lazy needs `mmap`), which is measured: the 104 GiB model at `mlock`/ctx 65536 holds 110 GiB, not
/// the 82 it holds under `mmap`. So **the GGUF's own size is a hard lower bound** on the footprint,
/// and a declaration below it is not optimistic but wrong. This is the check that would have caught
/// `memory-gib: 82` for a 104 GiB model (2026-11-14, D62): an under-declaration whose only symptom
/// was that the box happened to have room that day.
///
/// `mmap`/`dio`/`mmap+mlock`/`cpu-moe` are exempt: the file stays (partly) file-backed by design, so
/// the file size is an over-estimate there and would refuse working configurations.
fn resident_floor_gib(model_path: &str) -> Option<u32> {
    let shards = pagecache::shard_set(std::path::Path::new(model_path));
    if shards.is_empty() {
        return None;
    }
    let bytes: u64 = shards
        .iter()
        .filter_map(|shard| std::fs::metadata(shard).ok())
        .map(|meta| meta.len())
        .sum();
    (bytes > 0).then(|| (bytes / (1024 * 1024 * 1024)) as u32)
}

/// `true` when the declared footprint cannot even hold the weights — the declaration is wrong, not
/// tight — and worth refusing before anything is allocated. Only meaningful for fully resident modes.
fn footprint_below_weights(
    load_mode: Option<&LoadMode>,
    cpu_moe: bool,
    memory_gib: Option<u32>,
    floor_gib: Option<u32>,
) -> bool {
    let fully_resident = matches!(load_mode, Some(LoadMode::Mlock) | Some(LoadMode::None));
    match (fully_resident && !cpu_moe, memory_gib, floor_gib) {
        (true, Some(declared), Some(floor)) => declared < floor,
        _ => false,
    }
}

/// How much headroom an agent is short of, or `None` when it fits.
///
/// The one GTT caveat worth keeping: on this unified-memory APU the device-visible memory is carved
/// out of *physically free* pages, and the amdgpu allocator does not reclaim the model's page cache to
/// satisfy it (measured: a 32 GiB device allocation failed while `MemAvailable` reported 105 GB and
/// 6.8 GB were free). That is why `cpu-moe` above 8 GiB of MoE cache needs the page cache dropped
/// first — the D58 drop — not why the gate would use `MemFree`: D59 measured that a `MemFree` gate
/// refuses correct starts (36.2/118.5, 83.4/114.5, 94.9/118.7) and did not predict the one failure
/// it was a proxy for.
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
/// **This is the number the guard gates on** (D59, D67): the kernel's own promise of how much it can
/// hand out after reclaiming cache. An agent's declared `memory-gib` is the `MemAvailable` one start
/// consumes, so `memory-gib + reserve <= MemAvailable` is the whole test. `MemFree` is reported in the
/// messages for the operator's benefit and decides nothing but the page-cache drop below.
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
    use super::{
        LoadMode, footprint_below_weights, is_cold_box_agent, mmap_without_cpu_moe,
        needs_large_mmap_opt_in, page_cache_targets, resident_floor_gib, shortfall,
    };

    const RAM: f64 = 125.0; // MemTotal of this box, GiB

    /// The reported regression (2026-11-13 17:04): a healthy box has `MemFree` ~1 GiB and ~118 GiB
    /// available. Small agents must start — gating them on free pages refused even `bge-m3`.
    #[test]
    fn a_small_agent_is_gated_on_available_memory() {
        assert!(!is_cold_box_agent(3, RAM));
        assert!(!is_cold_box_agent(22, RAM));
        assert_eq!(shortfall(117.8, 3, 24), None);
        assert_eq!(shortfall(117.1, 22, 24), None);
    }

    /// D59 (2026-11-14): the `MemFree` tier is **gone as a gate**. It refused three correct starts in
    /// a row on the operator's box — `MemFree` 36.2 while `MemAvailable` was 118.5, then 94.9 against a
    /// 96 GiB requirement — because 20-80 GiB of this box's memory is reclaimable cache, and it never
    /// predicted the failure it was a proxy for (the 06:35 device loss happened at **115 GiB free**).
    /// Every agent is now gated on `MemAvailable`; being over a third of RAM only decides whether the
    /// target's page cache is dropped first and whether the mmap warning is printed.
    #[test]
    fn a_large_agent_is_gated_on_available_memory_too() {
        assert!(
            is_cold_box_agent(88, RAM),
            "still a cold-box agent for the drop + warning"
        );
        assert_eq!(
            shortfall(118.8, 88, 8),
            None,
            "the operator's box, 2026-11-14"
        );
        assert_eq!(
            shortfall(118.5, 88, 8),
            None,
            "MemAvailable 118.5 at 36.2 free"
        );
        // what actually shipped refused: the *MemFree* reading 94.9 was compared against 96. The gate
        // is now the available number, so this exact pair must pass.
        assert_eq!(shortfall(118.7, 88, 8), None, "04:32 on the operator's box");
        // a box that really cannot hold it is still refused
        assert!(shortfall(60.0, 88, 8).is_some());
    }

    /// D60 (2026-11-14 05:5x, the third device loss): the shape that actually fails is `load-mode:
    /// mmap` **without** `cpu-moe`, at a size that cannot be pinned. It is now refused unless
    /// `ALLOW_LARGE_MMAP=1`, and warned about at any size. `mlock`, `cpu-moe` and the other load modes
    /// are untouched, and an agent with no declared footprint is never refused (there is no size to
    /// judge) — which is why exactly one shipped agent is affected: the 88 GiB `…-q4-k-xl-cq8` that
    /// signed the operator's session out.
    #[test]
    fn a_large_mmap_agent_without_cpu_moe_needs_an_explicit_opt_in() {
        // the agent that froze the box three times
        assert!(mmap_without_cpu_moe(Some(&LoadMode::Mmap), false));
        assert!(needs_large_mmap_opt_in(
            Some(&LoadMode::Mmap),
            false,
            Some(88)
        ));
        // safe configurations are untouched
        assert!(!needs_large_mmap_opt_in(
            Some(&LoadMode::Mlock),
            false,
            Some(88)
        ));
        assert!(!needs_large_mmap_opt_in(
            Some(&LoadMode::Mmap),
            true,
            Some(88)
        ));
        assert!(
            !mmap_without_cpu_moe(Some(&LoadMode::Mmap), true),
            "cpu-moe reads the file on the CPU"
        );
        // small mmap: warned, not refused (mlock would be better, and incident #4 was 22 GiB)
        assert!(mmap_without_cpu_moe(Some(&LoadMode::Mmap), false));
        assert!(!needs_large_mmap_opt_in(
            Some(&LoadMode::Mmap),
            false,
            Some(22)
        ));
        // no declared footprint: nothing to judge, never refused
        assert!(!needs_large_mmap_opt_in(Some(&LoadMode::Mmap), false, None));
        // other load modes never create userptr weights
        for mode in [
            LoadMode::Mlock,
            LoadMode::MmapPlusMlock,
            LoadMode::None,
            LoadMode::Dio,
            LoadMode::Auto,
        ] {
            assert!(!mmap_without_cpu_moe(Some(&mode), false), "{mode:?}");
        }
    }

    /// D62: a fully resident agent must declare at least its weights, because `mlock`/`none` keep the
    /// lazy table in memory too. The floor comes from the GGUF shard set itself (shard 1 of a split
    /// file is ~10 MB, so the whole set is summed), which is why a wrong declaration is caught rather
    /// than trusted: `memory-gib: 82` for a 104 GiB model was exactly this mistake on 2026-11-14.
    #[test]
    fn a_fully_resident_agent_must_declare_its_weights() {
        for mode in [LoadMode::Mlock, LoadMode::None] {
            assert!(
                footprint_below_weights(Some(&mode), false, Some(82), Some(103)),
                "{mode:?}: 82 GiB declared for 103 GiB of weights"
            );
            assert!(
                !footprint_below_weights(Some(&mode), false, Some(110), Some(103)),
                "{mode:?}: 110 GiB is a valid declaration for 103 GiB"
            );
        }
        // the file-backed modes are exempt: there the file size is an over-estimate
        for mode in [
            LoadMode::Mmap,
            LoadMode::MmapPlusMlock,
            LoadMode::Dio,
            LoadMode::Auto,
        ] {
            assert!(
                !footprint_below_weights(Some(&mode), false, Some(30), Some(103)),
                "{mode:?} may stream, so a smaller declaration is not automatically wrong"
            );
        }
        // cpu-moe streams the experts from the file, whatever the load mode says
        assert!(!footprint_below_weights(
            Some(&LoadMode::Mlock),
            true,
            Some(30),
            Some(103)
        ));
        // no declaration or no file on disk: nothing to judge, never a refusal
        assert!(!footprint_below_weights(
            Some(&LoadMode::Mlock),
            false,
            None,
            Some(103)
        ));
        assert!(!footprint_below_weights(
            Some(&LoadMode::Mlock),
            false,
            Some(82),
            None
        ));
    }

    /// The floor is the *sum* of the shard set, not the file the config names.
    #[test]
    fn the_resident_floor_sums_the_whole_shard_set() {
        let dir = std::env::temp_dir().join(format!("mai-floor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mib = 1024 * 1024;
        for (n, size) in [(1, 600 * mib), (2, 600 * mib)] {
            let file = std::fs::File::create(dir.join(format!("F-{n:05}-of-00002.gguf"))).unwrap();
            file.set_len(size).unwrap();
        }
        let floor = resident_floor_gib(dir.join("F-00001-of-00002.gguf").to_str().unwrap());
        assert_eq!(floor, Some(1), "1.2 GiB across two shards rounds to 1 GiB");
        assert_eq!(resident_floor_gib("/nonexistent/m.gguf"), None);
    }

    /// The cold-box sweep drops the target **and** the rest of the catalogue (handover §6.3): the
    /// previous model's pages are the biggest consumer on this box (measured 78-80 GiB), so dropping
    /// only the target's own files was the gap. Deduplicated, target first, empties skipped.
    #[test]
    fn the_page_cache_sweep_covers_the_catalogue_not_just_the_target() {
        let catalogue = vec![
            "/m/other.gguf".to_owned(),
            "/m/target-00001-of-00002.gguf".to_owned(),
            "/m/a-draft.gguf".to_owned(),
        ];
        let target = [
            Some("/m/target-00001-of-00002.gguf"),
            None,
            Some("/m/a-draft.gguf"),
        ];
        assert_eq!(
            page_cache_targets(&target, &catalogue),
            vec![
                "/m/target-00001-of-00002.gguf".to_owned(),
                "/m/a-draft.gguf".to_owned(),
                "/m/other.gguf".to_owned(),
            ],
            "target first, then the rest, no duplicates"
        );

        // no catalogue (an example, or a checkout whose agents were all skipped): only the target
        assert_eq!(
            page_cache_targets(&[Some("/m/target.gguf"), None, None], &[]),
            vec!["/m/target.gguf".to_owned()]
        );
        // an empty path must not be handed to fadvise (it would count as a skipped file)
        assert!(page_cache_targets(&[Some(""), None], &[]).is_empty());
    }

    #[test]
    fn a_shortfall_is_reported_in_gib() {
        assert_eq!(shortfall(60.0, 82, 24), Some(46.0));
        assert_eq!(shortfall(0.0, 28, 24), Some(52.0));
    }

    /// D57 (operator directive 2026-11-14): the shipped reserve is 8 GiB, and the arithmetic is now
    /// against `MemAvailable`, so all three numbers the operator actually saw pass — including the
    /// 94.9 GiB that the old `MemFree` gate refused by 1.1 GiB. Kept as the record of the scale: 24 GiB
    /// is what the reserve must cover when it is set to cover a desktop plus embeddings.
    #[test]
    fn the_operator_s_three_refusals_all_pass_now() {
        assert_eq!(
            shortfall(118.8, 88, 8),
            None,
            "04:32: MemFree 94.9, available 118.8"
        );
        assert_eq!(
            shortfall(114.5, 88, 8),
            None,
            "03:57: MemFree 83.4, available 114.5"
        );
        assert_eq!(shortfall(106.2, 88, 8), None, "the old 106.2 ceiling");
        // ... and the reserve still does its job when memory is genuinely short
        assert!(
            shortfall(83.4, 88, 24).is_some(),
            "a genuinely short box is still refused"
        );
    }
}

#[cfg(test)]
mod backend_health_tests {
    use super::{is_fatal_backend_error_line, strip_nogttspill};

    #[test]
    fn radv_perftest_nogttspill_is_stripped_and_other_tokens_survive() {
        assert_eq!(strip_nogttspill("nogttspill"), Some(String::new()));
        assert_eq!(
            strip_nogttspill("aco,nogttspill,bar"),
            Some("aco,bar".to_owned())
        );
        assert_eq!(
            strip_nogttspill(" NOGTTSPILL , aco "),
            Some("aco".to_owned())
        );
        // an already-safe value is left alone (None = no change)
        assert_eq!(strip_nogttspill("aco,llvm"), None);
        assert_eq!(strip_nogttspill("spill_all_stages"), None);
    }

    #[test]
    fn device_lost_and_compute_error_lines_are_fatal() {
        assert!(is_fatal_backend_error_line(
            "13.40.363.592 E ggml_vulkan: device lost on Vulkan0"
        ));
        assert!(is_fatal_backend_error_line(
            "13.40.382.997 E srv        decode: Compute error. off = 0, n_batch = 2048, ret = -3"
        ));
        assert!(!is_fatal_backend_error_line(
            "13.40.363.757 I slot print_timing: id  0 | task 8117 | prompt processing"
        ));
        assert!(!is_fatal_backend_error_line(
            "llama server listening on http://127.0.0.1:11440"
        ));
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
            catalogue_model_paths: Vec::new(),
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

#[cfg(test)]
mod backend_shape_tests {
    use super::{LoadMode, is_rocm_backend, rocm_hang_shape};

    const ROCM: &str = "./build-rocm/bin/llama-server";
    const VULKAN: &str = "./build-vulkan/bin/llama-server";

    /// D64: the shape that hangs ROCm is `mmap` with the experts on the GPU (KB §7.1 / D52). It is
    /// refused on that backend and left alone everywhere else — Vulkan has its own rule for the same
    /// shape (D60, device loss instead of a hang).
    #[test]
    fn the_rocm_hang_shape_is_refused_only_on_rocm() {
        assert!(is_rocm_backend(ROCM));
        assert!(!is_rocm_backend(VULKAN));

        // mmap + GPU experts: the hang
        assert!(rocm_hang_shape(ROCM, Some(&LoadMode::Mmap), false));
        assert!(
            !rocm_hang_shape(VULKAN, Some(&LoadMode::Mmap), false),
            "Vulkan is not refused for this shape here (D60 covers it by size)"
        );

        // cpu-moe on ROCm streams from the file and is the path we ship (14.7 t/s at 262144)
        assert!(!rocm_hang_shape(ROCM, Some(&LoadMode::Mmap), true));
        // mlock is a device buffer, verified 19.73 t/s on the 27B
        assert!(!rocm_hang_shape(ROCM, Some(&LoadMode::Mlock), false));
        // read-into-buffers and the rest never create a userptr mapping
        for mode in [
            LoadMode::None,
            LoadMode::Dio,
            LoadMode::Auto,
            LoadMode::MmapPlusMlock,
        ] {
            assert!(!rocm_hang_shape(ROCM, Some(&mode), false), "{mode:?}");
        }
        // no load mode at all: llama.cpp decides, and `auto` on this iGPU reads into buffers
        assert!(!rocm_hang_shape(ROCM, None, false));
    }
}
