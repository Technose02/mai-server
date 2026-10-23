//! Gateway startup: configuration directory, accelerator selection, TLS, routers.
//!
//! Everything host-shaped lives here for now (the plan is a `host-policy.json`):
//!
//! * `AcceleratorBackend` — which `llama-server` binary and which environment it gets. Both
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
            ModelManagerServiceInPort, ModelsServiceInPort, OpenAiRequestForwardPServiceInPort,
            StableDiffusionServiceInPort,
        },
        service::{
            DefaultModelsService, DefaultStableDiffusionService,
            InferenceBackendModelManagerService, OpenAiClientRequestForwardService,
        },
    },
    infrastructure::adapter::{
        LlamaCppControllerAdapter, LocalLlamaCppClientAdapter, StableDiffusionConfigRunnerAdapter,
        StaticModelLoader,
    },
    model::{ApplicationConfig, SecurityConfig},
};
use rand::Rng;
use rustls::pki_types::{IpAddr, Ipv4Addr};
use std::{
    borrow::Cow, collections::HashMap, net::SocketAddr, path::PathBuf, sync::Arc,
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
const STABLEDIFFUSIONCPP_EXEDIR: &str = "/data0/inference/stable-diffusion.cpp";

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

/// runtime switches that only matter for testing / development instances
#[derive(Clone, Default)]
pub struct RunOptions {
    /// skip starting the default embedding-model at boot (a test instance must
    /// not load models on machines without spare RAM)
    pub skip_default_embedding_startup: bool,
    /// skip the "ensure a language model is served" step when the chat-ui
    /// document is requested (prevents a fixture-test from spawning real
    /// llama-server processes with real model configs)
    pub skip_chatui_model_ensure: bool,
    /// keep the upstream pwa service worker instead of neutralising it.
    /// off by default: when the ui is served under /chat, the worker's precache
    /// pins a stale document + bundle across llama.cpp rebuilds.
    pub chat_pwa: bool,
}

#[derive(Default)]
enum AcceleratorBackend {
    Vulkan,
    #[default]
    RocM,
}

impl AcceleratorBackend {
    pub fn llamacpp_command(&self) -> &'static str {
        match self {
            AcceleratorBackend::RocM => "./build-rocm/bin/llama-server",
            AcceleratorBackend::Vulkan => "./build-vulkan/bin/llama-server",
        }
    }
    pub fn stablediffusioncpp_command(&self) -> &'static str {
        match self {
            AcceleratorBackend::RocM => "build-rocm/bin/sd-cli",
            AcceleratorBackend::Vulkan => "build-vulkan/bin/sd-cli",
        }
    }
    pub fn environment_args(&self) -> HashMap<String, String> {
        let mut environment_args = HashMap::new();

        match self {
            AcceleratorBackend::RocM => {
                // Deliberately empty. Verified against llama.cpp b11829:
                //
                // - `HIP_LAUNCH_BLOCKING=1` was set here. It is a HIP *debug* switch that
                //   serialises every kernel launch and does not belong in inference.
                // - `GGML_HIP_ENABLE_UNIFIED_MEMORY` does not exist in llama.cpp. The real name
                //   is `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (compiled into libggml-hip.so), but
                //   ggml_cuda already sets `is_uma` from `prop.integrated` on this APU, so the
                //   flag would be a no-op. Candidate for the P3.5 measurement matrix.
                // - `HSA_OVERRIDE_GFX_VERSION=11.5.1` is a no-op: 11.5.1 *is* gfx1151, the
                //   runtime already reports gfx1151 and the build's only offload arch is gfx1151.
            }
            AcceleratorBackend::Vulkan => {
                // Keep the iGPU as the single, explicit device.
                environment_args.insert("GGML_VK_VISIBLE_DEVICES".into(), "0".into());

                // Keeps RADV from spilling allocations into GTT. Unmeasured on this GPU;
                // A/B in P3.5.
                environment_args.insert("RADV_PERFTEST".into(), "nogttspill".into());

                // `GGML_VK_NODES_PER_SUBMIT` was set here and does not exist. The real knob is
                // `GGML_VK_MAX_NODES_PER_SUBMIT` (default 100); the value meant here (2) would
                // have been 50x worse.
            }
        }
        environment_args
    }
}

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
fn reap_orphaned_backends(command: &str, ports: &[u16]) -> usize {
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
        if argv0 != command {
            continue;
        }

        // only a process that serves one of *our* ports is a leftover gateway backend
        let uses_our_port = tokens.windows(2).any(|pair| {
            pair[0] == "--port" && pair[1].parse::<u16>().is_ok_and(|port| ports.contains(&port))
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
        let all_free = ports.iter().all(|port| {
            std::net::TcpListener::bind((host, *port)).map(|listener| drop(listener)).is_ok()
        });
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
    run_options: RunOptions,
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

    fn skip_chatui_model_ensure(&self) -> bool {
        self.run_options.skip_chatui_model_ensure
    }

    fn serve_chatui_pwa_service_worker(&self) -> bool {
        self.run_options.chat_pwa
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

async fn create_app(
    provided_apikey: Option<String>,
    localhost: bool,
    log_request_info: bool,
    accelerator_backend: AcceleratorBackend,
    backend_config: LlamaCppBackendConfig,
    run_options: RunOptions,
) -> Router {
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
    // a previous run killed by a signal leaves its children alive; they hold the ports, the GTT
    // pool and their memory, so the next start would fail or thrash
    let backend_ports = [backend_config.llm_port, backend_config.embeddings_port];
    let reaped = reap_orphaned_backends(accelerator_backend.llamacpp_command(), &backend_ports);
    if reaped > 0 {
        info!("reaped {reaped} orphaned backend process(es) from a previous run");
        if !wait_for_free_ports("localhost", &backend_ports, std::time::Duration::from_secs(15)) {
            warn!("backend ports are still in use after reaping - start may fail");
        }
    }

    let llamacpp_llm_backend_controller = LlamaCppControllerAdapter::create_adapter(
        backend_config.llm_port,
        Some(LLAMACPP_LLM_TIMEOUT_SECS),
        accelerator_backend.llamacpp_command(),
        backend_config.llm_execdir.clone(),
    )
    .await;
    let llamacpp_embeddings_backend_controller = LlamaCppControllerAdapter::create_adapter(
        backend_config.embeddings_port,
        None,
        accelerator_backend.llamacpp_command(),
        backend_config.embeddings_execdir.clone(),
    )
    .await;

    let model_loader = StaticModelLoader::create_adapter(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../staticmodelconfig/static_config_files"),
        security_config.clone(),
    )
    .unwrap();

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
        accelerator_backend.environment_args(),
    );

    if run_options.skip_default_embedding_startup {
        info!("skipping default embedding-model startup (--no-default-embedding-startup)");
    } else {
        // start default embeddings-model
        let default_model = models_service.get_default_embeddingmodel_alias();
        // a failure here must not kill the gateway: on machines without spare
        // ram (or without the model file) this is a degraded, not a dead server
        if models_service
            .ensure_requested_embeddingmodel_is_served(&default_model)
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

    let path_to_stablediffusioncpp = PathBuf::from(STABLEDIFFUSIONCPP_EXEDIR)
        .join(accelerator_backend.stablediffusioncpp_command());
    let stable_diffusion_config_runner =
        StableDiffusionConfigRunnerAdapter::create_adapter(path_to_stablediffusioncpp);
    let stable_diffusion_service =
        DefaultStableDiffusionService::create_service(stable_diffusion_config_runner);

    // build configuration(s)
    let config = Arc::new(MyAppState {
        openai_chat_completions_service,
        openai_embeddings_service,
        languagemodelmanager_service,
        embeddingmodelmanager_service,
        models_service,
        stable_diffusion_service,
        run_options: run_options.clone(),
    });

    let router = Router::new()
        .merge(application::open_ai_router(
            config.clone(),
            security_config.clone(),
        ))
        .merge(application::stable_diffusion_router(
            config.clone(),
            security_config.clone(),
        ))
        .merge(application::model_manager_router(config, security_config));

    if log_request_info {
        router.layer(axum::middleware::from_fn(
            application::middleware::request_logger,
        ))
    } else {
        router
    }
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
        llamacpp_backend,
        backend_config,
        run_options,
    ) = {
        let mut port = None;
        let mut api_key = None;
        let mut log_request_info = false;
        let mut no_https = false;
        let mut override_host = None;
        let mut llamacpp_backend = AcceleratorBackend::default();
        // env (or built-in defaults) provide the baseline; CLI flags below win
        let mut backend_config = LlamaCppBackendConfig::default();
        let mut run_options = RunOptions::default();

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

            if a == "--no-default-embedding-startup" {
                run_options.skip_default_embedding_startup = true;
            }

            if a == "--no-chatui-model-ensure" {
                run_options.skip_chatui_model_ensure = true;
            }

            if a == "--chat-pwa" {
                run_options.chat_pwa = true;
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

            if a == "--rocm" {
                llamacpp_backend = AcceleratorBackend::RocM;
            }

            if a == "--vulkan" {
                llamacpp_backend = AcceleratorBackend::Vulkan;
            }
        }
        let port = match port {
            Some(p) => p,
            None if no_https => 8080,
            None => 8443,
        };
        let host = override_host.unwrap_or(IpAddr::V4(Ipv4Addr::from([0, 0, 0, 0])));
        (
            host,
            port,
            !no_https,
            api_key,
            log_request_info,
            llamacpp_backend,
            backend_config,
            run_options,
        )
    };

    let app = create_app(
        provided_api_key,
        host == IpAddr::V4(Ipv4Addr::from([127, 0, 0, 1])),
        provided_log_request_info,
        llamacpp_backend,
        backend_config,
        run_options,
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

    if let Some(tls_config) = tls_config {
        axum_server::bind_rustls(addr, tls_config)
            .serve(app_service)
            .await
            .unwrap_or_else(|_| panic!("error serving via tls on {addr}"));
    } else {
        axum_server::bind(addr)
            .serve(app_service)
            .await
            .unwrap_or_else(|_| panic!("error serving without tls on {addr}"));
    }

    info!("server shutdown");
}
