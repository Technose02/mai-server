//! A small supervisor for "one long-running child process that can be replaced".
//!
//! A backend implements [`RunBackendProcess`]; [`BackendController`] owns the state machine and
//! exposes `start` / `stop` / `read_state`. The state machine compares config values to decide
//! whether a request needs a restart, so a config type must implement `PartialEq` with the
//! semantics its backend wants — for llama.cpp that is the *group key*, not the whole command
//! line.
//!
//! # States
//!
//! `Stopped → Starting → Running → Stopping → Stopped`, plus
//! `Stopping(current, Some(next))`, which means "kill the current process and start `next` as
//! soon as it is gone". That queue is what keeps a burst of model switches from losing the
//! newest request.
//!
//! Cancellation is a `oneshot::Sender<bool>` handed to the backend; the backend kills the child
//! and reports `ProcessFinished`.

mod backendcontroller;
mod model;
mod statemanager;

pub use backendcontroller::BackendController;
pub use model::ProcessProtocol;
pub use model::ProcessState;
pub(crate) use statemanager::ProcessStateManager;

pub trait RunBackendProcess {
    type ProcessConfig: Clone + PartialEq + core::fmt::Debug + Send + 'static;

    fn run_backend_process(
        &self,
        process_config: Self::ProcessConfig,
        cancel_receiver: tokio::sync::oneshot::Receiver<bool>,
        notifier: tokio::sync::mpsc::Sender<ProcessProtocol<Self::ProcessConfig>>,
    );
}
