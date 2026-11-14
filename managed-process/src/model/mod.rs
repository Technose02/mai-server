//! Messages exchanged between a backend and its controller, and the states a backend can be in.
//!
//! `ProcessStarted` is sent when the child is actually ready to serve (for llama.cpp: the
//! `listening on http` line), not when it was spawned. `ProcessFinished` carries the exit status
//! when the child died on its own; `ProcessRefused` is the *opposite* case — a backend that decided
//! not to start at all (the memory guard said no, the port is taken) and says why. A refusal is not
//! a crash: the wait loop must stop retrying and the reason belongs in the client's answer (D68).
//!
//! `Stopping(current, Some(next))` is a switch: the current process is being killed and `next`
//! will be started as soon as it is gone. `Stopping(current, None)` is a plain stop.

use core::fmt::Debug as TDebug;
use std::process::ExitStatus;
pub use tokio::sync::oneshot::Sender as OneShotSender;

pub enum ProcessProtocol<ProcessConfig>
where
    ProcessConfig: Clone + PartialEq + TDebug + Send + 'static,
{
    // sent by process
    ProcessStarted,
    ProcessFinished(Option<ExitStatus>),
    /// The backend refused to start the configuration it was given, for this reason. Never a crash:
    /// nothing was spawned, so retrying the same configuration cannot help.
    ProcessRefused(String),

    // sent by controller
    StartProcess(ProcessConfig),
    StopProcess,
    ReadProcessState(OneShotSender<ProcessState<ProcessConfig>>),
    /// The last refusal, with the configuration it was for: `(config, reason)`.
    ReadRefusal(OneShotSender<Option<(ProcessConfig, String)>>),
}

#[derive(Clone, Debug)]
pub enum ProcessState<ProcessConfig>
where
    ProcessConfig: Clone + PartialEq + TDebug + Send + 'static,
{
    // the process has not stopped or not started yet
    Stopped,

    // process is stopping ; provides current config as well as optionally the next config to use (if set this state will transition to starting with the next_config, else it will transition to stopped)
    Stopping(ProcessConfig, Option<ProcessConfig>),

    // process is running with given configuration
    Running(ProcessConfig),

    // process is starting using given configuration
    Starting(ProcessConfig),
}
