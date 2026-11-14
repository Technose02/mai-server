//! The state machine behind `BackendController`.
//!
//! All transitions are driven by four inputs: a `StartProcess` request, a `StopProcess` request, a
//! `ProcessFinished` report from the backend, and a `ProcessRefused` one. The interesting rules:
//!
//! * a start request whose config equals the current (or the queued next) config is a no-op —
//!   this is what makes "same process, different request" cheap;
//! * a start request that differs while running queues the new config and cancels the current
//!   process, so a burst of switches collapses into the last one;
//! * a backend that dies without a queued successor leaves the state at `Stopped`, which is what
//!   the gateway's wait loop watches to notice a crash loop;
//! * a backend that **refuses** also leaves the state at `Stopped`, but records `(config, reason)`
//!   so the waiter can tell "this cannot start" from "this keeps dying" (D68) — the state itself
//!   stays a plain state, because a refusal says nothing about the next request's configuration.

use crate::{ProcessProtocol, ProcessState, RunBackendProcess};
use std::{
    fmt::Debug,
    process::ExitStatus,
    sync::{Arc, Mutex},
};
use tokio::sync::{
    mpsc::Sender as MpscSender,
    oneshot::{Sender as OneShotSender, channel as oneshot_channel},
};
use tracing::error;

pub struct ProcessStateManager<Backend, ProcessConfig>
where
    ProcessConfig: Clone + PartialEq + Debug + Send + 'static,
{
    backend: Backend,
    state: Option<ProcessState<ProcessConfig>>,
    optional_cancel_sender: Arc<Mutex<Option<OneShotSender<bool>>>>,
    controller_sender_proto: MpscSender<ProcessProtocol<ProcessConfig>>,
    /// The last deliberate refusal: the configuration it was for, the backend's reason and whether
    /// the waiter may retry it (D68). `None` until something refuses; overwritten by the next refusal.
    refusal: Option<(ProcessConfig, String, bool)>,
}

impl<Backend, ProcessConfig> ProcessStateManager<Backend, ProcessConfig>
where
    ProcessConfig: Clone + PartialEq + Debug + Send + 'static,
    Backend: RunBackendProcess<ProcessConfig = ProcessConfig> + Send + 'static,
{
    pub fn new(
        backend: Backend,
        controller_sender: MpscSender<ProcessProtocol<ProcessConfig>>,
    ) -> Self {
        Self {
            backend,
            state: Some(ProcessState::<ProcessConfig>::Stopped),
            optional_cancel_sender: Arc::new(Mutex::new(None)),
            controller_sender_proto: controller_sender,
            refusal: None,
        }
    }

    pub fn controller_sender(&self) -> MpscSender<ProcessProtocol<ProcessConfig>> {
        self.controller_sender_proto.clone()
    }

    pub fn on_process_finished(&mut self, _optional_exit_status: Option<ExitStatus>) {
        let state = self.state.take();

        match state {
            Some(ProcessState::<ProcessConfig>::Stopping(_, Some(next_config_handle))) => {
                let (cancel_sender, cancel_receiver) = oneshot_channel::<bool>();
                let mut ocs = self.optional_cancel_sender.lock().unwrap();
                *ocs = Some(cancel_sender);
                self.backend.run_backend_process(
                    next_config_handle.clone(),
                    cancel_receiver,
                    self.controller_sender_proto.clone(),
                );
                self.state = Some(ProcessState::<ProcessConfig>::Starting(next_config_handle));
            }
            _ => self.state = Some(ProcessState::<ProcessConfig>::Stopped),
        }
    }

    pub fn on_process_started(&mut self) {
        if let Some(ProcessState::<ProcessConfig>::Starting(config)) = self.state.take() {
            self.state = Some(ProcessState::<ProcessConfig>::Running(config));
        } else {
            panic!("received 'ProcessStarted' but state is not 'Starting'")
        }
    }

    /// The backend declined to start at all (D68): nothing was spawned and retrying the same
    /// configuration cannot help. Leaves the state `Stopped` — exactly like a death — and records
    /// the refusal so the waiter can stop immediately and tell the client why.
    pub fn on_process_refused(&mut self, reason: String, retryable: bool) {
        match self.state.take() {
            Some(ProcessState::<ProcessConfig>::Starting(config)) => {
                // a refused start is not a running process: the state stays Stopped, exactly like a
                // death, and the *refusal* is what tells the waiter this is not a crash loop (D68)
                self.state = Some(ProcessState::<ProcessConfig>::Stopped);
                self.refusal = Some((config, reason, retryable));
            }
            other => {
                // a refusal can only answer a start; anything else is out of order, and clobbering
                // a running/stopping state here would lose a live process
                self.state = other;
                error!("received 'ProcessRefused' outside a start ('{reason}')");
            }
        }
    }

    /// Hands the last refusal to the waiter **once** (`take`). A refusal describes one attempt: if it
    /// stayed readable, the waiter's next poll would see it again after it had already re-issued the
    /// start — measured 2026-11-14: a transient refusal was retried, the second attempt passed the
    /// guard and began loading, and the *remembered* refusal then failed the request anyway.
    pub fn on_read_refusal(
        &mut self,
        back_chan: OneShotSender<Option<(ProcessConfig, String, bool)>>,
    ) {
        let _ = back_chan.send(self.refusal.take());
    }

    pub fn on_start_process(&mut self, config: ProcessConfig) {
        match &self.state {
            Some(ProcessState::<ProcessConfig>::Running(cur_config)) if *cur_config == config => {
                return;
            }
            Some(ProcessState::<ProcessConfig>::Starting(starting_config))
                if *starting_config == config =>
            {
                return;
            }
            Some(ProcessState::<ProcessConfig>::Stopping(_, Some(next_config)))
                if *next_config == config =>
            {
                return;
            }
            _ => {}
        }

        let state = self.state.take();
        match state {
            Some(ProcessState::<ProcessConfig>::Running(old_config)) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(
                    old_config,
                    Some(config),
                ));

                if let Some(cancel_sender) = self.optional_cancel_sender.lock().unwrap().take() {
                    cancel_sender.send(true).unwrap();
                } else {
                    error!("err: expected cancel_sender to be available but was None");
                }
            }
            Some(ProcessState::<ProcessConfig>::Starting(old_config)) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(
                    old_config,
                    Some(config),
                ));
                if let Some(cancel_sender) = self.optional_cancel_sender.lock().unwrap().take() {
                    cancel_sender.send(true).unwrap();
                } else {
                    error!("err: expected cancel_sender to be available but was None");
                }
            }
            Some(ProcessState::<ProcessConfig>::Stopping(old_config, _)) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(
                    old_config,
                    Some(config),
                ));
            }
            Some(ProcessState::<ProcessConfig>::Stopped) => {
                let (cancel_sender, cancel_receiver) = oneshot_channel::<bool>();
                let mut ocs = self.optional_cancel_sender.lock().unwrap();
                *ocs = Some(cancel_sender);
                self.backend.run_backend_process(
                    config.clone(),
                    cancel_receiver,
                    self.controller_sender(),
                );
                self.state = Some(ProcessState::<ProcessConfig>::Starting(config));
            }
            _ => unreachable!(),
        }
    }

    pub fn on_stop_process(&mut self) {
        match &self.state {
            Some(ProcessState::Stopped) | Some(ProcessState::Stopping(_, None)) => return,
            _ => {}
        }
        let state = self.state.take();

        match state {
            Some(ProcessState::<ProcessConfig>::Running(cfg)) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(cfg, None));
                if let Some(cancel_sender) = self.optional_cancel_sender.lock().unwrap().take() {
                    cancel_sender.send(true).unwrap();
                }
            }
            Some(ProcessState::<ProcessConfig>::Starting(cfg)) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(cfg, None));
                if let Some(cancel_sender) = self.optional_cancel_sender.lock().unwrap().take() {
                    cancel_sender.send(true).unwrap();
                }
            }
            Some(ProcessState::<ProcessConfig>::Stopping(cfg, Some(_))) => {
                self.state = Some(ProcessState::<ProcessConfig>::Stopping(cfg, None));
            }
            _ => unreachable!(),
        }
    }

    pub fn on_read_config(&self, back_chan: OneShotSender<ProcessState<ProcessConfig>>) {
        back_chan.send(self.state.clone().unwrap()).unwrap();
    }
}
