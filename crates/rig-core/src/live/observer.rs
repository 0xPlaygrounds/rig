//! Privacy-preserving session observation for live voice wires.
//!
//! Observations happen at the [`LinkSession`](crate::session::LinkSession)
//! edge, never inside a pure [`Machine`](crate::session::Machine). Handshake
//! headers and credentials never cross into [`LinkObserver`].

use std::sync::Arc;

use serde_json::Value;

use super::control::{CommandId, parse_prefixed_wire_id};
use super::{LiveEvent, LiveLane, LiveWire};
use crate::error::ProviderError;
use crate::session::{LinkHealth, SessionTap};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};

/// Last startup phase reached by a live session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartupPhase {
    /// Opening the transport connection.
    Dialing,
    /// Transport is open; waiting for the provider's ready event.
    Starting,
    /// The provider reported the session ready.
    Ready,
}

/// Result of starting a live session, emitted once per observed session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StartupOutcome {
    /// The session reached [`LiveEvent::Ready`].
    Ready,
    /// Startup failed before reaching ready. `detail` is scrubbed of raw
    /// provider bodies and credentials.
    Failed {
        /// Phase in which startup failed.
        phase: StartupPhase,
        /// Scrubbed summary of why startup failed.
        detail: String,
    },
    /// The session was closed or dropped before startup completed.
    Interrupted {
        /// Last phase reached before interruption.
        phase: StartupPhase,
    },
}

/// One privacy-preserving observation emitted by an observed live session.
#[derive(Debug)]
pub enum LinkObservation<'a> {
    /// Exact startup frame handed to the wire (e.g. `session.start`).
    Startup {
        /// Serialized JSON startup frame.
        frame: &'a str,
    },
    /// Completed wire send of a frame (audio frames excluded unless
    /// [`ObserverOptions::observe_audio`] is `true`).
    Sent {
        /// Lane the frame was sent on.
        lane: LiveLane,
        /// Serialized JSON frame.
        frame: &'a str,
        /// Correlated command id when the frame carried `client_event_id`.
        command: Option<CommandId>,
    },
    /// Received wire frame (audio frames excluded unless
    /// [`ObserverOptions::observe_audio`] is `true`).
    Received {
        /// Raw JSON frame text received from the link.
        frame: &'a str,
    },
    /// Terminal outcome of the session's startup sequence.
    StartupOutcome(StartupOutcome),
    /// Machine-local decision note (such as utterance admission decisions).
    Decision {
        /// Stable machine-readable decision category.
        kind: &'a str,
        /// Structured decision details.
        detail: &'a Value,
    },
    /// Periodic content-free transport health snapshot emitted by
    /// [`LinkSession::with_heartbeat`](crate::session::LinkSession::with_heartbeat).
    Health(LinkHealth),
}

/// Sink installed on a [`LinkSession`](crate::session::LinkSession) to observe
/// wire frames, startup outcomes, and machine-local decisions without ever
/// receiving handshake headers or credentials.
///
/// Non-audio frames (including prompt text, transcripts, and provider session
/// handles such as Gemini resumption handles) are delivered verbatim to the
/// sink, so install observers only on trusted diagnostic sinks and avoid
/// logging raw frames wholesale to untrusted destinations.
pub trait LinkObserver: WasmCompatSend + WasmCompatSync + 'static {
    /// Record one observation.
    fn observe(&self, observation: LinkObservation<'_>);
}

/// Controls which optional observations a [`LinkObserver`] receives.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ObserverOptions {
    /// When `true`, include inbound and outbound audio frames in
    /// [`LinkObservation::Sent`] and [`LinkObservation::Received`]. Default is
    /// `false`.
    pub observe_audio: bool,
}

fn scrubbed_error_detail(error: &ProviderError) -> String {
    match error {
        ProviderError::ProviderResponse(resp) => match resp.status {
            Some(status) => format!("HTTP {} ({})", status.as_u16(), resp.failure_class()),
            None => format!("provider error ({})", resp.failure_class()),
        },
        other => format!("session error ({})", other.failure_class()),
    }
}

enum PendingSend {
    Startup(String),
    Frame(LiveLane, String, Option<CommandId>),
}

/// Edge-side observer adapter stored inside [`LinkSession`](crate::session::LinkSession).
pub(crate) struct LiveTap {
    observer: Arc<dyn LinkObserver>,
    options: ObserverOptions,
    prefix: &'static str,
    is_audio_frame: fn(&serde_json::Map<String, Value>) -> bool,
    is_startup_frame: fn(&serde_json::Map<String, Value>) -> bool,
    startup: Option<StartupPhase>,
    saw_startup_frame: bool,
    pending_send: Option<PendingSend>,
}

impl LiveTap {
    pub(crate) fn new(
        observer: Arc<dyn LinkObserver>,
        options: ObserverOptions,
        prefix: &'static str,
        is_audio_frame: fn(&serde_json::Map<String, Value>) -> bool,
        is_startup_frame: fn(&serde_json::Map<String, Value>) -> bool,
    ) -> Self {
        Self {
            observer,
            options,
            prefix,
            is_audio_frame,
            is_startup_frame,
            startup: Some(StartupPhase::Dialing),
            saw_startup_frame: false,
            pending_send: None,
        }
    }

    /// Treat malformed or truncated frames as audio so they cannot leak.
    fn visible(&self, frame: &str) -> Option<(bool, Option<CommandId>)> {
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(frame) else {
            return self.options.observe_audio.then_some((false, None));
        };
        let audio = (self.is_audio_frame)(&map);
        if audio && !self.options.observe_audio {
            return None;
        }
        let startup = !audio && (self.is_startup_frame)(&map);
        let command = map
            .get("client_event_id")
            .and_then(Value::as_str)
            .and_then(|wire| parse_prefixed_wire_id(self.prefix, wire));
        Some((startup, command))
    }

    fn settle(&mut self, outcome: impl FnOnce(StartupPhase) -> StartupOutcome) {
        if let Some(phase) = self.startup.take() {
            self.observer
                .observe(LinkObservation::StartupOutcome(outcome(phase)));
        }
    }

    fn ended(&mut self, error: Option<&ProviderError>) {
        self.settle(|phase| match error {
            Some(error) => StartupOutcome::Failed {
                phase,
                detail: scrubbed_error_detail(error),
            },
            None => StartupOutcome::Interrupted { phase },
        });
    }
}

impl Drop for LiveTap {
    fn drop(&mut self) {
        self.ended(None);
    }
}

impl<W: LiveWire, E> SessionTap<W, LiveEvent<E>> for LiveTap {
    fn on_opened(&mut self) {
        if self.startup.is_some() {
            self.startup = Some(StartupPhase::Starting);
        }
    }

    fn on_dial_failed(&mut self, error: &ProviderError) {
        self.ended(Some(error));
    }

    fn prepare_send(&mut self, lane: LiveLane, frame: &String) {
        self.pending_send = self.visible(frame).map(|(startup, command)| {
            let frame = frame.clone();
            if !self.saw_startup_frame && lane == LiveLane::Control && startup {
                PendingSend::Startup(frame)
            } else {
                PendingSend::Frame(lane, frame, command)
            }
        });
    }

    fn commit_send(&mut self, ok: bool) {
        match self.pending_send.take().filter(|_| ok) {
            Some(PendingSend::Startup(frame)) => {
                self.saw_startup_frame = true;
                self.observer
                    .observe(LinkObservation::Startup { frame: &frame });
            }
            Some(PendingSend::Frame(lane, frame, command)) => {
                self.observer.observe(LinkObservation::Sent {
                    lane,
                    frame: &frame,
                    command,
                });
            }
            None => {}
        }
    }

    fn on_received(&mut self, frame: &String) {
        if self.visible(frame).is_some() {
            self.observer.observe(LinkObservation::Received { frame });
        }
    }

    fn on_event(&mut self, event: &LiveEvent<E>) {
        match event {
            LiveEvent::Ready { .. } => self.settle(|_| StartupOutcome::Ready),
            LiveEvent::Error(err) | LiveEvent::Refused { error: err, .. } => {
                let detail = match err {
                    super::LiveError::Provider {
                        class: super::ErrorClass::EndsSession,
                        ..
                    } => "provider error",
                    super::LiveError::Closed { .. } => "provider closed",
                    _ => return,
                };
                self.settle(|phase| StartupOutcome::Failed {
                    phase,
                    detail: detail.to_owned(),
                });
            }
            _ => {}
        }
    }

    fn on_note(&mut self, kind: &'static str, detail: &Value) {
        self.observer
            .observe(LinkObservation::Decision { kind, detail });
    }

    fn on_health(&mut self, health: LinkHealth) {
        self.observer.observe(LinkObservation::Health(health));
    }

    fn on_session_ended(&mut self, error: Option<&ProviderError>) {
        self.ended(error);
    }
}
