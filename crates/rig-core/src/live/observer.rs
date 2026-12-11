//! Privacy-preserving session observation for live voice wires.
//!
//! Observations happen at the [`LinkSession`](crate::session::LinkSession)
//! edge, never inside a pure [`Machine`](crate::session::Machine). Handshake
//! headers and credentials never cross into [`LinkObserver`].

use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;

use super::control::{CommandId, parse_prefixed_wire_id};
use super::json::OptStr;
use super::{LiveEvent, LiveLane, LiveWire};
use crate::error::ProviderError;
use crate::session::SessionTap;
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
        /// Lane name (`"control"` or `"audio"`).
        lane: &'a str,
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
}

/// Sink installed on a [`LinkSession`](crate::session::LinkSession) to observe
/// wire frames, startup outcomes, and machine-local decisions without ever
/// receiving handshake headers or credentials.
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

#[derive(Deserialize)]
struct FrameHead<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: OptStr<'a>,
    #[serde(default, borrow)]
    client_event_id: OptStr<'a>,
}

fn lane_name(lane: LiveLane) -> &'static str {
    match lane {
        LiveLane::Control => "control",
        LiveLane::Audio => "audio",
    }
}

fn is_audio_frame_kind(kind: &str) -> bool {
    matches!(
        kind,
        "session.input_audio.append"
            | "session.output_audio.delta"
            | "input_audio_buffer.append"
            | "response.output_audio.delta"
            | "response.audio.delta"
    )
}

fn is_gemini_audio_frame(frame: &str) -> bool {
    frame.contains("\"realtimeInput\"")
        || frame.contains("\"inlineData\"")
        || frame.contains("\"inline_data\"")
}

fn is_audio_frame(kind: &str, frame: &str) -> bool {
    is_audio_frame_kind(kind) || (kind.is_empty() && is_gemini_audio_frame(frame))
}

fn is_startup_frame(kind: &str, frame: &str) -> bool {
    matches!(kind, "session.start" | "session.update")
        || (kind.is_empty() && frame.trim_start().starts_with("{\"setup\""))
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
    Frame {
        lane: &'static str,
        frame: String,
        command: Option<CommandId>,
    },
}

/// Edge-side observer adapter stored inside [`LinkSession`](crate::session::LinkSession).
pub(crate) struct LiveTap {
    observer: Arc<dyn LinkObserver>,
    options: ObserverOptions,
    prefix: &'static str,
    phase: StartupPhase,
    startup_settled: bool,
    saw_startup_frame: bool,
    pending_send: Option<PendingSend>,
}

impl LiveTap {
    pub(crate) fn new(
        observer: Arc<dyn LinkObserver>,
        options: ObserverOptions,
        prefix: &'static str,
    ) -> Self {
        Self {
            observer,
            options,
            prefix,
            phase: StartupPhase::Dialing,
            startup_settled: false,
            saw_startup_frame: false,
            pending_send: None,
        }
    }

    fn settle(&mut self, outcome: StartupOutcome) {
        if !self.startup_settled {
            self.startup_settled = true;
            self.observer
                .observe(LinkObservation::StartupOutcome(outcome));
        }
    }
}

impl Drop for LiveTap {
    fn drop(&mut self) {
        if !self.startup_settled {
            self.settle(StartupOutcome::Interrupted { phase: self.phase });
        }
    }
}

impl<W: LiveWire> SessionTap<W, LiveEvent> for LiveTap {
    fn on_opened(&mut self) {
        if self.phase == StartupPhase::Dialing {
            self.phase = StartupPhase::Starting;
        }
    }

    fn on_dial_failed(&mut self, error: &ProviderError) {
        self.settle(StartupOutcome::Failed {
            phase: self.phase,
            detail: scrubbed_error_detail(error),
        });
    }

    fn prepare_send(&mut self, lane: LiveLane, frame: &String) {
        self.pending_send = None;
        let head = serde_json::from_str::<FrameHead<'_>>(frame).ok();
        let kind = head.as_ref().map_or("", |h| h.kind.as_str());
        if !self.saw_startup_frame && lane == LiveLane::Control && is_startup_frame(kind, frame) {
            self.pending_send = Some(PendingSend::Startup(frame.clone()));
            return;
        }
        if !self.options.observe_audio && (lane == LiveLane::Audio || is_audio_frame(kind, frame)) {
            return;
        }
        let command = head
            .as_ref()
            .and_then(|h| h.client_event_id.as_option())
            .and_then(|wire| parse_prefixed_wire_id(self.prefix, wire));
        self.pending_send = Some(PendingSend::Frame {
            lane: lane_name(lane),
            frame: frame.clone(),
            command,
        });
    }

    fn commit_send(&mut self, ok: bool) {
        let Some(pending) = self.pending_send.take() else {
            return;
        };
        if !ok {
            return;
        }
        match pending {
            PendingSend::Startup(frame) => {
                self.saw_startup_frame = true;
                self.observer
                    .observe(LinkObservation::Startup { frame: &frame });
            }
            PendingSend::Frame {
                lane,
                frame,
                command,
            } => {
                self.observer.observe(LinkObservation::Sent {
                    lane,
                    frame: &frame,
                    command,
                });
            }
        }
    }

    fn on_received(&mut self, frame: &String) {
        let head = serde_json::from_str::<FrameHead<'_>>(frame).ok();
        let kind = head.as_ref().map_or("", |h| h.kind.as_str());
        if !self.options.observe_audio && is_audio_frame(kind, frame) {
            return;
        }
        self.observer.observe(LinkObservation::Received { frame });
    }

    fn on_event(&mut self, event: &LiveEvent) {
        if matches!(event, LiveEvent::Ready { .. }) {
            self.phase = StartupPhase::Ready;
            self.settle(StartupOutcome::Ready);
        } else if !self.startup_settled
            && let LiveEvent::Error(super::LiveError::Provider {
                class: super::ErrorClass::EndsSession,
                code,
                ..
            }) = event
        {
            let detail = match code.as_deref() {
                Some(code) => format!("provider error ({code})"),
                None => "provider error".to_owned(),
            };
            self.settle(StartupOutcome::Failed {
                phase: self.phase,
                detail,
            });
        }
    }

    fn on_note(&mut self, kind: &'static str, detail: &Value) {
        self.observer
            .observe(LinkObservation::Decision { kind, detail });
    }

    fn on_session_ended(&mut self, error: Option<&ProviderError>) {
        if !self.startup_settled {
            match error {
                Some(err) => self.settle(StartupOutcome::Failed {
                    phase: self.phase,
                    detail: scrubbed_error_detail(err),
                }),
                None => self.settle(StartupOutcome::Interrupted { phase: self.phase }),
            }
        }
    }
}
