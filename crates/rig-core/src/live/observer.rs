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
    /// Periodic content-free transport health snapshot emitted by
    /// [`LinkSession::with_heartbeat`](crate::session::LinkSession::with_heartbeat).
    Health(LinkHealth),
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

fn lane_name(lane: LiveLane) -> &'static str {
    match lane {
        LiveLane::Control => "control",
        LiveLane::Audio => "audio",
    }
}

struct FrameClass {
    is_audio: bool,
    is_startup: bool,
    command: Option<CommandId>,
}

fn is_openai_audio_kind(kind: &str) -> bool {
    matches!(
        kind,
        "session.input_audio.append"
            | "session.output_audio.delta"
            | "input_audio_buffer.append"
            | "response.output_audio.delta"
            | "response.audio.delta"
    )
}

fn is_gemini_audio_object(map: &serde_json::Map<String, Value>) -> bool {
    let realtime_audio = map
        .get("realtimeInput")
        .and_then(Value::as_object)
        .is_some_and(|ri| {
            ri.contains_key("audio")
                || ri.contains_key("mediaChunks")
                || ri.contains_key("media_chunks")
        });
    if realtime_audio {
        return true;
    }
    map.get("serverContent")
        .and_then(|sc| sc.get("modelTurn"))
        .and_then(|mt| mt.get("parts"))
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|part| {
                part.as_object().is_some_and(|obj| {
                    obj.contains_key("inlineData") || obj.contains_key("inline_data")
                })
            })
        })
}

/// Structurally classify a JSON wire frame. Unparseable or non-object frames
/// fail closed (`is_audio = true`) so truncated audio frames never leak when
/// `observe_audio` is `false`.
fn classify_frame(prefix: &str, frame: &str) -> FrameClass {
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(frame) else {
        return FrameClass {
            is_audio: true,
            is_startup: false,
            command: None,
        };
    };
    let kind = map.get("type").and_then(Value::as_str);
    let is_audio = kind.is_some_and(is_openai_audio_kind) || is_gemini_audio_object(&map);
    let is_startup = !is_audio
        && (matches!(kind, Some("session.start" | "session.update"))
            || (kind.is_none() && map.contains_key("setup")));
    let command = map
        .get("client_event_id")
        .and_then(Value::as_str)
        .and_then(|wire| parse_prefixed_wire_id(prefix, wire));
    FrameClass {
        is_audio,
        is_startup,
        command,
    }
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
        let class = classify_frame(self.prefix, frame);
        if !self.options.observe_audio && class.is_audio {
            return;
        }
        if !self.saw_startup_frame && lane == LiveLane::Control && class.is_startup {
            self.pending_send = Some(PendingSend::Startup(frame.clone()));
            return;
        }
        self.pending_send = Some(PendingSend::Frame {
            lane: lane_name(lane),
            frame: frame.clone(),
            command: class.command,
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
        let class = classify_frame(self.prefix, frame);
        if !self.options.observe_audio && class.is_audio {
            return;
        }
        self.observer.observe(LinkObservation::Received { frame });
    }

    fn on_event(&mut self, event: &LiveEvent) {
        match event {
            LiveEvent::Ready { .. } => {
                self.phase = StartupPhase::Ready;
                self.settle(StartupOutcome::Ready);
            }
            LiveEvent::Error(err) | LiveEvent::Refused { error: err, .. }
                if !self.startup_settled =>
            {
                let detail = match err {
                    super::LiveError::Provider {
                        class: super::ErrorClass::EndsSession,
                        ..
                    } => Some("provider error"),
                    super::LiveError::Closed { .. } => Some("provider closed"),
                    _ => None,
                };
                if let Some(detail) = detail {
                    self.settle(StartupOutcome::Failed {
                        phase: self.phase,
                        detail: detail.to_owned(),
                    });
                }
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
