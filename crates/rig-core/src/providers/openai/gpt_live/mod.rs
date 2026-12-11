//! GPT Live as a live voice machine. [`GptLive`] speaks the live-sessions
//! events over a WebSocket ([`GptLive::new`]) or over the data channel of a
//! session whose audio is on tracks ([`GptLive::for_call`]), where the
//! offer starts the session and the machine sends no start. The provider
//! owns the turns and the interruption: its audio is one continuous stream
//! with no reply ids, in its events or on its track, so the machine starts
//! a reply at the first sound, transcript or delegation after silence and
//! ends it after one second of silence, also a reply that never sounded.
//! Silence before a reply first sounds is no reply's audio and is not
//! counted as held back. On a track, silence is a frame with no sample
//! louder than 64. A tool call is a delegation to the client, answered as
//! commentary: it belongs to the reply in progress, or begins one, which
//! says its answer if that comes before the silence ends it. It takes a
//! result after that end, unless the reply was cut before it. Text is taken
//! only by a session with a Responses backend: any other answers it with an
//! error event.
//!
//! The provider takes no cut. A cut holds the reply's audio back until the
//! provider falls silent, sounds or speaks again after it heard the person,
//! or delegates, whichever comes first; the reply ends there and the next
//! begins. A close before the session is ready closes the link. After
//! that it is the provider's to confirm with its last event: with none in
//! ten seconds the session fails as a close that timed out.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::openai::{OpenAIConfig, gpt_live::GptLive};
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::from_env()?;
//! let setup = LiveSetup { model: "gpt-live-1".into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = LinkSession::open(GptLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::{Value, json};

use super::OpenAIConfig;
use super::realtime::parse_provider_error;
use crate::error::{EncodeError, LinkError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Answer, AudioFormat, AudioRoute, CommandId, CommandIds, ErrorClass, ErrorPolicy, LiveChannel,
    LiveControl, LiveError, LiveEvent, LiveInput, LiveLane, LiveMachine, LiveMedia, LiveOptions,
    LiveSetup, LiveSocket, LiveWire, Offer, RawFrame, Receipt, Receipts, Replies, ReplyStatus,
    Voice, admit, closed, decode, encode_audio_frame, parse_object, send, send_mic_frame,
    send_typed, text,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The audio of a live session on a socket: PCM at 24 kHz, both ways.
const FORMAT: AudioFormat = AudioFormat::pcm16(24_000);

/// The loudest sample of silence. A track's codec does not give back the
/// zeros the provider sends between replies.
const HUSH: u16 = 64;

/// How long the provider's last event is waited for after a close was
/// sent. Past it the session fails as a close that timed out.
const CLOSE_WAIT: Duration = Duration::from_secs(10);

impl OpenAIConfig {
    /// The handshake request of a GPT Live WebSocket. The model is named in
    /// the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = crate::ws_client::websocket_url(&self.base_url, "live/sessions")
            .map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The request that begins a GPT Live session with an offer, without
    /// its body: `POST` to the sessions endpoint, authenticated.
    pub fn live_sessions(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = format!("{}/live/sessions", self.base_url.trim_end_matches('/'));
        let request = Request::builder().method(http::Method::POST).uri(url);
        let request = request.header(http::header::CONTENT_TYPE, "application/json");
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The offer that begins a GPT Live session over a peer connection:
    /// the session description `offer` with `session`, the setup
    /// [`GptLive::for_call`] returned. The answer's id is the session's.
    pub fn live_offer(&self, session: &Value, offer: String) -> Result<Offer, EncodeError> {
        let (parts, NoBody) = self.live_sessions()?.into_parts();
        let body = json!({"session": session, "transport": {"type": "webrtc", "sdp": offer}});
        let request = Request::from_parts(parts, body.to_string().into());
        Ok(Offer::json(request, |_, body| {
            let reply: Value = serde_json::from_slice(body)?;
            let sdp = text(&reply, "/transport/sdp").to_owned();
            let id = Some(text(&reply, "/session/id").to_owned()).filter(|id| !id.is_empty());
            Ok(Answer { sdp, id })
        }))
    }
}

/// The GPT Live machine.
pub struct GptLive<W = LiveSocket> {
    setup: Option<LiveSetup>,
    options: LiveOptions,
    ids: CommandIds,
    receipts: Receipts,
    ready: bool,
    replies: Replies,
    /// Bytes of silence since the reply in progress last sounded, or since
    /// it began, and whether it has sounded.
    quiet: u64,
    sounded: bool,
    /// The provider transcribed the person since the reply in progress was cut.
    heard: bool,
    /// When the provider's last event is due, once a close was sent.
    closing: Option<Duration>,
    wire: PhantomData<fn() -> W>,
}

impl GptLive {
    /// A machine for a WebSocket that starts its session with `setup`.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self::on_wire(Some(setup), FORMAT, "c")
    }

    /// A machine for the data channel of a session begun with an offer,
    /// and the session that offer carries: give it to
    /// [`live_offer`](OpenAIConfig::live_offer). The machine sends no start.
    /// `heard` is the format the app decodes the session's track to.
    #[must_use]
    pub fn for_call(setup: LiveSetup, heard: AudioFormat) -> (GptLive<LiveChannel>, Value) {
        let session = start::<LiveChannel>(setup);
        (GptLive::on_wire(None, heard, "c"), session)
    }
}

impl<W: LiveWire> GptLive<W> {
    fn on_wire(setup: Option<LiveSetup>, format: AudioFormat, prefix: &'static str) -> Self {
        Self {
            setup,
            options: LiveOptions::gpt_live(),
            ids: CommandIds::new(prefix),
            receipts: Receipts::default(),
            ready: false,
            replies: Replies::new(format),
            quiet: 0,
            sounded: false,
            heard: false,
            closing: None,
            wire: PhantomData,
        }
    }

    /// Replace all per-session [`LiveOptions`].
    #[must_use]
    pub fn with_options(mut self, options: LiveOptions) -> Self {
        self.options = options;
        self
    }

    /// Override the [`ErrorPolicy`] classifying provider error events.
    #[must_use]
    pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.options.error_policy = policy;
        self
    }

    /// Set the deadline for command receipts before emitting
    /// [`LiveError::ReceiptTimedOut`]. `None` disables receipt timeouts.
    #[must_use]
    pub fn with_receipt_deadline(mut self, deadline: Option<Duration>) -> Self {
        self.options.receipt_deadline = deadline;
        self
    }

    /// Enable or disable emitting unrecognized JSON frames as [`LiveEvent::Raw`].
    #[must_use]
    pub fn with_raw_events(mut self, enabled: bool) -> Self {
        self.options.raw_events = enabled;
        self
    }

    /// Override the `client_event_id` prefix for this machine so primary and
    /// sideband connections on one session never collide.
    #[must_use]
    pub fn with_command_prefix(mut self, prefix: &'static str) -> Self {
        self.ids = CommandIds::new(prefix);
        self
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }
}

mod wire;

use wire::{CommentaryAppend, GptLiveFrame, TextItem, TextItemCreate, TextPart, start};

impl<W: LiveWire> LiveMachine for GptLive<W> {
    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }
}

impl Voice for GptLive {
    const INPUT: AudioFormat = FORMAT;
    const OUTPUT: AudioFormat = FORMAT;
}

impl<W: LiveWire> Machine for GptLive<W> {
    type Link = W;
    type Command = LiveInput;
    type Event = LiveEvent;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput, W>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Opened(_) => {
                // The setup is the first frame, unless an offer carried it. A
                // request before the session started is refused.
                if let Some(setup) = self.setup.take() {
                    let session = start::<W>(setup);
                    send(out, json!({"type": "session.start", "session": session}))?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => return closed(close, out),
            Input::Failed(error) => return Err(error),
            Input::Tick => {
                for command in self.receipts.drain_expired(now) {
                    out.emit(LiveEvent::Error(LiveError::ReceiptTimedOut { command }))?;
                }
                if self.closing.is_some_and(|due| now >= due) {
                    return Err(LinkError::CloseTimedOut(CLOSE_WAIT).into());
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let Some(event) = parse_object::<GptLiveFrame<'_>>(&frame)? else {
            return Ok(ControlFlow::Continue(()));
        };
        match event.kind.as_str() {
            "session.started" if !std::mem::replace(&mut self.ready, true) => {
                let (session, model) = match event.session.0 {
                    Some(info) => (
                        Some(info.id.into_owned()).filter(|id| !id.is_empty()),
                        info.model.into_owned(),
                    ),
                    None => (None, String::new()),
                };
                out.emit(LiveEvent::Ready { session, model })?;
            }
            "session.output_audio.delta" if W::AUDIO == AudioRoute::Events => {
                self.hear(decode(event.delta.as_str())?, out)?;
            }
            "session.input_transcript.delta" => {
                self.heard |= self
                    .replies
                    .open()
                    .is_some_and(|reply| self.replies.is_cut(reply));
                out.emit(LiveEvent::Heard(event.delta.into_owned()))?;
            }
            "session.output_transcript.delta" => {
                let reply = self.speaking(self.heard, out)?;
                out.emit(LiveEvent::Said {
                    reply,
                    text: event.delta.into_owned(),
                })?;
            }
            "session.delegation.created" => {
                let Some(delegation) = event.delegation.0 else {
                    return Ok(ControlFlow::Continue(()));
                };
                if delegation.target.as_str() != "client" {
                    return Ok(ControlFlow::Continue(()));
                }
                let call = delegation.id.as_str();
                // A delegation named again is no new one, and begins no reply.
                if self.replies.made(call) {
                    return Ok(ControlFlow::Continue(()));
                }
                // A reply that was cut delegates nothing: the next one does.
                let reply = self.speaking(true, out)?;
                if let Some(called) = self.replies.call(reply, (call, ""), String::new())? {
                    out.emit(called)?;
                }
            }
            "session.commentary.appended"
            | "session.thinking.appended"
            | "session.instructions.appended"
            | "session.muted"
            | "session.unmuted"
            | "session.updated"
            | "session.decision_item.created"
            | "session.decision_item.deleted"
            | "response.item.created" => {
                if let Some(command) = event
                    .client_event_id
                    .as_option()
                    .and_then(|wire| self.ids.parse_wire_id(wire))
                    && self.receipts.take(command)
                {
                    let receipt = Receipt {
                        event_id: event
                            .event_id
                            .as_option()
                            .filter(|id| !id.is_empty())
                            .map(str::to_owned),
                        start_ms: event.start_ms.0,
                        end_ms: event.end_ms.0,
                    };
                    out.emit(LiveEvent::Accepted { command, receipt })?;
                }
            }
            "session.closed" => {
                // The provider sends no close frame: this side's close ends the link.
                out.emit(LiveEvent::Ended(event.reason.into_owned()))?;
                self.closing = None;
                out.close(None);
            }
            "error" => self.handle_error(event.client_event_id.as_option(), event.error, out)?,
            _ => {
                if self.options.raw_events {
                    out.emit(LiveEvent::Raw(RawFrame {
                        kind: event.kind.into_owned(),
                        body: frame,
                    }))?;
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    fn deadline(&self) -> Option<Duration> {
        match (self.closing, self.receipts.next_deadline()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

impl<W: LiveWire> GptLive<W> {
    /// The reply the provider speaks in now. With `next`, a reply that was
    /// cut is not it: that one ends here.
    fn speaking(&mut self, next: bool, out: &mut Tx<W, LiveEvent>) -> Result<u64, ProviderError> {
        let cut = |reply: &u64| next && self.replies.is_cut(*reply);
        if let Some(cut) = self.replies.open().filter(cut) {
            self.end(cut, out)?;
        }
        if let Some(reply) = self.replies.open() {
            return Ok(reply);
        }
        let reply = self.replies.start()?;
        out.emit(LiveEvent::ReplyStarted { reply })?;
        Ok(reply)
    }

    fn end(&mut self, reply: u64, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        (self.quiet, self.sounded, self.heard) = (0, false, false);
        // A delegation outlives the sound of its reply: its answer is said later.
        if let Some(ended) = self.replies.end(reply, ReplyStatus::Completed, false) {
            out.emit(ended)?;
        }
        Ok(())
    }

    /// One frame of the continuous output: sound begins a reply, a second of
    /// silence ends it, and the first silence ends one that was cut.
    fn hear(
        &mut self,
        data: bytes::Bytes,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        // A frame of no bytes is neither sound nor silence.
        if data.is_empty() {
            return Ok(());
        }
        // In its events the provider's silence is zeros.
        let hush = if W::AUDIO == AudioRoute::Track {
            HUSH
        } else {
            0
        };
        let pairs = data.chunks_exact(2);
        let tail_silent = pairs.remainder().first().is_none_or(|&odd| odd == 0);
        let silent = tail_silent
            && pairs.into_iter().all(|pair| match pair {
                [low, high] => i16::from_le_bytes([*low, *high]).unsigned_abs() <= hush,
                _ => true,
            });
        // One second of silence ends a reply. A format of no rate is taken as one of one sample.
        let second = u64::from(self.replies.format.rate.max(1)).saturating_mul(2);
        let reply = match (self.replies.open(), silent) {
            (None, true) => return Ok(()),
            (Some(reply), true) => reply,
            // What sounds after the provider heard the person is not the reply that was cut.
            (_, false) => self.speaking(self.heard, out)?,
        };
        let cut = self.replies.is_cut(reply);
        self.quiet = match silent {
            true => self.quiet.saturating_add(data.len() as u64),
            false => 0,
        };
        self.sounded |= !silent;
        // Silence before a reply first sounds is counted, and is not the reply's audio.
        if self.sounded
            && let Some(chunk) = self.replies.audio(Some(reply), None, data)
        {
            out.emit(LiveEvent::Audio(chunk))?;
        }
        if (cut && silent) || self.quiet >= second {
            self.end(reply, out)?;
        }
        Ok(())
    }

    fn handle_error(
        &mut self,
        top_client_event_id: Option<&str>,
        raw_error: Option<&serde_json::value::RawValue>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        let parsed = parse_provider_error(raw_error);
        let wire_id = top_client_event_id
            .or(parsed.client_event_id.as_deref())
            .or(parsed.event_id.as_deref());
        let command = wire_id
            .and_then(|id| self.ids.parse_wire_id(id))
            .filter(|&cmd| self.receipts.take(cmd));
        let class = self.options.error_policy.classify(
            parsed.code.as_deref(),
            parsed.param.as_deref(),
            &parsed.message,
        );
        let is_decision_failed = parsed.code.as_deref() == Some("decision_failed");
        let error = LiveError::Provider {
            code: parsed.code,
            message: parsed.message,
            param: parsed.param,
            command,
            class,
        };
        match class {
            ErrorClass::EndsSession => {
                for delegation in self.replies.drain_unsettled_calls() {
                    out.emit(LiveEvent::DecisionFailed {
                        delegation: Some(delegation),
                        error: error.clone(),
                    })?;
                }
                for pending_cmd in self.receipts.drain_all() {
                    let pending_error = match &error {
                        LiveError::Provider {
                            code,
                            message,
                            param,
                            class,
                            ..
                        } => LiveError::Provider {
                            code: code.clone(),
                            message: message.clone(),
                            param: param.clone(),
                            command: Some(pending_cmd),
                            class: *class,
                        },
                        other => other.clone(),
                    };
                    out.emit(LiveEvent::Refused {
                        command: pending_cmd,
                        error: pending_error,
                    })?;
                }
                match command {
                    Some(cmd) => out.emit(LiveEvent::Refused {
                        command: cmd,
                        error,
                    })?,
                    None => out.emit(LiveEvent::Error(error))?,
                }
                self.closing = None;
                out.close(None);
            }
            ErrorClass::Survivable => {
                if is_decision_failed {
                    let matched = match &error {
                        LiveError::Provider { param, message, .. } => self
                            .replies
                            .fail_waiting_call_named(param.as_deref(), message),
                        _ => None,
                    };
                    out.emit(LiveEvent::DecisionFailed {
                        delegation: matched,
                        error: error.clone(),
                    })?;
                }
                match command {
                    Some(cmd) => out.emit(LiveEvent::Refused {
                        command: cmd,
                        error,
                    })?,
                    None => out.emit(LiveEvent::Error(error))?,
                }
            }
        }
        Ok(())
    }

    fn ask(&mut self, now: Duration, input: LiveInput, out: &mut Tx<W, LiveEvent>) -> Turn {
        if let Err(refused) = admit(W::AUDIO, self.ready, &input) {
            match input {
                LiveInput::Control(command, _) => {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: refused,
                    })?;
                }
                LiveInput::Media(_) => out.emit(LiveEvent::Error(refused))?,
            }
            return Ok(ControlFlow::Continue(()));
        }
        match input {
            LiveInput::Media(LiveMedia::Track(data)) if self.ready => self.hear(data, out)?,
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                let append = encode_audio_frame(
                    r#"{"audio":""#,
                    &samples,
                    r#"","type":"session.input_audio.append"}"#,
                );
                send_mic_frame(out, now, append)?;
            }
            // A track sounds from the connection's start: what is read before the
            // session is ready is no reply's, and is not counted. The provider
            // decides when the person stopped.
            LiveInput::Media(LiveMedia::Track(_) | LiveMedia::EndOfSpeech) => {}
            LiveInput::Control(command, LiveControl::Text(said)) => {
                if let Err(limit_err) =
                    self.receipts
                        .register(command, now, self.options.receipt_deadline)
                {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: limit_err,
                    })?;
                    return Ok(ControlFlow::Continue(()));
                }
                let wire_id = self.ids.wire_id(command);
                send_typed(
                    out,
                    &TextItemCreate {
                        kind: "response.item.create",
                        client_event_id: &wire_id,
                        item: TextItem {
                            kind: "message",
                            role: "user",
                            content: [TextPart {
                                kind: "input_text",
                                text: &said,
                            }],
                        },
                    },
                )?;
            }
            // The provider takes no cut: the rest of the reply is held back here.
            LiveInput::Control(command, LiveControl::Cut { reply, played }) => {
                match self.replies.cut(reply, played) {
                    Ok(Some(_)) => out.emit(LiveEvent::NotTruncated { reply })?,
                    Ok(None) => {}
                    Err(unknown) => out.emit(LiveEvent::Refused {
                        command,
                        error: unknown,
                    })?,
                }
            }
            LiveInput::Control(command, LiveControl::ToolResult { call, output }) => {
                if let Err(limit_err) = self
                    .receipts
                    .check_register(command, self.options.receipt_deadline)
                {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: limit_err,
                    })?;
                    return Ok(ControlFlow::Continue(()));
                }
                match self.replies.take(&call) {
                    Ok(_) => {
                        if let Err(limit_err) =
                            self.receipts
                                .register(command, now, self.options.receipt_deadline)
                        {
                            out.emit(LiveEvent::Refused {
                                command,
                                error: limit_err,
                            })?;
                            return Ok(ControlFlow::Continue(()));
                        }
                        let wire_id = self.ids.wire_id(command);
                        send_typed(
                            out,
                            &CommentaryAppend {
                                kind: "session.commentary.append",
                                client_event_id: &wire_id,
                                delegation_id: &call,
                                content: &output,
                            },
                        )?;
                    }
                    Err(unknown) => {
                        out.emit(LiveEvent::Refused {
                            command,
                            error: unknown,
                        })?;
                    }
                }
            }
            LiveInput::Control(_, LiveControl::Close) if self.ready => {
                out.send(LiveLane::Control, r#"{"type":"session.close"}"#.to_owned())?;
                self.closing.get_or_insert(now.saturating_add(CLOSE_WAIT));
            }
            // Before the session started there is none to close: the link is closed.
            LiveInput::Control(_, LiveControl::Close) => out.close(None),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
