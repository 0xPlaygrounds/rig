//! GPT Live as a live voice machine. [`GptLive`] speaks the live-sessions
//! events over a WebSocket ([`GptLive::new`]) or over the data channel of a
//! session whose audio is on tracks ([`GptLive::for_call`]), where the
//! offer starts the session and the machine sends no start. The provider
//! owns the turns and the interruption: its audio is one continuous stream
//! with no reply ids, in its events or on its track, so the machine starts
//! a reply at the first sound, transcript or delegation after silence and
//! ends it after one second of silence. Silence before a reply first sounds is no
//! reply's. A tool call is a delegation to the client, answered as
//! commentary: it belongs to the reply in progress, or begins the reply
//! that will say its answer. Text is taken only by a session with a
//! Responses backend: any other answers it with an error event.
//!
//! The provider takes no cut. A cut holds the reply's audio back until the
//! provider falls silent, sounds or speaks again after it heard the person,
//! or delegates, whichever comes first; the reply ends there and the next
//! begins.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::openai::{OpenAIConfig, gpt_live::GptLive};
//! use rig_core::session::Session;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::from_env()?;
//! let setup = LiveSetup { model: "gpt-live-1".into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = Session::open(GptLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::{Value, json};

use super::OpenAIConfig;
use super::realtime::refused;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{HttpClientExt, NoBody, Request};
use crate::live::{
    Answer, AudioFormat, AudioRoute, LiveChannel, LiveError, LiveEvent, LiveLane, LiveRequest,
    LiveSetup, LiveSocket, LiveWire, MIC_STALE, Replies, ReplyStatus, Voice, closed, decode,
    encode, merged, parse, text, unready,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The audio of a live session on a socket: PCM at 24 kHz, both ways.
const FORMAT: AudioFormat = AudioFormat::pcm16(24_000);

/// The loudest sample of silence. A track's codec does not give back the
/// zeros the provider sends between replies.
const HUSH: u16 = 64;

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

    /// Begin a GPT Live session over a peer connection: offer the session
    /// description `offer` with `session`, the setup [`GptLive::for_call`]
    /// returned, and take the answer. Its id is the session's.
    ///
    /// # Errors
    ///
    /// The provider's refusal, with its status and body, the transport's
    /// error, or a reply that holds no answer.
    pub async fn live_call<H: HttpClientExt>(
        &self,
        http: &H,
        session: &Value,
        offer: String,
    ) -> Result<Answer, ProviderError> {
        let (parts, NoBody) = self.live_sessions()?.into_parts();
        let body = json!({"session": session, "transport": {"type": "webrtc", "sdp": offer}});
        let sent = http.send(Request::from_parts(parts, body.to_string().into()));
        let (reply, body) = sent
            .await
            .map_err(ProviderError::from_transport_error)?
            .into_parts();
        let body = body.await.map_err(ProviderError::from_transport_error)?;
        if !reply.status.is_success() {
            let body = String::from_utf8_lossy(&body).into_owned();
            return Err(ProviderError::from_http_response(reply.status, body));
        }
        let reply: Value = serde_json::from_slice(&body)?;
        let sdp = text(&reply, "/transport/sdp").to_owned();
        if sdp.is_empty() {
            return Err(ProviderError::Response(
                "a live session's reply holds no answer".into(),
            ));
        }
        let id = Some(text(&reply, "/session/id").to_owned()).filter(|id| !id.is_empty());
        Ok(Answer { sdp, id })
    }
}

/// The GPT Live machine.
pub struct GptLive<W = LiveSocket> {
    setup: Option<LiveSetup>,
    ready: bool,
    format: AudioFormat,
    replies: Replies,
    /// Bytes of silence since the reply in progress last sounded. `None`
    /// until it first sounds.
    quiet: Option<u64>,
    /// The provider transcribed the person since the reply in progress was cut.
    heard: bool,
    wire: PhantomData<fn() -> W>,
}

impl GptLive {
    /// A machine for a WebSocket that starts its session with `setup`.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self::on_wire(Some(setup), FORMAT)
    }

    /// A machine for the data channel of a session begun with an offer,
    /// and the session that offer carries: give it to
    /// [`live_call`](OpenAIConfig::live_call). The machine sends no start.
    /// `heard` is the format the app decodes the session's track to.
    #[must_use]
    pub fn for_call(setup: LiveSetup, heard: AudioFormat) -> (GptLive<LiveChannel>, Value) {
        let session = start::<LiveChannel>(setup);
        (GptLive::on_wire(None, heard), session)
    }
}

impl<W: LiveWire> GptLive<W> {
    fn on_wire(setup: Option<LiveSetup>, format: AudioFormat) -> Self {
        Self {
            setup,
            ready: false,
            format,
            replies: Replies::new(format),
            quiet: None,
            heard: false,
            wire: PhantomData,
        }
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }
}

/// The session `setup` starts on the wire `W`.
fn start<W: LiveWire>(setup: LiveSetup) -> Value {
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = json!({"format": {"type": "audio/pcm", "rate": FORMAT.rate}});
    let audio = (W::AUDIO == AudioRoute::Events).then_some(format);
    let voice = setup.voice.map(|voice| json!({"output": {"voice": voice}}));
    let audio = merged(merged(json!({}), audio), voice);
    let session = json!({"model": setup.model, "instructions": setup.instructions});
    let audio = Some(json!({"audio": audio})).filter(|audio| audio != &json!({"audio": {}}));
    // The provider is given no tool list: with tools it delegates to the client.
    let delegation = (!setup.tools.is_empty()).then(|| json!({"delegation": {"type": "client"}}));
    merged(merged(merged(session, audio), delegation), setup.extra)
}

/// Queue `event` on the control lane.
fn send<P: LiveWire>(out: &mut Tx<P, LiveEvent>, event: Value) -> Result<(), crate::ProviderError> {
    out.send(LiveLane::Control, event.to_string())
}

impl Voice for GptLive {
    const INPUT: AudioFormat = FORMAT;
    const OUTPUT: AudioFormat = FORMAT;
}

impl<W: LiveWire> Machine for GptLive<W> {
    type Link = W;
    type Command = LiveRequest;
    type Event = LiveEvent;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveRequest, W>,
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
            Input::Lane(..) | Input::Datagram(_) | Input::Tick => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let event = parse(&frame)?;
        match text(&event, "/type") {
            "session.started" => {
                self.ready = true;
                let session =
                    Some(text(&event, "/session/id").to_owned()).filter(|id| !id.is_empty());
                let model = text(&event, "/session/model").to_owned();
                out.emit(LiveEvent::Ready { session, model })?;
            }
            "session.output_audio.delta" if W::AUDIO == AudioRoute::Events => {
                self.hear(decode(text(&event, "/delta"))?, out)?;
            }
            "session.input_transcript.delta" => {
                self.heard |= self
                    .replies
                    .open()
                    .is_some_and(|reply| self.replies.is_cut(reply));
                out.emit(LiveEvent::Heard(text(&event, "/delta").to_owned()))?;
            }
            "session.output_transcript.delta" => {
                let reply = self.speaking(self.heard, out)?;
                out.emit(LiveEvent::Said {
                    reply,
                    text: text(&event, "/delta").to_owned(),
                })?;
            }
            "session.delegation.created" if text(&event, "/delegation/target") == "client" => {
                // A reply that was cut delegates nothing: the next one does.
                let reply = self.speaking(true, out)?;
                let call = text(&event, "/delegation/id");
                if self.replies.call(reply, call, "")? {
                    out.emit(LiveEvent::ToolCall {
                        reply,
                        call: call.to_owned(),
                        name: String::new(),
                        arguments: String::new(),
                    })?;
                }
            }
            "session.closed" => {
                // The provider sends no close frame: this side's close ends the link.
                out.emit(LiveEvent::Ended(text(&event, "/reason").to_owned()))?;
                out.close(None);
            }
            "error" => out.emit(refused(event.get("error")))?,
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl<W: LiveWire> GptLive<W> {
    /// The reply the provider speaks in now. With `next`, a reply that was
    /// cut is not it: that one ends here.
    fn speaking(
        &mut self,
        next: bool,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<u64, crate::ProviderError> {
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

    fn end(&mut self, reply: u64, out: &mut Tx<W, LiveEvent>) -> Result<(), crate::ProviderError> {
        (self.quiet, self.heard) = (None, false);
        // A delegation outlives the sound of its reply: its answer is said later.
        if let Some(cut) = self.replies.end(reply, false) {
            let status = if cut {
                ReplyStatus::Cut
            } else {
                ReplyStatus::Completed
            };
            out.emit(LiveEvent::ReplyEnded { reply, status })?;
        }
        Ok(())
    }

    /// One frame of the continuous output: sound begins a reply, a second of
    /// silence ends it, and the first silence ends one that was cut.
    fn hear(
        &mut self,
        data: bytes::Bytes,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), crate::ProviderError> {
        // In its events the provider's silence is zeros.
        let hush = if W::AUDIO == AudioRoute::Track {
            HUSH
        } else {
            0
        };
        let quiet = |pair: &[u8]| match pair {
            [low, high] => i16::from_le_bytes([*low, *high]).unsigned_abs() <= hush,
            [odd] => *odd == 0,
            _ => true,
        };
        let silent = data.chunks(2).all(quiet);
        // One second of silence ends a reply.
        let second = u64::from(self.format.rate).saturating_mul(2);
        let reply = match (self.replies.open(), silent) {
            (None, true) => return Ok(()),
            (Some(reply), true) => reply,
            // What sounds after the provider heard the person is not the reply that was cut.
            (_, false) => self.speaking(self.heard, out)?,
        };
        let cut = self.replies.is_cut(reply);
        let quiet = match (silent, self.quiet) {
            (false, _) => 0,
            (true, Some(quiet)) => quiet.saturating_add(data.len() as u64),
            (true, None) if cut => second,
            (true, None) => return Ok(()),
        };
        self.quiet = Some(quiet);
        if let Some(chunk) = self.replies.audio(reply, ("", 0), data) {
            out.emit(LiveEvent::Audio(chunk))?;
        }
        if (cut && silent) || quiet >= second {
            self.end(reply, out)?;
        }
        Ok(())
    }

    fn ask(&mut self, now: Duration, command: LiveRequest, out: &mut Tx<W, LiveEvent>) -> Turn {
        let command = match command {
            // A track sounds from the connection's start: what is read
            // before the session is ready is no reply's.
            LiveRequest::Track(early) if !self.ready && W::AUDIO == AudioRoute::Track => {
                let _held = self.replies.audio(0, ("", 0), early);
                return Ok(ControlFlow::Continue(()));
            }
            command if !self.ready => return unready(&command, out),
            command => command,
        };
        match command {
            LiveRequest::Audio(_) if W::AUDIO != AudioRoute::Events => {
                let why = "this wire carries the microphone on its media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            LiveRequest::Track(_) if W::AUDIO != AudioRoute::Track => {
                let why = "this wire has no media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            LiveRequest::Track(data) => self.hear(data, out)?,
            LiveRequest::Audio(samples) => {
                let append =
                    json!({"type": "session.input_audio.append", "audio": encode(&samples)});
                out.send_until(
                    LiveLane::Audio,
                    append.to_string(),
                    now.saturating_add(MIC_STALE),
                )?;
            }
            // The provider decides when the person stopped.
            LiveRequest::EndOfSpeech => {}
            LiveRequest::Text(said) => {
                let content = json!([{"type": "input_text", "text": said}]);
                let item = json!({"type": "message", "role": "user", "content": content});
                send(out, json!({"type": "response.item.create", "item": item}))?;
            }
            // The provider takes no cut: the rest of the reply is held back here.
            LiveRequest::Cut { reply, played } => match self.replies.cut(reply, played) {
                Ok(Some(_)) => out.emit(LiveEvent::NotTruncated { reply })?,
                Ok(None) => {}
                Err(unknown) => out.emit(LiveEvent::Error(unknown))?,
            },
            LiveRequest::ToolResult { call, output } => {
                if let Err(unknown) = self.replies.answer(&call, output) {
                    out.emit(LiveEvent::Error(unknown))?;
                }
                while let Some(due) = self.replies.due(false) {
                    send(
                        out,
                        json!({"type": "session.commentary.append", "delegation_id": due.call, "content": due.output}),
                    )?;
                }
            }
            LiveRequest::Close => send(out, json!({"type": "session.close"}))?,
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
