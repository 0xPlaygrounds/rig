//! GPT Live as a live voice machine. [`GptLive`] speaks the live-sessions
//! events over any [`LiveWire`]. The provider owns the turns and the
//! interruption: its audio is one continuous stream with no reply ids, so
//! on a wire with audio in its events the machine starts a reply at the
//! first sound, transcript or delegation after silence and ends it after
//! one second of silence. Silence before a reply first sounds is no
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
use crate::error::EncodeError;
use crate::http_client::{NoBody, Request};
use crate::live::{
    AudioFormat, LiveError, LiveEvent, LiveLane, LiveRequest, LiveSetup, LiveSocket, LiveWire,
    MIC_STALE, Replies, ReplyStatus, Voice, closed, decode, encode, merged, parse, text, unready,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The audio of a live session on a socket: PCM at 24 kHz, both ways.
const FORMAT: AudioFormat = AudioFormat::pcm16(24_000);

/// The silence that ends a reply, in bytes of [`FORMAT`]: one second.
const QUIET: u64 = 48_000;

impl OpenAIConfig {
    /// The handshake request of a GPT Live WebSocket. The model is named in
    /// the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = crate::ws_client::websocket_url(&self.base_url, "live/sessions")
            .map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }
}

/// The GPT Live machine.
pub struct GptLive<W = LiveSocket> {
    setup: Option<LiveSetup>,
    ready: bool,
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
        Self::on_wire(setup)
    }
}

impl<W> GptLive<W> {
    /// [`GptLive::new`] for the wire `W`. On a wire with a media track
    /// another request started the session: the setup is not sent, and the
    /// session is ready when the link opens.
    #[must_use]
    pub fn on_wire(setup: LiveSetup) -> Self {
        Self {
            setup: Some(setup),
            ready: false,
            replies: Replies::new(FORMAT),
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

/// The `session.start` of `setup`.
fn start(setup: LiveSetup) -> Value {
    let audio = json!({"format": {"type": "audio/pcm", "rate": FORMAT.rate}});
    let voice = setup.voice.map(|voice| json!({"output": {"voice": voice}}));
    let session = json!({"model": setup.model, "instructions": setup.instructions, "audio": merged(audio, voice)});
    // The provider is given no tool list: with tools it delegates to the client.
    let delegation = (!setup.tools.is_empty()).then(|| json!({"delegation": {"type": "client"}}));
    let session = merged(session, delegation);
    let session = merged(session, setup.extra);
    json!({"type": "session.start", "session": session})
}

/// Queue `event` on the control lane.
fn send<P: LiveWire>(out: &mut Tx<P, LiveEvent>, event: Value) -> Result<(), crate::ProviderError> {
    out.send(LiveLane::Control, event.to_string())
}

impl<W: LiveWire> Voice for GptLive<W> {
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
                // The setup is the first frame: a request before the session started is refused.
                match self.setup.take().filter(|_| W::IN_BAND) {
                    Some(setup) => send(out, start(setup))?,
                    None => self.ready = true,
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
            "session.output_audio.delta" => self.hear(decode(text(&event, "/delta"))?, out)?,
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
        let silent = data.iter().all(|byte| *byte == 0);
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
            (true, None) if cut => QUIET,
            (true, None) => return Ok(()),
        };
        self.quiet = Some(quiet);
        if let Some(chunk) = self.replies.audio(reply, ("", 0), data) {
            out.emit(LiveEvent::Audio(chunk))?;
        }
        if (cut && silent) || quiet >= QUIET {
            self.end(reply, out)?;
        }
        Ok(())
    }

    fn ask(&mut self, now: Duration, command: LiveRequest, out: &mut Tx<W, LiveEvent>) -> Turn {
        if !self.ready {
            return unready(&command, out);
        }
        match command {
            LiveRequest::Audio(_) if !W::IN_BAND => {
                let why = "this wire carries the microphone on its media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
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
