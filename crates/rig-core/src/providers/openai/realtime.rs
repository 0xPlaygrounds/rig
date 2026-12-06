//! OpenAI Realtime as a live voice machine. [`Realtime`] speaks the
//! Realtime API's JSON events over any [`LiveWire`]: a WebSocket, where
//! audio is inside the events, or a wire with a media track beside them.
//!
//! The provider detects the person's turns unless
//! [`manual_turns`](Realtime::manual_turns) is set or the setup's extra
//! fields turn detection off: the setup as sent decides. A cut cancels a
//! reply in progress unless the provider reported the person over it and
//! interrupts replies itself. Where audio is in the events it then
//! truncates what the provider keeps of the reply to what was heard; on a
//! wire with a track it has the provider clear its buffer.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::openai::{OpenAIConfig, realtime::Realtime};
//! use rig_core::session::Session;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let (config, model) = (OpenAIConfig::from_env()?, "gpt-realtime-mini");
//! let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = Session::open(Realtime::new(setup), &Sockets::new(backend), config.realtime_socket(model)?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::{Value, json};

use super::OpenAIConfig;
use crate::error::EncodeError;
use crate::http_client::{NoBody, Request};
use crate::live::{
    AudioFormat, LiveError, LiveEvent, LiveLane, LiveRequest, LiveSetup, LiveSocket, LiveWire,
    MIC_STALE, Replies, ReplyStatus, Voice, closed, decode, encode, merged, parse, text, unready,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The Realtime API's audio: PCM at 24 kHz, both ways.
const FORMAT: AudioFormat = AudioFormat::pcm16(24_000);

impl OpenAIConfig {
    /// The handshake request of a Realtime WebSocket for `model`.
    pub fn realtime_socket(&self, model: &str) -> Result<Request<NoBody>, EncodeError> {
        let url = crate::ws_client::websocket_url(&self.base_url, "realtime")
            .map_err(EncodeError::request)?;
        let mut url = url::Url::parse(&url).map_err(EncodeError::request)?;
        url.query_pairs_mut().append_pair("model", model);
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(url.as_str());
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }
}

/// The OpenAI Realtime machine.
pub struct Realtime<W = LiveSocket> {
    setup: Option<LiveSetup>,
    manual: bool,
    ready: bool,
    /// The provider cancels a reply the person speaks over, by the setup as sent.
    interrupts: bool,
    replies: Replies,
    /// The provider heard the person over the reply in progress, and cancels it itself.
    interrupting: bool,
    wire: PhantomData<fn() -> W>,
}

impl Realtime {
    /// A machine for a WebSocket that configures its session with `setup`
    /// once it is created.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self::on_wire(setup)
    }
}

impl<W> Realtime<W> {
    /// [`Realtime::new`] for the wire `W`.
    #[must_use]
    pub fn on_wire(setup: LiveSetup) -> Self {
        Self {
            setup: Some(setup),
            manual: false,
            ready: false,
            interrupts: false,
            replies: Replies::new(FORMAT),
            interrupting: false,
            wire: PhantomData,
        }
    }

    /// The app ends the person's turns with [`LiveRequest::EndOfSpeech`]:
    /// the setup asks for no turn detection.
    #[must_use]
    pub fn manual_turns(mut self) -> Self {
        self.manual = true;
        self
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    fn session(&self, setup: LiveSetup, in_band: bool) -> Value {
        let detection = match self.manual {
            true => Value::Null,
            false => json!({"type": "server_vad"}),
        };
        let transcription = json!({"model": "gpt-4o-mini-transcribe"});
        let audio = json!({"input": {"turn_detection": detection, "transcription": transcription}, "output": {}});
        // A track's codec is its offer's: the format is named only where audio is in the events.
        let format = json!({"type": "audio/pcm", "rate": FORMAT.rate});
        let formats =
            in_band.then(|| json!({"input": {"format": format}, "output": {"format": format}}));
        let voice = setup.voice.map(|voice| json!({"output": {"voice": voice}}));
        let audio = merged(merged(audio, formats), voice);
        let tools = setup.tools.iter().map(|tool| {
            json!({"type": "function", "name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
        });
        let session = json!({
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": setup.instructions,
            "audio": audio,
            "tools": tools.collect::<Vec<_>>(),
        });
        merged(session, setup.extra)
    }

    /// Send the results that may go: those of calls whose reply ended. The
    /// reply is asked to go on once none of that reply's calls is left.
    fn answer<P: LiveWire>(
        &mut self,
        out: &mut Tx<P, LiveEvent>,
    ) -> Result<(), crate::ProviderError> {
        while let Some(due) = self.replies.due(true) {
            let item =
                json!({"type": "function_call_output", "call_id": due.call, "output": due.output});
            send(
                out,
                json!({"type": "conversation.item.create", "item": item}),
            )?;
            if due.last {
                send(out, json!({"type": "response.create"}))?;
            }
        }
        Ok(())
    }
}

/// The provider's `error` object as an event.
pub(super) fn refused(error: Option<&Value>) -> LiveEvent {
    let field = |name: &str| error.and_then(|error| error.get(name)?.as_str());
    let code = field("code").map(str::to_owned);
    let message = field("message").unwrap_or_default().to_owned();
    LiveEvent::Error(LiveError::Provider { code, message })
}

/// Queue `event` on the control lane.
fn send<P: LiveWire>(out: &mut Tx<P, LiveEvent>, event: Value) -> Result<(), crate::ProviderError> {
    out.send(LiveLane::Control, event.to_string())
}

impl<W: LiveWire> Voice for Realtime<W> {
    const INPUT: AudioFormat = FORMAT;
    const OUTPUT: AudioFormat = FORMAT;
}

impl<W: LiveWire> Machine for Realtime<W> {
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
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => return closed(close, out),
            Input::Failed(error) => return Err(error),
            Input::Opened(_) | Input::Lane(..) | Input::Datagram(_) | Input::Tick => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let event = parse(&frame)?;
        let reply = |replies: &Replies| replies.of(text(&event, "/response_id"));
        // The part of a reply's audio an event names. No index is the first.
        let index = event.get("content_index").and_then(Value::as_u64);
        let part = (text(&event, "/item_id"), index.unwrap_or_default());
        match text(&event, "/type") {
            "session.created" => {
                if let Some(setup) = self.setup.take() {
                    let session = self.session(setup, W::IN_BAND);
                    // The turns are detected as the setup that is sent says.
                    let detection = session.pointer("/audio/input/turn_detection");
                    let detection = detection.filter(|detection| !detection.is_null());
                    self.manual = detection.is_none();
                    let kept = Some(&Value::Bool(false));
                    self.interrupts =
                        detection.is_some_and(|set| set.get("interrupt_response") != kept);
                    send(out, json!({"type": "session.update", "session": session}))?;
                }
            }
            "session.updated" if !std::mem::replace(&mut self.ready, true) => {
                let session =
                    Some(text(&event, "/session/id").to_owned()).filter(|id| !id.is_empty());
                let model = text(&event, "/session/model").to_owned();
                out.emit(LiveEvent::Ready { session, model })?;
            }
            "input_audio_buffer.speech_started" => {
                self.interrupting = self.interrupts && self.replies.open().is_some();
                out.emit(LiveEvent::PersonStarted)?;
            }
            "input_audio_buffer.speech_stopped" => out.emit(LiveEvent::PersonStopped)?,
            "conversation.item.input_audio_transcription.completed" => {
                out.emit(LiveEvent::Heard(text(&event, "/transcript").to_owned()))?;
            }
            "response.created" => {
                if let Some(reply) = self.replies.named(text(&event, "/response/id"))? {
                    self.interrupting = false;
                    out.emit(LiveEvent::ReplyStarted { reply })?;
                }
            }
            "response.output_audio.delta" => {
                let data = decode(text(&event, "/delta"))?;
                // Audio names its own reply: a late chunk is not the next
                // reply's. Reply 0 is none, and audio that names none is held back.
                let reply = reply(&self.replies).unwrap_or_default();
                if let Some(chunk) = self.replies.audio(reply, part, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            "response.output_audio_transcript.delta" => {
                if let Some(reply) = self.replies.saying(text(&event, "/response_id")) {
                    out.emit(LiveEvent::Said {
                        reply,
                        text: text(&event, "/delta").to_owned(),
                    })?;
                }
            }
            "response.function_call_arguments.done" => {
                let (call, name) = (text(&event, "/call_id"), text(&event, "/name"));
                let reply = reply(&self.replies).unwrap_or_default();
                if self.replies.call(reply, call, name)? {
                    out.emit(LiveEvent::ToolCall {
                        reply,
                        call: call.to_owned(),
                        name: name.to_owned(),
                        arguments: text(&event, "/arguments").to_owned(),
                    })?;
                }
            }
            "response.done" => {
                let Some(reply) = self.replies.of(text(&event, "/response/id")) else {
                    return Ok(ControlFlow::Continue(()));
                };
                let status = text(&event, "/response/status");
                // A reply the provider cancelled takes no result for its calls.
                if let Some(cut) = self.replies.end(reply, status == "cancelled") {
                    let status = match status {
                        "completed" if !cut => ReplyStatus::Completed,
                        "completed" | "cancelled" => ReplyStatus::Cut,
                        other => ReplyStatus::Other(other.to_owned()),
                    };
                    out.emit(LiveEvent::ReplyEnded { reply, status })?;
                }
                self.answer(out)?;
            }
            "conversation.item.truncated" => {
                let end = event.get("audio_end_ms").and_then(Value::as_u64);
                // No position is the start.
                let end = Duration::from_millis(end.unwrap_or_default());
                if let Some((reply, played)) = self.replies.truncated(part.0, part.1, end) {
                    out.emit(LiveEvent::Truncated { reply, played })?;
                }
            }
            "error" => out.emit(refused(event.get("error")))?,
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl<W: LiveWire> Realtime<W> {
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
                    json!({"type": "input_audio_buffer.append", "audio": encode(&samples)});
                out.send_until(
                    LiveLane::Audio,
                    append.to_string(),
                    now.saturating_add(MIC_STALE),
                )?;
            }
            // The provider ends the turn itself unless turns are manual.
            LiveRequest::EndOfSpeech if !self.manual => {}
            LiveRequest::EndOfSpeech => {
                // After the appends before it, where they share a wire with it.
                let lane = if W::IN_BAND {
                    LiveLane::Audio
                } else {
                    LiveLane::Control
                };
                out.send(
                    lane,
                    json!({"type": "input_audio_buffer.commit"}).to_string(),
                )?;
                out.send(lane, json!({"type": "response.create"}).to_string())?;
            }
            LiveRequest::Text(said) => {
                let content = json!([{"type": "input_text", "text": said}]);
                let item = json!({"type": "message", "role": "user", "content": content});
                send(
                    out,
                    json!({"type": "conversation.item.create", "item": item}),
                )?;
                send(out, json!({"type": "response.create"}))?;
            }
            LiveRequest::Cut { reply, played } => {
                let open = self.replies.open() == Some(reply);
                let unheard = match self.replies.cut(reply, played) {
                    Ok(Some(unheard)) => unheard,
                    Ok(None) => return Ok(ControlFlow::Continue(())),
                    Err(unknown) => {
                        out.emit(LiveEvent::Error(unknown))?;
                        return Ok(ControlFlow::Continue(()));
                    }
                };
                // A reply the provider is cancelling itself takes no cancel.
                if open && !self.interrupting {
                    send(out, json!({"type": "response.cancel"}))?;
                }
                // The provider paces a track itself, and drops what it has not sent.
                if !W::IN_BAND {
                    send(out, json!({"type": "output_audio_buffer.clear"}))?;
                } else if unheard.is_empty() {
                    out.emit(LiveEvent::NotTruncated { reply })?;
                }
                for (item, index, heard) in unheard.into_iter().filter(|_| W::IN_BAND) {
                    let end = u64::try_from(heard.as_millis()).unwrap_or(u64::MAX);
                    send(
                        out,
                        json!({"type": "conversation.item.truncate", "item_id": item, "content_index": index, "audio_end_ms": end}),
                    )?;
                }
            }
            LiveRequest::ToolResult { call, output } => {
                if let Err(unknown) = self.replies.answer(&call, output) {
                    out.emit(LiveEvent::Error(unknown))?;
                }
                self.answer(out)?;
            }
            LiveRequest::Close => out.close(None),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
