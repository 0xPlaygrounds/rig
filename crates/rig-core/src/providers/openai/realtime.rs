//! OpenAI Realtime as a live voice machine. [`Realtime`] speaks the
//! Realtime API's JSON events over a [`LiveWire`]: a WebSocket with audio
//! inside the events ([`Realtime::new`]), the data channel of a call whose
//! audio is on tracks ([`Realtime::for_call`]), or a socket attached to
//! such a call ([`Realtime::sideband`]).
//!
//! The provider detects the person's turns unless
//! [`manual_turns`](Realtime::manual_turns) is set or the setup's extra
//! fields turn detection off: the setup as sent decides, and then the
//! session as the provider describes it. A cut cancels a
//! reply the provider is still generating unless the provider reported the
//! person over it and interrupts replies itself. Where audio is in the
//! events it then truncates what the provider keeps of the reply to what
//! was heard. On a call the provider paces the track and knows what it
//! played: the cut has it clear its buffer when that reply is the one it
//! plays, and it truncates its own record, at its own position and not at
//! the cut's. A cut of a reply it does not play is told as not truncated.
//! A reply's calls take no result once it was cut before its end or the
//! provider ended it as `cancelled`; after any other end they still do.
//! A frame read from the call's track is of the reply the provider said it
//! plays, from its `output_audio_buffer.started` to its stop or clearing,
//! and one handed over outside any is held back and counted.
//!
//! On a call the setup travels with the offer, so the machine sends none,
//! and a reply ends at the provider's `response.done`. Where the provider
//! still plays it at a `response.done` that does not cancel it, it ends
//! when that playing stops, is cleared or gives way to the next reply's. A
//! tool result goes at that end. A reply whose audio the provider cleared
//! before it ended is cut from then, as by this side: no frame is its, its
//! calls take no result, a cut of it does nothing, and it ends as cut
//! whatever the provider then reports. A sideband sends the fields its
//! setup holds when it opens, hears nothing and plays nothing: once it is
//! ready it takes text, tool results and a close, and refuses audio, the
//! end of speech and a cut as unsupported. A tool result any connection
//! gave settles the call on every other.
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
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{MultipartForm, NoBody, Request};
use crate::live::{
    Answer, AudioFormat, AudioRoute, LiveChannel, LiveError, LiveEvent, LiveLane, LiveRequest,
    LiveSetup, LiveSideband, LiveSocket, LiveWire, MIC_STALE, Offer, Replies, ReplyStatus, Voice,
    closed, decode, encode, merged, parse, text, unready,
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

    /// The handshake request of a socket attached to the Realtime call `call`.
    pub fn realtime_sideband(&self, call: &str) -> Result<Request<NoBody>, EncodeError> {
        let url = crate::ws_client::websocket_url(&self.base_url, "realtime")
            .map_err(EncodeError::request)?;
        let mut url = url::Url::parse(&url).map_err(EncodeError::request)?;
        url.query_pairs_mut().append_pair("call_id", call);
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(url.as_str());
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The request that begins a Realtime call, without its body: `POST`
    /// to the calls endpoint, authenticated.
    pub fn realtime_calls(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = format!("{}/realtime/calls", self.base_url.trim_end_matches('/'));
        let request = Request::builder().method(http::Method::POST).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The offer of a Realtime call: the session description `offer` with
    /// `session`, the setup [`Realtime::for_call`] returned. The answer's
    /// id is the call's, which a sideband attaches by.
    pub fn realtime_offer(&self, session: &Value, offer: String) -> Result<Offer, EncodeError> {
        let (parts, NoBody) = self.realtime_calls()?.into_parts();
        let form = MultipartForm::new()
            .text("sdp", offer)
            .text("session", session.to_string());
        Ok(Offer::form(
            Request::from_parts(parts, form),
            |headers, body| {
                let sdp = String::from_utf8_lossy(body).into_owned();
                // The id is the last step of the reply's location. One that is no text is no id.
                let location = headers.get(http::header::LOCATION);
                let path = location.and_then(|value| value.to_str().ok()?.split(['?', '#']).next());
                let id = path.and_then(|path| path.rsplit('/').next());
                let id = id.filter(|id| !id.is_empty()).map(str::to_owned);
                if sdp.trim().is_empty() {
                    let why = "a call's reply holds no answer";
                    return Err(ProviderError::Response(why.into()));
                }
                Ok(Answer { sdp, id })
            },
        ))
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
    /// The reply the provider plays on its track, and the status its
    /// generation ended with, once it has.
    playing: Option<(u64, Option<String>)>,
    wire: PhantomData<fn() -> W>,
}

impl Realtime {
    /// A machine for a WebSocket that configures its session with `setup`
    /// once it is created.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self::on_wire(Some(setup), FORMAT)
    }

    /// The app ends the person's turns with [`LiveRequest::EndOfSpeech`]:
    /// the setup asks for no turn detection. On a call the setup's extra
    /// fields say so. A sideband may set the call's turn detection through
    /// them, and can end no turn itself.
    #[must_use]
    pub fn manual_turns(mut self) -> Self {
        self.manual = true;
        self
    }

    /// A machine for the data channel of a call, and the session the
    /// call's offer carries: give it to
    /// [`realtime_offer`](OpenAIConfig::realtime_offer). The machine sends no
    /// setup. `heard` is the format the app decodes the call's track to.
    #[must_use]
    pub fn for_call(setup: LiveSetup, heard: AudioFormat) -> (Realtime<LiveChannel>, Value) {
        let mut machine = Realtime::on_wire(None, heard);
        let model = json!({"model": setup.model});
        let session = merged(machine.session(setup), Some(model));
        machine.detects(&session);
        (machine, session)
    }

    /// A machine for a socket attached to a call. When it opens it sends
    /// the instructions, the voice, the tools and the extra fields `setup`
    /// holds, and leaves what `setup` leaves empty as the call has it. The
    /// model is the call's: the setup's is not sent, and one named in the
    /// extra fields is.
    #[must_use]
    pub fn sideband(setup: LiveSetup) -> Realtime<LiveSideband> {
        Realtime::on_wire(Some(setup), FORMAT)
    }
}

impl<W: LiveWire> Realtime<W> {
    fn on_wire(setup: Option<LiveSetup>, format: AudioFormat) -> Self {
        Self {
            setup,
            manual: false,
            ready: false,
            interrupts: false,
            replies: Replies::new(format),
            interrupting: false,
            playing: None,
            wire: PhantomData,
        }
    }

    /// How many chunks of audio were held back: those that came for a
    /// reply after it was cut or ended, and those of a track that were
    /// handed over while the provider played no reply.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    fn session(&self, setup: LiveSetup) -> Value {
        let voice = setup.voice.map(|voice| json!({"output": {"voice": voice}}));
        let tools = setup.tools.iter().map(|tool| {
            json!({"type": "function", "name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
        });
        let tools: Vec<_> = tools.collect();
        // A sideband changes only what its setup holds: the call keeps the rest.
        if W::AUDIO == AudioRoute::Elsewhere {
            let instructions = Some(json!({"instructions": setup.instructions}));
            let instructions = instructions.filter(|_| !setup.instructions.is_empty());
            let tools = (!tools.is_empty()).then(|| json!({"tools": tools}));
            let voice = voice.map(|voice| json!({"audio": voice}));
            let session = merged(json!({"type": "realtime"}), instructions);
            return merged(merged(merged(session, tools), voice), setup.extra);
        }
        let detection = match self.manual {
            true => Value::Null,
            false => json!({"type": "server_vad"}),
        };
        let transcription = json!({"model": "gpt-4o-mini-transcribe"});
        let audio = json!({"input": {"turn_detection": detection, "transcription": transcription}, "output": {}});
        // A track's codec is its offer's: the format is named only where audio is in the events.
        let format = json!({"type": "audio/pcm", "rate": FORMAT.rate});
        let formats = (W::AUDIO == AudioRoute::Events)
            .then(|| json!({"input": {"format": format}, "output": {"format": format}}));
        let audio = merged(merged(audio, formats), voice);
        let session = json!({
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": setup.instructions,
            "audio": audio,
            "tools": tools,
        });
        merged(session, setup.extra)
    }

    /// Read from `session`, the setup as it is sent, who ends the turns
    /// and whether the provider cancels a reply the person speaks over.
    fn detects(&mut self, session: &Value) {
        let detection = session.pointer("/audio/input/turn_detection");
        let detection = detection.filter(|detection| !detection.is_null());
        self.manual = detection.is_none();
        let kept = Some(&Value::Bool(false));
        self.interrupts = detection.is_some_and(|set| set.get("interrupt_response") != kept);
    }

    /// Queue the setup, if the machine still holds it.
    fn configure(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        let Some(setup) = self.setup.take() else {
            return Ok(());
        };
        let session = self.session(setup);
        // A sideband's setup says nothing of the turns: they are the call's.
        if W::AUDIO != AudioRoute::Elsewhere {
            self.detects(&session);
        }
        send(out, json!({"type": "session.update", "session": session}))
    }

    /// The session is set up, as `event` describes it. A later description
    /// is read for who ends the turns: an attached socket may change that.
    fn set_up(&mut self, event: &Value, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        let described = |session: &&Value| session.pointer("/audio/input/turn_detection").is_some();
        if let Some(session) = event.get("session").filter(described) {
            self.detects(session);
        }
        if std::mem::replace(&mut self.ready, true) {
            return Ok(());
        }
        let session = Some(text(event, "/session/id").to_owned()).filter(|id| !id.is_empty());
        let model = text(event, "/session/model").to_owned();
        out.emit(LiveEvent::Ready { session, model })
    }

    /// End `reply` with the provider's `status`, or as cut when it was,
    /// and send the results that waited for its end.
    fn finish(
        &mut self,
        reply: u64,
        status: &str,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        // A reply the provider cancelled takes no result for its calls.
        if let Some(cut) = self.replies.end(reply, status == "cancelled") {
            let status = match status {
                _ if cut => ReplyStatus::Cut,
                "completed" => ReplyStatus::Completed,
                "cancelled" => ReplyStatus::Cut,
                other => ReplyStatus::Other(other.to_owned()),
            };
            out.emit(LiveEvent::ReplyEnded { reply, status })?;
        }
        self.answer(out)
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

impl Voice for Realtime {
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
            Input::Opened(_) => {
                // An attached socket is told of no session: its setup opens it.
                if W::AUDIO == AudioRoute::Elsewhere {
                    self.configure(out)?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) | Input::Tick => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let event = parse(&frame)?;
        let reply = |replies: &Replies| replies.of(text(&event, "/response_id"));
        // The part of a reply's audio an event names. No index is the first.
        let index = event.get("content_index").and_then(Value::as_u64);
        let part = (text(&event, "/item_id"), index.unwrap_or_default());
        match text(&event, "/type") {
            "session.created" => self.configure(out)?,
            "session.updated" if self.setup.is_none() => self.set_up(&event, out)?,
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
            // Where the audio is on a track or elsewhere, none is taken from an event.
            "response.output_audio.delta" if W::AUDIO == AudioRoute::Events => {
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
                // What the provider still plays of it is the reply's: it ends when that stops.
                match &mut self.playing {
                    Some((playing, done)) if *playing == reply && status != "cancelled" => {
                        *done = Some(status.to_owned());
                    }
                    _ => self.finish(reply, status, out)?,
                }
            }
            // A track's frames name no part: the channel names the one they are of.
            "response.content_part.added"
                if W::AUDIO == AudioRoute::Track && text(&event, "/part/type") == "audio" =>
            {
                if let Some(reply) = reply(&self.replies) {
                    self.replies.part(reply, part.0, part.1);
                }
            }
            "output_audio_buffer.started" if W::AUDIO == AudioRoute::Track => {
                // A start that names no reply in progress is late: the one playing goes on.
                let Some(reply) = self.replies.saying(text(&event, "/response_id")) else {
                    return Ok(ControlFlow::Continue(()));
                };
                let before = self.playing.take_if(|playing| playing.0 != reply);
                // The reply played before this one ends here if its stop never came.
                if let Some((before, Some(status))) = before {
                    self.finish(before, &status, out)?;
                }
                self.playing = self.playing.take().or(Some((reply, None)));
            }
            kind @ ("output_audio_buffer.stopped" | "output_audio_buffer.cleared")
                if W::AUDIO == AudioRoute::Track =>
            {
                let id = text(&event, "/response_id");
                let cleared = kind.ends_with("cleared").then_some(id);
                // A reply the provider cleared before its end is cut, whoever asked and
                // whether or not it plays. It has not ended, so it is kept and the cut is taken.
                if let Some(reply) = cleared.and_then(|id| self.replies.saying(id)) {
                    let _unheard = self.replies.cut(reply, Duration::MAX);
                }
                let named = self.replies.of(id);
                // A stop that names another reply than the one playing is late: that one goes on.
                let stopped = self.playing.take_if(|playing| Some(playing.0) == named);
                if let Some((reply, Some(status))) = stopped {
                    self.finish(reply, &status, out)?;
                }
            }
            "conversation.item.added" | "conversation.item.done"
                if text(&event, "/item/type") == "function_call_output" =>
            {
                // Whichever connection gave the result, the call waits for none.
                self.replies.cancel(text(&event, "/item/call_id"));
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
            LiveRequest::Audio(_) | LiveRequest::EndOfSpeech | LiveRequest::Cut { .. }
                if W::AUDIO == AudioRoute::Elsewhere =>
            {
                let why =
                    "a sideband hears and plays nothing: audio, turns and cuts are the call's";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            LiveRequest::Audio(_) if W::AUDIO == AudioRoute::Track => {
                let why = "this wire carries the microphone on its media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            LiveRequest::Track(_) if W::AUDIO != AudioRoute::Track => {
                let why = "this wire has no media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            LiveRequest::Track(data) => {
                // A frame is of the reply the provider said it plays. Reply 0
                // is none: a frame handed over outside any reply is held back.
                let reply = self.playing.as_ref().map_or(0, |playing| playing.0);
                if let Some(chunk) = self.replies.track(reply, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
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
                let lane = match W::AUDIO {
                    AudioRoute::Events => LiveLane::Audio,
                    AudioRoute::Track | AudioRoute::Elsewhere => LiveLane::Control,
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
                let playing = self.playing.as_ref().filter(|playing| playing.0 == reply);
                // The provider generates a reply until its `response.done`.
                let generating = self.replies.open() == Some(reply)
                    && playing.is_none_or(|playing| playing.1.is_none());
                let (playing, in_events) = (playing.is_some(), W::AUDIO == AudioRoute::Events);
                // The provider says where a track's cut is: this side's guess rules out no part.
                let played = if in_events { played } else { Duration::MAX };
                let unheard = match self.replies.cut(reply, played) {
                    Ok(Some(unheard)) => unheard,
                    Ok(None) => return Ok(ControlFlow::Continue(())),
                    Err(unknown) => {
                        out.emit(LiveEvent::Error(unknown))?;
                        return Ok(ControlFlow::Continue(()));
                    }
                };
                // A reply the provider is cancelling itself takes no cancel.
                if generating && !self.interrupting {
                    send(out, json!({"type": "response.cancel"}))?;
                }
                // The provider paces a track itself: it drops what it has
                // not sent of the reply it plays, and no other reply's.
                if playing {
                    send(out, json!({"type": "output_audio_buffer.clear"}))?;
                } else if !in_events || unheard.is_empty() {
                    out.emit(LiveEvent::NotTruncated { reply })?;
                }
                for (item, index, heard) in unheard.into_iter().filter(|_| in_events) {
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
