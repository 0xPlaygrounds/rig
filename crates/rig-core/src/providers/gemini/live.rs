//! Gemini Live as a live voice machine. [`GeminiLive`] speaks the
//! bidirectional `BidiGenerateContent` messages on one WebSocket. The
//! provider detects the person's turns and interrupts its own reply, which
//! is the one time it reports the person. It takes no cut from the client,
//! so a cut holds the rest of its audio back on this side. A model turn is
//! one reply, with its tool calls: a call takes no result once its turn
//! was interrupted, completed or cut, or the provider took it back.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::gemini::{GeminiConfig, live::GeminiLive};
//! use rig_core::session::Session;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = GeminiConfig::from_env()?;
//! let model = "gemini-2.5-flash-native-audio-latest";
//! let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = Session::open(GeminiLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::{Value, json};

use super::GeminiConfig;
use crate::error::EncodeError;
use crate::http_client::{NoBody, Request};
use crate::live::{
    AudioFormat, LiveError, LiveEvent, LiveLane, LiveRequest, LiveSetup, LiveSocket, MIC_STALE,
    Replies, ReplyStatus, Voice, closed, decode, encode, merged, parse, text, unready,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The path of the live endpoint, under the API's origin.
const PATH: &str = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

impl GeminiConfig {
    /// The handshake request of a Gemini Live WebSocket, with the key in its
    /// header. The model is named in the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let mut url = url::Url::parse(&self.base_url).map_err(EncodeError::request)?;
        let scheme = if matches!(url.scheme(), "http" | "ws") {
            "ws"
        } else {
            "wss"
        };
        url.set_scheme(scheme)
            .map_err(|()| EncodeError::request("a base URL with no websocket form"))?;
        url.set_path(PATH);
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(url.as_str());
        let key = self.api_key.expose();
        let request =
            crate::providers::internal::credential_header(request, Self::API_KEY_HEADER, key);
        Ok(request.body(NoBody)?)
    }
}

/// The Gemini Live machine.
pub struct GeminiLive {
    setup: Option<LiveSetup>,
    /// The model the setup named on the wire, once it was sent.
    model: String,
    ready: bool,
    replies: Replies,
}

impl GeminiLive {
    /// A machine that sets its session up with `setup` when the link opens.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self {
            model: String::new(),
            setup: Some(setup),
            ready: false,
            replies: Replies::new(Self::OUTPUT),
        }
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    /// The reply in progress, begun now if none is.
    fn reply(&mut self, out: &mut Tx<LiveSocket, LiveEvent>) -> Result<u64, crate::ProviderError> {
        if let Some(reply) = self.replies.open() {
            return Ok(reply);
        }
        let reply = self.replies.start()?;
        out.emit(LiveEvent::ReplyStarted { reply })?;
        Ok(reply)
    }

    /// End the reply in progress, if one is, and with it the wait of its
    /// calls. It ends as cut when the provider `interrupted` it.
    fn end(
        &mut self,
        interrupted: bool,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Result<(), crate::ProviderError> {
        let ended = self
            .replies
            .open()
            .and_then(|reply| Some((reply, self.replies.end(reply, true)?)));
        if let Some((reply, cut)) = ended {
            let status = if cut || interrupted {
                ReplyStatus::Cut
            } else {
                ReplyStatus::Completed
            };
            out.emit(LiveEvent::ReplyEnded { reply, status })?;
        }
        Ok(())
    }
}

/// The `setup` message of `setup`.
fn setup_message(setup: LiveSetup) -> Value {
    let voice = setup.voice.map(|voice| {
        json!({"speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}})
    });
    let message = json!({
        "model": format!("models/{}", setup.model.trim_start_matches("models/")),
        "generationConfig": merged(json!({"responseModalities": ["AUDIO"]}), voice),
        "systemInstruction": {"parts": [{"text": setup.instructions}]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    });
    let declared = setup.tools.iter().map(|tool| {
        json!({"name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
    });
    let declared: Vec<_> = declared.collect();
    let tools =
        (!declared.is_empty()).then(|| json!({"tools": [{"functionDeclarations": declared}]}));
    let message = merged(message, tools);
    let message = merged(message, setup.extra);
    json!({"setup": message})
}

/// Queue `message` on the control lane.
fn send(out: &mut Tx<LiveSocket, LiveEvent>, message: Value) -> Result<(), crate::ProviderError> {
    out.send(LiveLane::Control, message.to_string())
}

impl Voice for GeminiLive {
    const INPUT: AudioFormat = AudioFormat::pcm16(16_000);
    const OUTPUT: AudioFormat = AudioFormat::pcm16(24_000);
}

impl Machine for GeminiLive {
    type Link = LiveSocket;
    type Command = LiveRequest;
    type Event = LiveEvent;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveRequest, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Opened(_) => {
                // The setup is the first message: a request before it is complete is refused.
                if let Some(setup) = self.setup.take() {
                    let message = setup_message(setup);
                    text(&message, "/setup/model").clone_into(&mut self.model);
                    send(out, message)?;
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
        if event.get("setupComplete").is_some() && !std::mem::replace(&mut self.ready, true) {
            out.emit(LiveEvent::Ready {
                session: None,
                model: self.model.clone(),
            })?;
        }
        for call in event
            .pointer("/toolCall/functionCalls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let (id, name) = (text(call, "/id"), text(call, "/name"));
            // No arguments are told as none.
            let arguments = call.get("args").map(Value::to_string).unwrap_or_default();
            // A call named again is no new one, and begins no reply.
            if self.replies.made(id) {
                continue;
            }
            let reply = self.reply(out)?;
            if self.replies.call(reply, id, name)? {
                out.emit(LiveEvent::ToolCall {
                    reply,
                    call: id.to_owned(),
                    name: name.to_owned(),
                    arguments,
                })?;
            }
        }
        // A call the provider took back waits for no result.
        let taken_back = event.pointer("/toolCallCancellation/ids");
        let taken_back = taken_back.and_then(Value::as_array).into_iter().flatten();
        for id in taken_back.filter_map(Value::as_str) {
            self.replies.cancel(id);
        }
        let Some(content) = event.get("serverContent") else {
            return Ok(ControlFlow::Continue(()));
        };
        if let Some(heard) = content
            .pointer("/inputTranscription/text")
            .and_then(Value::as_str)
        {
            out.emit(LiveEvent::Heard(heard.to_owned()))?;
        }
        for part in content
            .pointer("/modelTurn/parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(data) = part.pointer("/inlineData/data").and_then(Value::as_str) else {
                continue;
            };
            let (data, reply) = (decode(data)?, self.reply(out)?);
            if let Some(chunk) = self.replies.audio(reply, ("", 0), data) {
                out.emit(LiveEvent::Audio(chunk))?;
            }
        }
        if let Some(said) = content
            .pointer("/outputTranscription/text")
            .and_then(Value::as_str)
        {
            let reply = self.reply(out)?;
            out.emit(LiveEvent::Said {
                reply,
                text: said.to_owned(),
            })?;
        }
        // The provider heard the person over its reply and stopped it.
        if content.get("interrupted").and_then(Value::as_bool) == Some(true) {
            out.emit(LiveEvent::PersonStarted)?;
            self.end(true, out)?;
        }
        if content.get("turnComplete").and_then(Value::as_bool) == Some(true) {
            self.end(false, out)?;
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl GeminiLive {
    fn ask(
        &mut self,
        now: Duration,
        command: LiveRequest,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Turn {
        if !self.ready {
            return unready(&command, out);
        }
        match command {
            LiveRequest::Audio(samples) => {
                let mime = format!("audio/pcm;rate={}", Self::INPUT.rate);
                let audio = json!({"data": encode(&samples), "mimeType": mime});
                let chunk = json!({"realtimeInput": {"audio": audio}});
                out.send_until(
                    LiveLane::Audio,
                    chunk.to_string(),
                    now.saturating_add(MIC_STALE),
                )?;
            }
            LiveRequest::Track(_) => {
                let why = "this wire has no media track";
                out.emit(LiveEvent::Error(LiveError::Unsupported(why)))?;
            }
            // After the audio before it, on its lane.
            LiveRequest::EndOfSpeech => {
                let end = json!({"realtimeInput": {"audioStreamEnd": true}});
                out.send(LiveLane::Audio, end.to_string())?;
            }
            LiveRequest::Text(said) => {
                let turns = json!([{"role": "user", "parts": [{"text": said}]}]);
                send(
                    out,
                    json!({"clientContent": {"turns": turns, "turnComplete": true}}),
                )?;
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
                    // The provider takes an object: other output is wrapped as one.
                    let response = match serde_json::from_str::<Value>(&due.output) {
                        Ok(object @ Value::Object(_)) => object,
                        _ => json!({"output": due.output}),
                    };
                    let answered =
                        json!([{"id": due.call, "name": due.name, "response": response}]);
                    send(
                        out,
                        json!({"toolResponse": {"functionResponses": answered}}),
                    )?;
                }
            }
            LiveRequest::Close => out.close(None),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
