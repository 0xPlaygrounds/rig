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
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = GeminiConfig::from_env()?;
//! let model = "gemini-2.5-flash-native-audio-latest";
//! let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = LinkSession::open(GeminiLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::ops::ControlFlow;
use std::time::Duration;

use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use super::GeminiConfig;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    AudioFormat, AudioRoute, CommandId, CommandIds, CutSupport, Delegation, DelegationKind,
    InlineList, LiveCapabilities, LiveControl, LiveError, LiveEvent, LiveInput, LiveLane,
    LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSocket, OptBool, OptObj,
    OptStr, RawFrame, Replies, ReplyEndReason, ReplyStatus, SetupError, Voice, VoiceId, admit,
    closed, decode, encode_audio_frame, merged, parse_object, send, send_mic_frame, send_typed,
    text, validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::session::{Input, Machine, Turn, Tx};

/// The path of the live endpoint, under the base URL.
const PATH: &str = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

impl GeminiConfig {
    /// The handshake request of a Gemini Live WebSocket, with the key in its
    /// header. The model is named in the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let url =
            crate::ws_client::websocket_url(&self.base_url, PATH).map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        let key = self.api_key.expose();
        let request =
            crate::providers::internal::credential_header(request, Self::API_KEY_HEADER, key);
        Ok(request.body(NoBody)?)
    }
}

/// The Gemini Live machine.
pub struct GeminiLive {
    setup: Option<LiveSetup>,
    options: LiveOptions,
    ids: CommandIds,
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
            options: LiveOptions::default(),
            ids: CommandIds::new("gm"),
            ready: false,
            replies: Replies::new(AudioFormat::PCM_24K),
        }
    }

    /// Replace per-session [`LiveOptions`].
    #[must_use]
    pub fn with_options(mut self, options: LiveOptions) -> Self {
        self.options = options;
        self
    }

    /// Enable or disable emitting unrecognized JSON frames as [`LiveEvent::Raw`].
    #[must_use]
    pub fn with_raw_events(mut self, enabled: bool) -> Self {
        self.options.raw_events = enabled;
        self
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
        let (status, why) = match interrupted {
            true => (ReplyStatus::Cut, ReplyEndReason::Cut),
            false => (ReplyStatus::Completed, ReplyEndReason::Provider),
        };
        let open = self.replies.open();
        if let Some(ended) = open.and_then(|reply| self.replies.end(reply, status, why, true)) {
            out.emit(ended)?;
        }
        Ok(())
    }
}

/// The `setup` message of `setup`.
fn setup_message(setup: LiveSetup) -> Value {
    let voice = setup.voice.as_ref().and_then(VoiceId::as_named).map(|voice| {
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFrame<'a> {
    #[serde(default)]
    setup_complete: Option<IgnoredAny>,
    #[serde(default, borrow)]
    tool_call: OptObj<GeminiToolCall<'a>>,
    #[serde(default, borrow)]
    tool_call_cancellation: OptObj<GeminiToolCancel<'a>>,
    #[serde(default, borrow)]
    server_content: OptObj<GeminiServerContent<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiToolCall<'a> {
    #[serde(default, borrow)]
    function_calls: InlineList<GeminiFunctionCall<'a>>,
}

#[derive(Deserialize)]
struct GeminiFunctionCall<'a> {
    #[serde(default, borrow)]
    id: OptStr<'a>,
    #[serde(default, borrow)]
    name: OptStr<'a>,
    #[serde(default, borrow)]
    args: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct GeminiToolCancel<'a> {
    #[serde(default, borrow)]
    ids: InlineList<OptStr<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiServerContent<'a> {
    #[serde(default, borrow)]
    input_transcription: OptObj<GeminiTranscription<'a>>,
    #[serde(default, borrow)]
    output_transcription: OptObj<GeminiTranscription<'a>>,
    #[serde(default, borrow)]
    model_turn: OptObj<GeminiModelTurn<'a>>,
    #[serde(default)]
    interrupted: OptBool,
    #[serde(default)]
    turn_complete: OptBool,
}

#[derive(Deserialize)]
struct GeminiTranscription<'a> {
    #[serde(default, borrow)]
    text: OptStr<'a>,
}

#[derive(Deserialize)]
struct GeminiModelTurn<'a> {
    #[serde(default, borrow)]
    parts: InlineList<OptObj<GeminiPart<'a>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPart<'a> {
    #[serde(default, borrow)]
    inline_data: OptObj<GeminiInlineData<'a>>,
}

#[derive(Deserialize)]
struct GeminiInlineData<'a> {
    #[serde(default, borrow)]
    data: OptStr<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClientContentFrame<'a> {
    client_content: ClientContent<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClientContent<'a> {
    turns: [ClientTurn<'a>; 1],
    turn_complete: bool,
}

#[derive(Serialize)]
struct ClientTurn<'a> {
    role: &'static str,
    parts: [ClientTextPart<'a>; 1],
}

#[derive(Serialize)]
struct ClientTextPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolResponseFrame<'a, R: Serialize> {
    tool_response: ToolResponseBody<'a, R>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolResponseBody<'a, R: Serialize> {
    function_responses: [FunctionResponse<'a, R>; 1],
}

#[derive(Serialize)]
struct FunctionResponse<'a, R: Serialize> {
    id: &'a str,
    name: &'a str,
    response: R,
}

#[derive(Serialize)]
struct OutputObject<'a> {
    output: &'a str,
}

impl LiveMachine for GeminiLive {
    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }

    fn capabilities(&self) -> LiveCapabilities {
        LiveCapabilities {
            delegation: vec![DelegationKind::Client],
            context_channels: Vec::new(),
            decision_items: false,
            history_at_start: false,
            history_mid_session: false,
            text_input: true,
            cut: CutSupport::LocalOnly,
            language_in_place: false,
            mute: false,
            input_formats: vec![AudioFormat::PCM_16K],
            output_formats: vec![AudioFormat::PCM_24K],
            limits: LiveLimits::default(),
        }
    }

    fn validate_setup(&self) -> Result<(), SetupError> {
        if let Some(setup) = &self.setup {
            validate_gemini_live_setup(setup)?;
        }
        Ok(())
    }
}

fn validate_gemini_live_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    let trimmed = setup.model.trim();
    let bare = trimmed.strip_prefix("models/").unwrap_or(trimmed);
    if bare.is_empty() {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty",
        ));
    }
    if let Some(voice) = &setup.voice {
        match voice {
            VoiceId::Named(name) => validate_named_voice(name)?,
            VoiceId::Custom { id } => {
                return Err(SetupError::new(
                    "voice",
                    id,
                    "Gemini Live does not support custom voice ids",
                ));
            }
        }
    }
    match &setup.delegation {
        Delegation::Auto | Delegation::Client => {}
        Delegation::None => {
            if !setup.tools.is_empty() {
                return Err(SetupError::new(
                    "tools",
                    setup.tools.len().to_string(),
                    "Delegation::None cannot be combined with a non-empty tool list",
                ));
            }
        }
        Delegation::Decisions { .. } => {
            return Err(SetupError::new(
                "delegation",
                "decisions",
                "Gemini Live does not support Decisions delegation",
            ));
        }
        Delegation::Responses(_) => {
            return Err(SetupError::new(
                "delegation",
                "responses",
                "Gemini Live does not support Responses backend delegation",
            ));
        }
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", true)?;
    }
    if !setup.history.is_empty() {
        return Err(SetupError::new(
            "history",
            setup.history.len().to_string(),
            "Gemini Live does not support startup history in LiveSetup yet",
        ));
    }
    if setup.client.is_some() {
        return Err(SetupError::new(
            "client",
            "permissions",
            "Gemini Live does not support client data-channel permissions",
        ));
    }
    if setup.store.is_some() {
        return Err(SetupError::new(
            "store",
            "unsupported",
            "Gemini Live does not support LiveSetup::store",
        ));
    }
    let _ = validate_extra_object(&setup.extra, "extra")?;
    Ok(())
}

impl Voice for GeminiLive {
    fn validate(setup: &LiveSetup) -> Result<(), SetupError> {
        validate_gemini_live_setup(setup)
    }

    fn input_format(&self) -> AudioFormat {
        AudioFormat::PCM_16K
    }

    fn output_format(&self) -> AudioFormat {
        AudioFormat::PCM_24K
    }
}

impl Machine for GeminiLive {
    type Link = LiveSocket;
    type Command = LiveInput;
    type Event = LiveEvent;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Opened(_) => {
                // The setup is the first message: a request before it is complete is refused.
                if let Some(setup) = self.setup.take() {
                    validate_gemini_live_setup(&setup)
                        .map_err(|err| ProviderError::request(err.to_string()))?;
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
        let Some(event) = parse_object::<GeminiFrame<'_>>(&frame)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let mut recognized = false;
        if event.setup_complete.is_some() {
            recognized = true;
            if !std::mem::replace(&mut self.ready, true) {
                out.emit(LiveEvent::Ready {
                    session: None,
                    model: self.model.clone(),
                })?;
            }
        }
        if let Some(tool_call) = event.tool_call.0 {
            recognized = true;
            for call in tool_call.function_calls.as_slice() {
                let (id, name) = (call.id.as_str(), call.name.as_str());
                // No arguments are told as none.
                let arguments = call
                    .args
                    .map(|raw| raw.get().to_owned())
                    .unwrap_or_default();
                // A call named again is no new one, and begins no reply.
                if self.replies.made(id) {
                    continue;
                }
                let reply = self.reply(out)?;
                if let Some(called) = self.replies.call(reply, (id, name), arguments)? {
                    out.emit(called)?;
                }
            }
        }
        // A call the provider took back waits for no result.
        if let Some(cancel) = event.tool_call_cancellation.0 {
            recognized = true;
            for id in cancel.ids.as_slice() {
                if let Some(id) = id.as_option() {
                    self.replies.cancel(id);
                }
            }
        }
        let Some(content) = event.server_content.0 else {
            if !recognized && self.options.raw_events {
                out.emit(LiveEvent::Raw(RawFrame {
                    kind: String::new(),
                    body: frame,
                }))?;
            }
            return Ok(ControlFlow::Continue(()));
        };
        if let Some(heard) = content.input_transcription.0.and_then(|t| t.text.0) {
            out.emit(LiveEvent::Heard(heard.into_owned()))?;
        }
        if let Some(turn) = content.model_turn.0 {
            for part in turn.parts.as_slice() {
                let Some(data) = part
                    .0
                    .as_ref()
                    .and_then(|part| part.inline_data.0.as_ref())
                    .and_then(|inline| inline.data.as_option())
                else {
                    continue;
                };
                let (data, reply) = (decode(data)?, self.reply(out)?);
                if let Some(chunk) = self.replies.audio(Some(reply), None, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
        }
        if let Some(said) = content.output_transcription.0.and_then(|t| t.text.0) {
            let reply = self.reply(out)?;
            out.emit(LiveEvent::Said {
                reply,
                text: said.into_owned(),
            })?;
        }
        // The provider heard the person over its reply and stopped it.
        if content.interrupted.0 {
            out.emit(LiveEvent::PersonStarted)?;
            self.end(true, out)?;
        }
        if content.turn_complete.0 {
            self.end(false, out)?;
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl GeminiLive {
    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Turn {
        if let Err(refused) = admit(AudioRoute::Events, self.ready, &input) {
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
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                let frame = encode_audio_frame(
                    r#"{"realtimeInput":{"audio":{"data":""#,
                    &samples,
                    r#"","mimeType":"audio/pcm;rate=16000"}}}"#,
                );
                send_mic_frame(out, now, frame)?;
            }
            // A socket has no track: the frame was refused; activity marks are unused here.
            LiveInput::Media(LiveMedia::Track(_) | LiveMedia::Activity(_)) => {}
            // After the audio before it, on its lane.
            LiveInput::Media(LiveMedia::EndOfSpeech) => {
                out.send(
                    LiveLane::Audio,
                    r#"{"realtimeInput":{"audioStreamEnd":true}}"#.to_owned(),
                )?;
            }
            LiveInput::Control(_, LiveControl::Text(said)) => {
                send_typed(
                    out,
                    &ClientContentFrame {
                        client_content: ClientContent {
                            turns: [ClientTurn {
                                role: "user",
                                parts: [ClientTextPart { text: &said }],
                            }],
                            turn_complete: true,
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
                match self.replies.take(&call) {
                    Ok(name) => {
                        // The provider takes an object: pass valid JSON objects through
                        // directly as raw JSON without DOM parsing; wrap anything else.
                        let trimmed = output.trim();
                        if trimmed.starts_with('{')
                            && let Ok(raw) = serde_json::from_str::<&RawValue>(trimmed)
                        {
                            send_typed(
                                out,
                                &ToolResponseFrame {
                                    tool_response: ToolResponseBody {
                                        function_responses: [FunctionResponse {
                                            id: &call,
                                            name,
                                            response: raw,
                                        }],
                                    },
                                },
                            )?;
                        } else {
                            send_typed(
                                out,
                                &ToolResponseFrame {
                                    tool_response: ToolResponseBody {
                                        function_responses: [FunctionResponse {
                                            id: &call,
                                            name,
                                            response: OutputObject { output: &output },
                                        }],
                                    },
                                },
                            )?;
                        }
                    }
                    Err(unknown) => out.emit(LiveEvent::Refused {
                        command,
                        error: unknown,
                    })?,
                }
            }
            LiveInput::Control(command, LiveControl::AppendHistory(_)) => {
                out.emit(LiveEvent::Refused {
                    command,
                    error: LiveError::Unsupported(
                        "Gemini Live does not support appending history mid-session",
                    ),
                })?;
            }
            LiveInput::Control(
                command,
                LiveControl::Context { .. }
                | LiveControl::AddDecisionItem(_)
                | LiveControl::RemoveDecisionItem(_)
                | LiveControl::Mute(_)
                | LiveControl::Update(_)
                | LiveControl::Describe
                | LiveControl::BackendItem(_)
                | LiveControl::RunBackend
                | LiveControl::SetLanguage(_),
            ) => {
                out.emit(LiveEvent::Refused {
                    command,
                    error: LiveError::Unsupported("Gemini Live does not support this live control"),
                })?;
            }
            LiveInput::Control(_, LiveControl::Close) => out.close(None),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
