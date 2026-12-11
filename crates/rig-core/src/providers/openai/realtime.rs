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
//! plays, from its `output_audio_buffer.started` to its stop, its clearing
//! or the reply's end, and one handed over outside any is held back and
//! counted. A start that names a reply that was cut is not taken.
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
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let (config, model) = (OpenAIConfig::from_env()?, "gpt-realtime-mini");
//! let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = LinkSession::open(Realtime::new(setup), &Sockets::new(backend), config.realtime_socket(model)?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use super::OpenAIConfig;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{MultipartForm, NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Answer, AudioFormat, AudioRoute, CommandId, CommandIds, CutSupport, ErrorClass, LanguageTag,
    LiveCapabilities, LiveChannel, LiveControl, LiveError, LiveEvent, LiveExtension, LiveInput,
    LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSideband, LiveSocket,
    LiveWire, Offer, OptObj, OptStr, OptU64, RawFrame, Receipt, Receipts, Replies, ReplyEndReason,
    ReplyStatus, SetupError, Voice, VoiceId, admit, close_live_error, closed, decode,
    encode_audio_frame, merged, parse_object, send, send_mic_frame, send_typed, text,
    validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::session::{Input, Machine, Turn, Tx};

/// OpenAI Realtime–specific control commands sent via
/// [`LinkSession::native`](crate::session::LinkSession::native) or
/// [`LiveControl::Native`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RealtimeControl {
    /// Update the input audio transcription language in place via
    /// `session.update`.
    SetLanguage(LanguageTag),
}

/// Wire dialect spoken by [`Realtime`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum RealtimeDialect {
    /// OpenAI Realtime GA wire (`session.type: "realtime"`, nested
    /// `audio.input.turn_detection`, `gpt-4o-mini-transcribe`).
    #[default]
    OpenAi,
    /// xAI Grok Voice Agent wire (`/v1/realtime`, top-level `voice` and
    /// `turn_detection`, configurable `audio.{input,output}.format`,
    /// `language_hint`).
    Xai,
}

/// The Realtime API's default audio: PCM at 24 kHz, both ways.
const FORMAT: AudioFormat = AudioFormat::PCM_24K;

const XAI_FORMATS: [AudioFormat; 6] = [
    AudioFormat::PCM_8K,
    AudioFormat::PCM_16K,
    AudioFormat::PCM_24K,
    AudioFormat::PCM_48K,
    AudioFormat::G711Mu,
    AudioFormat::G711A,
];

fn is_xai_audio_format(format: AudioFormat) -> bool {
    match format {
        AudioFormat::G711Mu | AudioFormat::G711A => true,
        AudioFormat::Pcm16 { rate } => matches!(
            rate.get(),
            8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000
        ),
    }
}

fn encode_audio_format(format: AudioFormat) -> Value {
    match format {
        AudioFormat::Pcm16 { rate } => json!({"type": "audio/pcm", "rate": rate.get()}),
        AudioFormat::G711Mu => json!({"type": "audio/pcmu"}),
        AudioFormat::G711A => json!({"type": "audio/pcma"}),
    }
}

impl OpenAIConfig {
    /// The handshake request of a Realtime WebSocket whose query names `value` as `name`.
    fn realtime_ws(&self, name: &str, value: &str) -> Result<Request<NoBody>, EncodeError> {
        let path = if self.dialect.name == crate::providers::xai::PROVIDER_NAME
            && !self.base_url.trim_end_matches('/').ends_with("/v1")
        {
            "v1/realtime"
        } else {
            "realtime"
        };
        let url =
            crate::ws_client::websocket_url(&self.base_url, path).map_err(EncodeError::request)?;
        let mut url = url::Url::parse(&url).map_err(EncodeError::request)?;
        url.query_pairs_mut().append_pair(name, value);
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(url.as_str());
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The handshake request of a Realtime WebSocket for `model`.
    pub fn realtime_socket(&self, model: &str) -> Result<Request<NoBody>, EncodeError> {
        self.realtime_ws("model", model)
    }

    /// The handshake request of a socket attached to the Realtime call `call`.
    pub fn realtime_sideband(&self, call: &str) -> Result<Request<NoBody>, EncodeError> {
        self.realtime_ws("call_id", call)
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
                Ok(Answer { sdp, id })
            },
        ))
    }
}

/// The OpenAI Realtime (and OpenAI-Realtime-compatible) live voice machine.
pub struct Realtime<W = LiveSocket> {
    dialect: RealtimeDialect,
    input_format: AudioFormat,
    setup: Option<LiveSetup>,
    options: LiveOptions,
    ids: CommandIds,
    manual: bool,
    ready: bool,
    /// Input transcription model when input transcription is enabled (`None`
    /// disables in-place `SetLanguage`).
    transcription_model: Option<String>,
    /// Pending in-place `SetLanguage` commands waiting on a matching
    /// `session.updated` (bounded and deadline-tracked via [`Receipts`]).
    pending_language_updates: Receipts<LanguageTag>,
    /// The provider cancels a reply the person speaks over, by the setup as sent.
    interrupts: bool,
    replies: Replies,
    /// The provider heard the person over the reply in progress, and cancels it itself.
    interrupting: bool,
    /// The reply the provider plays on its track, and the status its
    /// generation ended with, once it has.
    playing: Option<(u64, Option<ReplyStatus>)>,
    wire: PhantomData<fn() -> W>,
}

impl Realtime {
    /// A machine for a WebSocket that configures its session with `setup`
    /// once it is created.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self::on_wire(Some(setup), FORMAT, "rt")
    }

    /// The app ends the person's turns with [`LiveMedia::EndOfSpeech`]:
    /// the setup asks for no turn detection. On a call the setup's extra
    /// fields say so. A sideband may set the call's turn detection through
    /// them, and can end no turn itself.
    #[must_use]
    pub fn manual_turns(mut self) -> Self {
        self.manual = true;
        self
    }

    /// Set both input and output audio formats for event-carried WebSocket
    /// audio (for dialects that support multiple formats, such as xAI Grok
    /// Voice).
    #[must_use]
    pub fn with_audio_format(mut self, format: AudioFormat) -> Self {
        self.input_format = format;
        self.replies.format = format;
        self
    }

    /// Set distinct input and output audio formats for event-carried WebSocket
    /// audio.
    #[must_use]
    pub fn with_audio_formats(mut self, input: AudioFormat, output: AudioFormat) -> Self {
        self.input_format = input;
        self.replies.format = output;
        self
    }

    /// Validate `setup` and build a machine for the data channel of a call,
    /// together with the session the call's offer carries: give it to
    /// [`realtime_offer`](OpenAIConfig::realtime_offer). The machine sends no
    /// setup. `heard` is the format the app decodes the call's track to.
    ///
    /// # Errors
    /// Returns [`SetupError`] when `setup` fails pre-connect validation.
    pub fn for_call(
        setup: LiveSetup,
        heard: AudioFormat,
    ) -> Result<(Realtime<LiveChannel>, Value), SetupError> {
        validate_realtime_setup_for_wire::<LiveChannel>(
            &setup,
            RealtimeDialect::OpenAi,
            FORMAT,
            heard,
        )?;
        let mut machine = Realtime::on_wire(None, heard, "rt");
        let session = machine.session(setup);
        machine.sync_session_flags(&session);
        Ok((machine, session))
    }

    /// A machine for a socket attached to a call. When it opens it sends
    /// the instructions, the voice, the tools and the extra fields `setup`
    /// holds, and leaves what `setup` leaves empty as the call has it. The
    /// model is the call's: the setup's is not sent, and one named in the
    /// extra fields is.
    #[must_use]
    pub fn sideband(setup: LiveSetup) -> Realtime<LiveSideband> {
        Realtime::on_wire(Some(setup), FORMAT, "rtsb")
    }
}

impl<W: LiveWire> Realtime<W> {
    fn on_wire(setup: Option<LiveSetup>, format: AudioFormat, prefix: &'static str) -> Self {
        Self {
            dialect: RealtimeDialect::OpenAi,
            input_format: format,
            setup,
            options: LiveOptions::default(),
            ids: CommandIds::new(prefix),
            manual: false,
            ready: false,
            transcription_model: if W::AUDIO == AudioRoute::Elsewhere {
                None
            } else {
                Some("gpt-4o-mini-transcribe".to_owned())
            },
            pending_language_updates: Receipts::default(),
            interrupts: false,
            replies: Replies::new(format),
            interrupting: false,
            playing: None,
            wire: PhantomData,
        }
    }

    pub(crate) fn with_dialect(mut self, dialect: RealtimeDialect) -> Self {
        self.dialect = dialect;
        if dialect == RealtimeDialect::Xai {
            let prefix = if W::AUDIO == AudioRoute::Elsewhere {
                "xaisb"
            } else {
                "xai"
            };
            self.ids = CommandIds::new(prefix);
            self.transcription_model = (W::AUDIO != AudioRoute::Elsewhere).then(String::new);
        }
        self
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

    /// How many chunks of audio were held back: those that came for a
    /// reply after it was cut or ended, and those of a track that were
    /// handed over while the provider played no reply.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    fn session(&self, setup: LiveSetup) -> Value {
        let voice_name = setup.voice.as_ref().and_then(VoiceId::as_named);
        let tools = setup.tools.iter().map(|tool| {
            json!({"type": "function", "name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
        });
        let tools: Vec<_> = tools.collect();
        if self.dialect == RealtimeDialect::Xai {
            // A sideband changes only what its setup holds: the call keeps the rest.
            if W::AUDIO == AudioRoute::Elsewhere {
                let instructions = (!setup.instructions.is_empty())
                    .then(|| json!({"instructions": setup.instructions}));
                let tools = (!tools.is_empty()).then(|| json!({"tools": tools}));
                let voice = voice_name.map(|voice| json!({"voice": voice}));
                let session = merged(json!({}), instructions);
                return merged(merged(merged(session, tools), voice), setup.extra);
            }
            let detection = match self.manual {
                true => Value::Null,
                false => json!({"type": "server_vad"}),
            };
            let audio = (W::AUDIO == AudioRoute::Events).then(|| {
                json!({
                    "audio": {
                        "input": {"format": encode_audio_format(self.input_format)},
                        "output": {"format": encode_audio_format(self.replies.format)},
                    }
                })
            });
            let voice = voice_name.map(|voice| json!({"voice": voice}));
            let session = json!({
                "instructions": setup.instructions,
                "turn_detection": detection,
                "tools": tools,
            });
            return merged(merged(merged(session, voice), audio), setup.extra);
        }

        let voice = voice_name.map(|voice| json!({"output": {"voice": voice}}));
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
        let formats = (W::AUDIO == AudioRoute::Events).then(|| {
            json!({
                "input": {"format": encode_audio_format(self.input_format)},
                "output": {"format": encode_audio_format(self.replies.format)},
            })
        });
        let audio = merged(merged(audio, formats), voice);
        let session = json!({
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": setup.instructions,
            "audio": audio,
            "tools": tools,
        });
        // A call's offer names the model: a socket's dial does.
        let model = (W::AUDIO == AudioRoute::Track).then(|| json!({"model": setup.model}));
        merged(merged(session, model), setup.extra)
    }

    /// Read from `session`, the setup as it is sent, who ends the turns
    /// and whether the provider cancels a reply the person speaks over.
    fn detects(&mut self, session: &Value) {
        let detection = session
            .pointer("/turn_detection")
            .or_else(|| session.pointer("/audio/input/turn_detection"));
        let detection = detection.filter(|detection| !detection.is_null());
        self.manual = detection.is_none();
        let kept = Some(&Value::Bool(false));
        self.interrupts = detection.is_some_and(|set| set.get("interrupt_response") != kept);
        self.interrupting &= self.interrupts;
    }

    /// Queue the setup, if the machine still holds it.
    fn configure(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        let Some(setup) = self.setup.take() else {
            return Ok(());
        };
        validate_realtime_setup_for_wire::<W>(
            &setup,
            self.dialect,
            self.input_format,
            self.replies.format,
        )
        .map_err(|err| ProviderError::request(err.to_string()))?;
        let session = self.session(setup);
        // A sideband's setup says nothing of the turns: they are the call's.
        if W::AUDIO != AudioRoute::Elsewhere {
            self.sync_session_flags(&session);
        }
        send(out, json!({"type": "session.update", "session": session}))
    }

    /// The session is set up, as `session` describes it. A later description
    /// is read for who ends the turns: an attached socket may change that.
    /// Read turn-detection and transcription state from `session`.
    fn sync_session_flags(&mut self, session: &Value) {
        if session.pointer("/turn_detection").is_some()
            || session.pointer("/audio/input/turn_detection").is_some()
        {
            self.detects(session);
        }
        if let Some(transcription) = session.pointer("/audio/input/transcription") {
            self.transcription_model = match transcription {
                Value::Null => None,
                Value::Object(map) => Some(match self.dialect {
                    RealtimeDialect::OpenAi => map
                        .get("model")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("gpt-4o-mini-transcribe")
                        .to_owned(),
                    RealtimeDialect::Xai => String::new(),
                }),
                _ => self.transcription_model.clone(),
            };
        }
    }

    fn set_up(
        &mut self,
        event_id: Option<&str>,
        session: Option<&RawValue>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        let parsed: Option<Value> = session.and_then(|raw| serde_json::from_str(raw.get()).ok());
        if let Some(session) = parsed.as_ref() {
            self.sync_session_flags(session);
        }
        if std::mem::replace(&mut self.ready, true) {
            let returned_lang = parsed
                .as_ref()
                .and_then(|s| match self.dialect {
                    RealtimeDialect::OpenAi => s.pointer("/audio/input/transcription/language"),
                    RealtimeDialect::Xai => s
                        .pointer("/audio/input/transcription/language_hint")
                        .or_else(|| s.pointer("/audio/input/transcription/language")),
                })
                .and_then(Value::as_str)
                .filter(|lang| !lang.is_empty());
            if let Some(returned_lang) = returned_lang
                && let Some((command, _)) = self
                    .pending_language_updates
                    .take_first_matching(|tag| tag.as_str().eq_ignore_ascii_case(returned_lang))
            {
                out.emit(LiveEvent::Accepted {
                    command,
                    receipt: Receipt {
                        event_id: event_id.filter(|id| !id.is_empty()).map(str::to_owned),
                        start_ms: None,
                        end_ms: None,
                    },
                })?;
            }
            return Ok(());
        }
        let session = parsed
            .as_ref()
            .map(|s| text(s, "/id").to_owned())
            .filter(|id| !id.is_empty());
        let model = parsed
            .as_ref()
            .map(|s| text(s, "/model").to_owned())
            .unwrap_or_default();
        out.emit(LiveEvent::Ready { session, model })
    }

    /// End `reply` with the provider's `status`, or as cut when it was: it is
    /// played no more, and the results that waited for its end are sent.
    fn finish(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        self.playing.take_if(|playing| playing.0 == reply);
        // A reply the provider cancelled takes no result for its calls.
        let retire = status == ReplyStatus::Cut;
        let why = if status == ReplyStatus::Cut {
            ReplyEndReason::Cut
        } else {
            ReplyEndReason::Provider
        };
        if let Some(ended) = self.replies.end(reply, status, why, retire) {
            out.emit(ended)?;
        }
        self.answer(out)
    }

    /// Send the results that may go: those of calls whose reply ended. The
    /// reply is asked to go on once none of that reply's calls is left.
    fn answer(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        while let Some(due) = self.replies.due() {
            send_typed(
                out,
                &ItemCreate {
                    kind: "conversation.item.create",
                    item: OutputItem {
                        kind: "function_call_output",
                        call_id: &due.call,
                        output: &due.output,
                    },
                },
            )?;
            if due.last {
                out.send(
                    LiveLane::Control,
                    r#"{"type":"response.create"}"#.to_owned(),
                )?;
            }
        }
        Ok(())
    }
}

/// The provider's `error` object as an event, parsed lazily from its raw slice.
pub(super) struct ParsedProviderError {
    pub(super) code: Option<String>,
    pub(super) message: String,
    pub(super) param: Option<String>,
    pub(super) client_event_id: Option<String>,
    pub(super) event_id: Option<String>,
}

pub(super) fn parse_provider_error(error: Option<&RawValue>) -> ParsedProviderError {
    let parsed: Option<Value> = error.and_then(|raw| serde_json::from_str(raw.get()).ok());
    let field = |name: &str| {
        parsed
            .as_ref()
            .and_then(|error| error.get(name)?.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    ParsedProviderError {
        code: field("code"),
        message: field("message").unwrap_or_default(),
        param: field("param"),
        client_event_id: field("client_event_id"),
        event_id: field("event_id"),
    }
}

#[derive(Deserialize)]
struct RealtimeFrame<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: OptStr<'a>,
    #[serde(default, borrow)]
    event_id: OptStr<'a>,
    #[serde(default, borrow)]
    response_id: OptStr<'a>,
    #[serde(default, borrow)]
    item_id: OptStr<'a>,
    #[serde(default)]
    content_index: OptU64,
    #[serde(default, borrow)]
    delta: OptStr<'a>,
    #[serde(default, borrow)]
    transcript: OptStr<'a>,
    #[serde(default, borrow)]
    call_id: OptStr<'a>,
    #[serde(default, borrow)]
    name: OptStr<'a>,
    #[serde(default, borrow)]
    arguments: OptStr<'a>,
    #[serde(default)]
    audio_end_ms: OptU64,
    #[serde(default, borrow)]
    response: OptObj<RealtimeResponse<'a>>,
    #[serde(default, borrow)]
    part: OptObj<RealtimePart<'a>>,
    #[serde(default, borrow)]
    item: OptObj<RealtimeItem<'a>>,
    #[serde(default, borrow)]
    session: Option<&'a RawValue>,
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct RealtimeResponse<'a> {
    #[serde(default, borrow)]
    id: OptStr<'a>,
    #[serde(default, borrow)]
    status: OptStr<'a>,
}

#[derive(Deserialize)]
struct RealtimePart<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: OptStr<'a>,
}

#[derive(Deserialize)]
struct RealtimeItem<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: OptStr<'a>,
    #[serde(default, borrow)]
    call_id: OptStr<'a>,
}

#[derive(Serialize)]
struct ItemCreate<T: Serialize> {
    #[serde(rename = "type")]
    kind: &'static str,
    item: T,
}

#[derive(Serialize)]
struct OutputItem<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    call_id: &'a str,
    output: &'a str,
}

#[derive(Serialize)]
struct UserTextItem<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    content: [InputTextPart<'a>; 1],
}

#[derive(Serialize)]
struct InputTextPart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct ItemTruncate<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    item_id: &'a str,
    content_index: u64,
    audio_end_ms: u64,
}

impl<W: LiveWire> LiveExtension for Realtime<W> {
    type NativeControl = RealtimeControl;
    type NativeEvent = Infallible;
}

impl<W: LiveWire> LiveMachine for Realtime<W> {
    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }

    fn capabilities(&self) -> LiveCapabilities {
        let (cut, input_formats, output_formats) = match W::AUDIO {
            AudioRoute::Elsewhere => (CutSupport::None, Vec::new(), Vec::new()),
            AudioRoute::Events => match self.dialect {
                RealtimeDialect::OpenAi => (CutSupport::Provider, vec![FORMAT], vec![FORMAT]),
                RealtimeDialect::Xai => (
                    CutSupport::Provider,
                    XAI_FORMATS.to_vec(),
                    XAI_FORMATS.to_vec(),
                ),
            },
            AudioRoute::Track => (
                CutSupport::Provider,
                vec![self.replies.format],
                vec![self.replies.format],
            ),
        };
        LiveCapabilities {
            history_at_start: false,
            text_input: true,
            cut,
            language_in_place: self.transcription_model.is_some(),
            input_formats,
            output_formats,
            limits: LiveLimits::default(),
        }
    }

    fn validate_setup(&self) -> Result<(), SetupError> {
        if let Some(setup) = &self.setup {
            validate_realtime_setup_for_wire::<W>(
                setup,
                self.dialect,
                self.input_format,
                self.replies.format,
            )?;
        }
        Ok(())
    }

    fn is_audio_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        let kind = obj.get("type").and_then(Value::as_str);
        if matches!(
            kind,
            Some(
                "input_audio_buffer.append"
                    | "response.output_audio.delta"
                    | "response.audio.delta"
            )
        ) {
            return true;
        }
        kind.is_some_and(|k| k.starts_with("conversation.item."))
            && super::gpt_live::item_envelope_has_audio(obj)
    }

    fn is_startup_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        obj.get("type").and_then(Value::as_str) == Some("session.update")
    }
}

fn validate_realtime_setup_for_wire<W: LiveWire>(
    setup: &LiveSetup,
    dialect: RealtimeDialect,
    input_format: AudioFormat,
    output_format: AudioFormat,
) -> Result<(), SetupError> {
    if W::AUDIO == AudioRoute::Track && setup.model.trim().is_empty() {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty for a Realtime WebRTC offer",
        ));
    }
    if W::AUDIO == AudioRoute::Events {
        for (field, format) in [
            ("input_format", input_format),
            ("output_format", output_format),
        ] {
            let ok = match dialect {
                RealtimeDialect::OpenAi => format == FORMAT,
                RealtimeDialect::Xai => is_xai_audio_format(format),
            };
            if !ok {
                let reason = match dialect {
                    RealtimeDialect::OpenAi => {
                        "OpenAI Realtime WebSocket audio requires 24 kHz PCM16"
                    }
                    RealtimeDialect::Xai => {
                        "xAI Grok Voice supports PCM16 at 8/16/22.05/24/32/44.1/48 kHz or G.711 u-law/a-law"
                    }
                };
                return Err(SetupError::new(field, format!("{format:?}"), reason));
            }
        }
    }
    validate_realtime_setup(setup)
}

fn validate_realtime_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    if let Some(voice) = &setup.voice {
        match voice {
            VoiceId::Named(name) => validate_named_voice(name)?,
            VoiceId::Custom { id } => {
                return Err(SetupError::new(
                    "voice",
                    id,
                    "Realtime does not support custom voice ids",
                ));
            }
        }
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", false)?;
    }
    if !setup.history.is_empty() {
        return Err(SetupError::new(
            "history",
            setup.history.len().to_string(),
            "Realtime does not support startup history in LiveSetup",
        ));
    }
    let _ = validate_extra_object(&setup.extra, "extra")?;
    Ok(())
}

impl Voice for Realtime {
    fn validate(setup: &LiveSetup) -> Result<(), SetupError> {
        validate_realtime_setup(setup)
    }

    fn input_format(&self) -> AudioFormat {
        self.input_format
    }

    fn output_format(&self) -> AudioFormat {
        self.replies.format
    }
}

impl<W: LiveWire> Machine for Realtime<W> {
    type Link = W;
    type Command = LiveInput<RealtimeControl>;
    type Event = LiveEvent;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput<RealtimeControl>, W>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => {
                let close_err = close_live_error(close.as_ref());
                self.replies.fail_unsettled(&close_err, out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                let fail_err = LiveError::Closed {
                    code: 1006,
                    reason: "link failed".to_owned(),
                };
                self.replies.fail_unsettled(&fail_err, out)?;
                return Err(error);
            }
            Input::Opened(_) => {
                // An attached socket is told of no session: its setup opens it.
                if W::AUDIO == AudioRoute::Elsewhere {
                    self.configure(out)?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Tick => {
                for command in self.pending_language_updates.drain_expired(now) {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: LiveError::ReceiptTimedOut,
                    })?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let Some(event) = parse_object::<RealtimeFrame<'_>>(&frame)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let response_id = event.response_id.as_str();
        let reply = |replies: &Replies| replies.of(response_id);
        // The part of a reply's audio an event names. No index is the first.
        let part = (
            event.item_id.as_str(),
            event.content_index.0.unwrap_or_default(),
        );
        match event.kind.as_str() {
            "session.created" => self.configure(out)?,
            "session.updated" if self.setup.is_none() => {
                self.set_up(event.event_id.as_option(), event.session, out)?
            }
            "input_audio_buffer.speech_started" => {
                self.interrupting = self.interrupts && self.replies.open().is_some();
                out.emit(LiveEvent::PersonStarted)?;
            }
            "input_audio_buffer.speech_stopped" => out.emit(LiveEvent::PersonStopped)?,
            "conversation.item.input_audio_transcription.completed" => {
                out.emit(LiveEvent::Heard(event.transcript.into_owned()))?;
            }
            "response.created" => {
                let id = event.response.0.as_ref().map_or("", |r| r.id.as_str());
                if let Some(reply) = self.replies.named(id)? {
                    self.interrupting = false;
                    out.emit(LiveEvent::ReplyStarted { reply })?;
                }
            }
            // Where the audio is on a track or elsewhere, none is taken from an event.
            "response.output_audio.delta" | "response.audio.delta"
                if W::AUDIO == AudioRoute::Events =>
            {
                let data = decode(event.delta.as_str())?;
                // Audio names its own reply: a late chunk is not the next
                // reply's, and audio that names none is held back.
                let reply = reply(&self.replies);
                if let Some(chunk) = self.replies.audio(reply, Some(part), data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            "response.output_audio_transcript.delta" | "response.audio_transcript.delta" => {
                if let Some(reply) = self.replies.saying(response_id) {
                    out.emit(LiveEvent::Said {
                        reply,
                        text: event.delta.into_owned(),
                    })?;
                }
            }
            "response.function_call_arguments.done" => {
                let call = (event.call_id.as_str(), event.name.as_str());
                let arguments = event.arguments.into_owned();
                if let Some(reply) = reply(&self.replies)
                    && let Some(called) = self.replies.call(reply, call, arguments)?
                {
                    out.emit(called)?;
                }
            }
            "response.done" => {
                let Some(resp) = event.response.0 else {
                    return Ok(ControlFlow::Continue(()));
                };
                let Some(reply) = self.replies.of(resp.id.as_str()) else {
                    return Ok(ControlFlow::Continue(()));
                };
                let status = match resp.status.as_str() {
                    "completed" => ReplyStatus::Completed,
                    "cancelled" => ReplyStatus::Cut,
                    other => ReplyStatus::Other(other.to_owned()),
                };
                // What the provider still plays of it is the reply's: it ends when that stops.
                match &mut self.playing {
                    Some((playing, done)) if *playing == reply && status != ReplyStatus::Cut => {
                        *done = Some(status);
                    }
                    _ => self.finish(reply, status, out)?,
                }
            }
            // A track's frames name no part: the channel names the one they are of.
            "response.content_part.added"
                if W::AUDIO == AudioRoute::Track
                    && event
                        .part
                        .0
                        .as_ref()
                        .is_some_and(|p| p.kind.as_str() == "audio") =>
            {
                if let Some(reply) = reply(&self.replies) {
                    self.replies.part(reply, part.0, part.1);
                }
            }
            "output_audio_buffer.started" if W::AUDIO == AudioRoute::Track => {
                // A start that names no reply in progress and uncut is late: the one playing goes on.
                let named = self.replies.saying(response_id);
                let Some(reply) = named.filter(|reply| !self.replies.is_cut(*reply)) else {
                    return Ok(ControlFlow::Continue(()));
                };
                let before = self.playing.take_if(|playing| playing.0 != reply);
                // The reply played before this one ends here if its stop never came.
                if let Some((before, Some(status))) = before {
                    self.finish(before, status, out)?;
                }
                self.playing.get_or_insert((reply, None));
            }
            kind @ ("output_audio_buffer.stopped" | "output_audio_buffer.cleared")
                if W::AUDIO == AudioRoute::Track =>
            {
                // A reply the provider cleared before its end is cut, whoever asked and
                // whether or not it plays. It has not ended, so it is kept and the cut is taken.
                if kind == "output_audio_buffer.cleared"
                    && let Some(reply) = self.replies.saying(response_id)
                {
                    let _unheard = self.replies.cut(reply, Duration::MAX);
                }
                let named = self.replies.of(response_id);
                // A stop that names another reply than the one playing is late: that one goes on.
                let stopped = self.playing.take_if(|playing| Some(playing.0) == named);
                if let Some((reply, Some(status))) = stopped {
                    self.finish(reply, status, out)?;
                }
            }
            "conversation.item.added" | "conversation.item.done" => {
                if let Some(item) = event.item.0
                    && item.kind.as_str() == "function_call_output"
                {
                    // Whichever connection gave the result, the call waits for none.
                    self.replies.cancel(item.call_id.as_str());
                }
            }
            "conversation.item.truncated" => {
                // No position is the start.
                let end = Duration::from_millis(event.audio_end_ms.0.unwrap_or_default());
                if let Some((reply, played)) = self.replies.truncated(part.0, part.1, end) {
                    out.emit(LiveEvent::Truncated { reply, played })?;
                }
            }
            "error" => {
                let parsed = parse_provider_error(event.error);
                let command = parsed
                    .client_event_id
                    .as_deref()
                    .or(parsed.event_id.as_deref())
                    .and_then(|wire| self.ids.parse_wire_id(wire))
                    .filter(|cmd| self.pending_language_updates.take_meta(*cmd).is_some());
                let class = self.options.error_policy.classify(
                    parsed.code.as_deref(),
                    parsed.param.as_deref(),
                    &parsed.message,
                );
                let error = LiveError::Provider {
                    code: parsed.code,
                    message: parsed.message,
                    param: parsed.param,
                    class,
                };
                if class == ErrorClass::EndsSession {
                    for call in self.replies.drain_unsettled_calls() {
                        out.emit(LiveEvent::ToolCallFailed {
                            call,
                            error: error.clone(),
                        })?;
                    }
                    for pending_cmd in self.pending_language_updates.drain_all() {
                        out.emit(LiveEvent::Refused {
                            command: pending_cmd,
                            error: error.clone(),
                        })?;
                    }
                }
                match command {
                    Some(cmd) => out.emit(LiveEvent::Refused {
                        command: cmd,
                        error,
                    })?,
                    None => out.emit(LiveEvent::Error(error))?,
                }
                if class == ErrorClass::EndsSession {
                    out.close(None);
                }
            }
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
        self.pending_language_updates.next_deadline()
    }
}

impl<W: LiveWire> Realtime<W> {
    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput<RealtimeControl>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Turn {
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
            LiveInput::Media(LiveMedia::Track(data)) => {
                // A frame is of the reply the provider said it plays: one handed over
                // outside any reply, or before the session is ready, is held back.
                let playing = self.playing.as_ref().filter(|_| self.ready);
                let reply = playing.map(|playing| playing.0);
                if let Some(chunk) = self.replies.audio(reply, None, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                let append = encode_audio_frame(
                    r#"{"audio":""#,
                    &samples,
                    r#"","type":"input_audio_buffer.append"}"#,
                );
                send_mic_frame(out, now, append)?;
            }
            LiveInput::Media(LiveMedia::Activity(_)) => {}
            // The provider ends the turn itself unless turns are manual.
            LiveInput::Media(LiveMedia::EndOfSpeech) if !self.manual => {}
            LiveInput::Media(LiveMedia::EndOfSpeech) => {
                // After the appends before it, where they share a wire with it.
                let lane = match W::AUDIO {
                    AudioRoute::Events => LiveLane::Audio,
                    AudioRoute::Track | AudioRoute::Elsewhere => LiveLane::Control,
                };
                out.send(lane, r#"{"type":"input_audio_buffer.commit"}"#.to_owned())?;
                out.send(lane, r#"{"type":"response.create"}"#.to_owned())?;
            }
            LiveInput::Control(_, LiveControl::Text(said)) => {
                send_typed(
                    out,
                    &ItemCreate {
                        kind: "conversation.item.create",
                        item: UserTextItem {
                            kind: "message",
                            role: "user",
                            content: [InputTextPart {
                                kind: "input_text",
                                text: &said,
                            }],
                        },
                    },
                )?;
                out.send(
                    LiveLane::Control,
                    r#"{"type":"response.create"}"#.to_owned(),
                )?;
            }
            LiveInput::Control(command, LiveControl::Cut { reply, played }) => {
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
                        out.emit(LiveEvent::Refused {
                            command,
                            error: unknown,
                        })?;
                        return Ok(ControlFlow::Continue(()));
                    }
                };
                // A reply the provider is cancelling itself takes no cancel.
                if generating && !self.interrupting {
                    out.send(
                        LiveLane::Control,
                        r#"{"type":"response.cancel"}"#.to_owned(),
                    )?;
                }
                // The provider paces a track itself: it drops what it has
                // not sent of the reply it plays, and no other reply's.
                if playing {
                    out.send(
                        LiveLane::Control,
                        r#"{"type":"output_audio_buffer.clear"}"#.to_owned(),
                    )?;
                } else if !in_events || unheard.is_empty() {
                    out.emit(LiveEvent::NotTruncated { reply })?;
                }
                for (item, index, heard) in unheard.into_iter().filter(|_| in_events) {
                    let end = u64::try_from(heard.as_millis()).unwrap_or(u64::MAX);
                    send_typed(
                        out,
                        &ItemTruncate {
                            kind: "conversation.item.truncate",
                            item_id: &item,
                            content_index: index,
                            audio_end_ms: end,
                        },
                    )?;
                }
            }
            LiveInput::Control(command, LiveControl::ToolResult { call, output }) => {
                if let Err(unknown) = self.replies.answer(&call, output) {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: unknown,
                    })?;
                }
                self.answer(out)?;
            }
            LiveInput::Control(command, LiveControl::Native(RealtimeControl::SetLanguage(tag))) => {
                let Some(model) = self.transcription_model.as_deref() else {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: LiveError::Unsupported(
                            "Realtime session cannot change transcription language when input transcription is disabled",
                        ),
                    })?;
                    return Ok(ControlFlow::Continue(()));
                };
                if let Err(limit_err) = self.pending_language_updates.register_with(
                    command,
                    now,
                    self.options.receipt_deadline,
                    tag.clone(),
                ) {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: limit_err,
                    })?;
                    return Ok(ControlFlow::Continue(()));
                }
                let wire_id = self.ids.wire_id(command);
                let session = match self.dialect {
                    RealtimeDialect::OpenAi => json!({
                        "type": "realtime",
                        "audio": {
                            "input": {
                                "transcription": {
                                    "model": model,
                                    "language": tag.as_str(),
                                }
                            }
                        }
                    }),
                    RealtimeDialect::Xai => json!({
                        "audio": {
                            "input": {
                                "transcription": {
                                    "language_hint": tag.as_str(),
                                }
                            }
                        }
                    }),
                };
                send(
                    out,
                    json!({
                        "type": "session.update",
                        "event_id": wire_id,
                        "session": session,
                    }),
                )?;
            }
            LiveInput::Control(_, LiveControl::Close) => out.close(None),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
