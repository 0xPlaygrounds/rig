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

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use super::{OpenAIConfig, encode_audio_format};
use crate::calls::{Habits, Tell};
use crate::error::{EncodeError, ProviderError, ResponseFault::Malformed};
use crate::http_client::{MultipartForm, NoBody, Request};
use crate::live::{
    Activity, Answer, AudioFormat, AudioRoute, CallClosed, Caller, CommandId, CommandIds,
    CutSupport, ErrorClass, Floor, InlineList, LanguageTag, LiveCapabilities, LiveChannel,
    LiveControl, LiveError, LiveEvent, LiveInput, LiveLane, LiveMachine, LiveMedia, LiveOptions,
    LiveSetup, LiveSideband, LiveSocket, LiveWire, Offer, OptObj, OptStr, OptU64, RawFrame,
    Receipt, Receipts, Replies, ReplyStatus, SetupError, Stop, VoiceId, contains_token, decode,
    encode_audio_frame, extra_overrides, merged, parse_object, readable, repeated_bounded, send,
    send_mic_frame, validate_extra_object, validate_tools,
};
#[cfg(test)]
use crate::live::{ReplyEndReason, encode, text};
use crate::providers::internal::{chat::nonempty, object, set_fields};
use crate::session::{Input, Machine, MainHandoff, Tx};

pub use crate::live::ReplyUsage;
pub use transcription::{
    RealtimeTranscription, TranscriptionCommand, TranscriptionEvent, TranscriptionUsage,
};

pub mod transcription;

/// Source of a Realtime reply's `Said` events, fixed when the reply starts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplyOutput {
    /// Generated text, not a transcript of native audio.
    Text,
    /// Native audio. Its transcript must not be synthesized again.
    Audio,
}

/// OpenAI Realtime–specific control commands sent via
/// [`LinkSession::native`](crate::session::LinkSession::native) or
/// [`LiveControl::Native`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RealtimeControl {
    /// Update the input audio transcription language in place via
    /// `session.update`. A language echo acknowledges the oldest matching
    /// pending command whose frame the link has taken. The echo confirms
    /// the observed language, not which command set it. A late echo after
    /// timeout can match a newer request for the same language. Stepping
    /// with a bare [`Tx`] queues frames without handing them to a link.
    SetLanguage(LanguageTag),
    /// Append context after `Ready`, without asking for a response or
    /// executing historical tool calls. Queue admission is not a receipt.
    /// OpenAI's refusal of an item, this or of a text or a tool result, is
    /// told as [`LiveEvent::Refused`] where its error says which item it
    /// means, and else as [`LiveEvent::Error`].
    /// Use unique historical ids. An id tracked by a live reply is refused.
    /// Use [`LiveControl::ToolResult`] for an outstanding live call instead.
    Append(ConversationItem),
    /// Tell all of these, and ask for one reply to them: what
    /// [`LinkSession::tell`](crate::session::LinkSession::tell) sends. The answer to a call
    /// that waits for none refuses them all.
    Tell(Vec<Tell>),
    /// Cut a reply without saying how much of it was heard. The provider stops
    /// generating it and keeps all it made, transcript included, where
    /// [`LiveControl::Cut`] has it forget what lies past the position. For an
    /// app that does not know its playback position: a made-up one would
    /// erase words that were heard. Answered with
    /// [`LiveEvent::NotTruncated`].
    Cancel {
        /// The reply.
        reply: u64,
    },
}

/// One item to add to the current OpenAI Realtime conversation.
#[derive(Clone, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConversationItem {
    /// A message, preserving the order of its content parts.
    Message {
        /// Author of the retained message.
        role: MessageRole,
        /// The message parts.
        content: Vec<MessageContent>,
    },
    /// A previous tool invocation, not a new request to execute it.
    FunctionCall {
        /// Identifier referenced by its output.
        call_id: String,
        /// Tool name.
        name: String,
        /// Arguments encoded as JSON text.
        arguments: String,
    },
    /// The result of a previous invocation.
    FunctionCallOutput {
        /// Identifier of the invocation.
        call_id: String,
        /// Result text.
        output: String,
    },
}

impl std::fmt::Debug for ConversationItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConversationItem([redacted])")
    }
}

/// Role of a Realtime conversation message.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    /// The person.
    User,
    /// The assistant.
    Assistant,
    /// Standing instructions.
    System,
}

/// Content of one Realtime message.
#[derive(Clone, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessageContent {
    /// Text supplied to the model.
    InputText {
        /// The input.
        text: String,
    },
    /// Audio supplied to the model.
    InputAudio {
        /// Base64 audio in the negotiated input format.
        audio: String,
    },
    /// Previously generated text.
    OutputText {
        /// The output.
        text: String,
    },
}

impl std::fmt::Debug for MessageContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MessageContent([redacted])")
    }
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
const TRANSCRIPTION_MODEL: &str = "gpt-4o-mini-transcribe";

/// PCM16 at `rate` Hz, which must not be zero.
const fn pcm(rate: u32) -> AudioFormat {
    AudioFormat::pcm16(NonZeroU32::MIN.saturating_add(rate.saturating_sub(1)))
}

/// The formats xAI Grok Voice takes in its events, each way.
const XAI_FORMATS: [AudioFormat; 9] = [
    pcm(8_000),
    pcm(16_000),
    pcm(22_050),
    pcm(24_000),
    pcm(32_000),
    pcm(44_100),
    pcm(48_000),
    AudioFormat::G711Mu,
    AudioFormat::G711A,
];

/// Have the provider forget a part of a cut reply past where it was heard.
fn truncate<W: LiveWire>(
    (item, index, heard): (String, u64, Duration),
    out: &mut Tx<W, LiveEvent>,
) -> Result<(), ProviderError> {
    let end = u64::try_from(heard.as_millis()).unwrap_or(u64::MAX);
    send(
        out,
        json!({
            "type": "conversation.item.truncate",
            "item_id": item,
            "content_index": index,
            "audio_end_ms": end,
        }),
    )
}

/// Remember a new id, or report a repeat without refreshing its place.
fn repeated(recent: &mut VecDeque<String>, id: &str) -> bool {
    repeated_bounded(recent, 64, id)
}

impl RealtimeDialect {
    /// The formats a session on a WebSocket of this dialect can be set up
    /// with, each way.
    const fn formats(self) -> &'static [AudioFormat] {
        match self {
            Self::OpenAi => &[FORMAT],
            Self::Xai => &XAI_FORMATS,
        }
    }
}

/// The input transcription object that sets `tag`, at startup or in place.
fn transcription_json(dialect: RealtimeDialect, model: &str, tag: &LanguageTag) -> Value {
    match dialect {
        RealtimeDialect::OpenAi => json!({"model": model, "language": tag.as_str()}),
        RealtimeDialect::Xai => json!({"language_hint": tag.as_str()}),
    }
}

/// The format a session description names, where it is one this side
/// represents. G.711 is at 8 kHz: a format naming another rate is none.
fn decode_audio_format(value: &Value) -> Option<AudioFormat> {
    let rate = value.get("rate").filter(|rate| !rate.is_null());
    let g711 = rate.is_none_or(|rate| rate.as_u64() == Some(8_000));
    match value.get("type")?.as_str()? {
        "audio/pcm" => AudioFormat::try_pcm16(u32::try_from(rate?.as_u64()?).ok()?),
        "audio/pcmu" if g711 => Some(AudioFormat::G711Mu),
        "audio/pcma" if g711 => Some(AudioFormat::G711A),
        _ => None,
    }
}

impl OpenAIConfig {
    /// Whether this configuration uses the named provider dialect.
    pub(crate) fn is_dialect(&self, name: &str) -> bool {
        self.dialect.name == name
    }

    /// The handshake request of a Realtime WebSocket whose query names `value` as `name`.
    fn realtime_ws(&self, name: &str, value: &str) -> Result<Request<NoBody>, EncodeError> {
        let base_has_v1 = url::Url::parse(&self.base_url)
            .ok()
            .and_then(|u| {
                u.path_segments()
                    .and_then(|mut segs| segs.rfind(|s| !s.is_empty()))
                    .map(|last| last == "v1")
            })
            .unwrap_or(false);
        let path = if self.dialect.name == crate::providers::xai::PROVIDER_NAME && !base_has_v1 {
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
///
/// [`LiveSetup::input_language`] goes in the startup transcription settings
/// of a socket or a call's offer; a sideband refuses it. On a socket
/// [`LiveEvent::Ready`] reports the formats the provider's first
/// `session.updated` names, and the machine takes each one it reads as its
/// own: [`LiveMachine::input_format`] and [`LiveMachine::output_format`] say which it
/// uses. No reply audio is taken before then. Transcripts carry the
/// provider's item and part, and the speech start of an item among the
/// latest 64 that started is not told again. The machine also ignores
/// repeats of the latest 64 distinct non-empty `session.updated` event ids.
pub struct Realtime<W = LiveSocket> {
    dialect: RealtimeDialect,
    input_format: AudioFormat,
    setup: Option<LiveSetup>,
    options: LiveOptions,
    ids: CommandIds,
    manual: bool,
    text_only: bool,
    terminal_calls: bool,
    ready: bool,
    /// Input transcription model when input transcription is enabled (`None`
    /// disables in-place `SetLanguage`).
    transcription_model: Option<String>,
    /// Pending in-place `SetLanguage` commands waiting on a matching
    /// `session.updated` (bounded and deadline-tracked via [`Receipts`]).
    pending_language_updates: Receipts<(LanguageTag, MainHandoff)>,
    /// Commands that gave the conversation an item, which only an error
    /// answers, with the call an item is the result of. Kept apart so that
    /// they evict no update.
    item_errors: Receipts<Option<String>>,
    /// Server event ids, including the update that made the session ready.
    updates: VecDeque<String>,
    /// A frame that could not be read was skipped, and no reply began since: it may have
    /// been the start of one. Whether a request was refused since.
    skipped: Option<bool>,
    /// The provider cancels a reply the person speaks over, by the setup as sent.
    interrupts: bool,
    /// The provider answers the person unasked, by the setup as sent.
    answers: bool,
    floor: Floor,
    replies: Replies,
    /// The provider heard the person over the reply in progress, and cancels it itself.
    interrupting: bool,
    /// The items of the latest speech starts, oldest first.
    starts: VecDeque<String>,
    /// The reply the provider plays on its track, and the status its
    /// generation ended with, once it has.
    playing: Option<(u64, Option<ReplyStatus>)>,
    /// The parts not heard to their end of cut replies the provider still
    /// generates, each with where in it playback stopped.
    truncations: BTreeMap<u64, Vec<(String, u64, Duration)>>,
    /// The response the provider generates, during which it begins no other.
    generating: Option<String>,
    /// The provider refused to begin a reply during one of its own: it is to be asked
    /// again. A response that begins before that answers what it was for.
    owes: bool,
    /// A result went out after a response was asked for that has not begun.
    crossed: bool,
    /// The reply during which the provider refused to answer the person, where it completed
    /// with calls: their results go before the answer is asked for again.
    refused_in: Option<u64>,
    /// What the person wrote and the provider was not told yet, with the ids it goes
    /// under.
    written: Vec<(Option<String>, String)>,
    /// A response was asked for, and neither it nor a refusal has come.
    asked: bool,
    /// How long the provider may send nothing while it owes a reply.
    reply_timeout: Option<Duration>,
    /// Since when it has sent nothing of a reply it owes.
    silent: Option<Duration>,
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
    /// the setup asks for no turn detection. Mark their speech with
    /// [`LiveMedia::Activity`] too: a tool's result or a text given meanwhile then waits
    /// until they are answered, where else the model talks over them. Cut the reply they
    /// speak over ([`LiveControl::Cut`]): nothing interrupts it here, and the provider
    /// answers them only once it has made all of it, which can take half a minute. On a call the setup's extra
    /// fields say so. A sideband may set the call's turn detection through
    /// them, and can end no turn itself.
    #[must_use]
    pub fn manual_turns(mut self) -> Self {
        self.manual = true;
        self
    }

    /// Ask OpenAI Realtime for text instead of generated audio. For text-only
    /// replies [`LiveEvent::Said`] carries deltas and replacement finals only
    /// while the reply is open and uncut. For audio replies it carries audio
    /// transcripts, not previews. The event alone does not distinguish them.
    /// A response can override the session default. Do not infer playback
    /// permission from this setting.
    #[must_use]
    pub fn text_output(mut self) -> Self {
        self.text_only = true;
        self
    }

    /// Set both input and output audio formats for event-carried WebSocket
    /// audio (for dialects that support multiple formats, such as xAI Grok
    /// Voice).
    #[must_use]
    pub fn with_audio_format(self, format: AudioFormat) -> Self {
        self.with_audio_formats(format, format)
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
        let mut machine = Realtime::on_wire(None, heard, "rt");
        let session = machine.session(setup)?;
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
            text_only: false,
            terminal_calls: false,
            ready: false,
            transcription_model: (W::AUDIO != AudioRoute::Elsewhere)
                .then(|| TRANSCRIPTION_MODEL.to_owned()),
            pending_language_updates: Receipts::default(),
            item_errors: Receipts::default(),
            updates: VecDeque::new(),
            skipped: None,
            interrupts: false,
            answers: false,
            floor: Floor::default(),
            replies: Replies::new(format),
            interrupting: false,
            starts: VecDeque::new(),
            playing: None,
            truncations: BTreeMap::new(),
            generating: None,
            owes: false,
            crossed: false,
            refused_in: None,
            written: Vec::new(),
            asked: false,
            reply_timeout: None,
            silent: None,
            wire: PhantomData,
        }
    }

    pub(crate) fn with_dialect(mut self, dialect: RealtimeDialect) -> Self {
        self.dialect = dialect;
        if dialect == RealtimeDialect::Xai {
            self.ids = CommandIds::new("xai");
            self.transcription_model = Some(String::new());
        }
        self
    }

    /// Also announce complete function calls reported only in `response.done`.
    /// Calls already announced from argument events are not repeated. An argument event that
    /// names no tool announces nothing then: its call is taken from that report. Disabled by
    /// default.
    #[must_use]
    pub fn with_terminal_calls(mut self) -> Self {
        self.terminal_calls = true;
        self
    }

    /// Look up a retained reply's output, including per-response overrides.
    /// Unknown or evicted replies grant no playback authority.
    #[must_use]
    pub fn reply_output(&self, reply: u64) -> Option<ReplyOutput> {
        self.replies.facts(reply).map(|(text, _)| {
            if text {
                ReplyOutput::Text
            } else {
                ReplyOutput::Audio
            }
        })
    }

    /// Usage available when draining `ReplyEnded`, while the reply is retained.
    #[must_use]
    pub fn reply_usage(&self, reply: u64) -> Option<ReplyUsage> {
        self.replies.facts(reply)?.1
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

    /// Fail the session with [`ProviderError::Stalled`] if the provider sends nothing
    /// for `timeout` while it owes a reply: one it was asked for or has begun. A
    /// session in which nobody speaks owes none, and a person whose speech the
    /// provider has not answered yet is not told apart from that. Off by default, and
    /// with `Duration::ZERO`. A healthy provider has been silent for eleven seconds.
    #[must_use]
    pub fn with_reply_timeout(mut self, timeout: Duration) -> Self {
        self.reply_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// How many chunks of audio were held back: those that came for a
    /// reply after it was cut or ended, and those of a track that were
    /// handed over while the provider played no reply.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    fn validate_wire(&self, setup: &LiveSetup) -> Result<(), SetupError> {
        if self.text_only && self.dialect != RealtimeDialect::OpenAi {
            return Err(SetupError::new(
                "output_modalities",
                "text",
                "text output requires OpenAI Realtime",
            ));
        }
        if W::AUDIO == AudioRoute::Track && setup.model.trim().is_empty() {
            return Err(SetupError::new(
                "model",
                &setup.model,
                "model must not be empty for a Realtime WebRTC offer",
            ));
        }
        if W::AUDIO == AudioRoute::Elsewhere
            && let Some(language) = &setup.input_language
        {
            return Err(SetupError::new(
                "input_language",
                language.as_str(),
                "a sideband sets no input transcription language: set it on the call",
            ));
        }
        if W::AUDIO == AudioRoute::Events {
            for (field, format) in [
                ("input_format", self.input_format),
                ("output_format", self.replies.format),
            ] {
                if !self.dialect.formats().contains(&format) {
                    let reason = match self.dialect {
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
            if let Some(extra) = setup.extra.as_ref().and_then(Value::as_object)
                && ["input", "output"]
                    .iter()
                    .any(|side| extra_overrides(extra, &["audio", side, "format"]))
            {
                return Err(SetupError::new(
                    "extra",
                    "audio.format",
                    "configure WebSocket audio formats with Realtime::with_audio_format(s), not extra",
                ));
            }
        }
        validate_realtime_setup(setup)
    }

    /// Build the setup once, and take the session flags from the final body.
    fn session(&mut self, setup: LiveSetup) -> Result<Value, SetupError> {
        self.validate_wire(&setup)?;
        let voice = setup.voice.as_ref().and_then(VoiceId::as_named);
        let tools = setup
            .tools
            .into_iter()
            .map(|tool| {
                object! {
                    "type": "function", "name": String::from(tool.name),
                    "description": tool.description, "parameters": tool.parameters,
                }
            })
            .collect::<Vec<_>>();
        let instructions = setup.instructions;
        // A sideband changes only what its setup holds. Turn ownership stays with the call.
        if W::AUDIO == AudioRoute::Elsewhere {
            let instructions = (!instructions.is_empty()).then_some(instructions.into());
            let audio = voice.map(|name| json!({"output": {"voice": name}}));
            let fields = set_fields([
                ("type", Some("realtime".into())),
                ("instructions", instructions),
                ("tools", nonempty(tools)),
                ("audio", audio),
            ]);
            let session = merged(Value::Object(fields), setup.extra);
            self.text_only = self.text_mode(session.get("output_modalities"));
            return Ok(session);
        }
        let detection = if self.manual {
            Value::Null
        } else {
            json!({"type": "server_vad"})
        };
        let format = |value| (W::AUDIO == AudioRoute::Events).then(|| encode_audio_format(value));
        let transcription = setup
            .input_language
            .as_ref()
            .map(|tag| transcription_json(self.dialect, TRANSCRIPTION_MODEL, tag));
        let input_format = format(self.input_format);
        let output_format = format(self.replies.format);
        let audio = |input: serde_json::Map<String, Value>, output: Option<Value>| {
            (!input.is_empty()).then(|| {
                Value::Object(set_fields([
                    ("input", Some(input.into())),
                    ("output", output),
                ]))
            })
        };
        let fields = match self.dialect {
            RealtimeDialect::Xai => {
                let input =
                    set_fields([("format", input_format), ("transcription", transcription)]);
                let output = output_format.map(|format| object! {"format": format});
                set_fields([
                    ("instructions", Some(instructions.into())),
                    ("turn_detection", Some(detection)),
                    ("tools", Some(Value::Array(tools))),
                    ("voice", voice.map(Value::from)),
                    ("audio", audio(input, output)),
                ])
            }
            RealtimeDialect::OpenAi => {
                let transcription =
                    transcription.unwrap_or_else(|| json!({"model": TRANSCRIPTION_MODEL}));
                let input = set_fields([
                    ("turn_detection", Some(detection)),
                    ("transcription", Some(transcription)),
                    ("format", input_format),
                ]);
                let output = (!self.text_only).then(|| {
                    set_fields([("format", output_format), ("voice", voice.map(Value::from))])
                        .into()
                });
                let model = (W::AUDIO == AudioRoute::Track).then_some(setup.model.into());
                let mode = if self.text_only { "text" } else { "audio" };
                set_fields([
                    ("type", Some("realtime".into())),
                    ("output_modalities", Some(json!([mode]))),
                    ("instructions", Some(instructions.into())),
                    ("audio", audio(input, output)),
                    ("tools", Some(Value::Array(tools))),
                    ("model", model),
                ])
            }
        };
        let session = merged(Value::Object(fields), setup.extra);
        let _ = self.sync_session_flags(&session);
        Ok(session)
    }

    /// Queue the setup, if the machine still holds it.
    fn configure(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        let Some(setup) = self.setup.take() else {
            return Ok(());
        };
        let session = self.session(setup).map_err(ProviderError::request)?;
        send(out, object! {"type": "session.update", "session": session})
    }

    fn text_mode(&self, modalities: Option<&Value>) -> bool {
        match (self.dialect, modalities.and_then(Value::as_array)) {
            (RealtimeDialect::OpenAi, Some(modes)) => {
                matches!(modes.as_slice(), [only] if only == "text")
            }
            _ => self.text_only,
        }
    }

    /// Later descriptions may change output, turn ownership and transcription independently.
    /// Return the reported language, if any, for receipt matching.
    fn sync_session_flags<'a>(&mut self, session: &'a Value) -> Option<&'a str> {
        self.text_only = self.text_mode(session.get("output_modalities"));
        let input = session.pointer("/audio/input");
        let source = match self.dialect {
            RealtimeDialect::OpenAi => input,
            RealtimeDialect::Xai => Some(session),
        };
        if let Some(detection) = source.and_then(|s| s.get("turn_detection")) {
            self.manual = detection.is_null();
            self.interrupts =
                !self.manual && detection.get("interrupt_response") != Some(&Value::Bool(false));
            self.interrupting &= self.interrupts;
            self.answers =
                !self.manual && detection.get("create_response") != Some(&Value::Bool(false));
        }
        let transcription = input?.get("transcription")?;
        if transcription.is_null() {
            self.transcription_model = None;
        }
        let map = transcription.as_object()?;
        let (model, language) = match self.dialect {
            RealtimeDialect::OpenAi => (
                map.get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(TRANSCRIPTION_MODEL),
                map.get("language"),
            ),
            RealtimeDialect::Xai => ("", map.get("language_hint").or_else(|| map.get("language"))),
        };
        self.transcription_model = Some(model.to_owned());
        language?.as_str().filter(|lang| !lang.is_empty())
    }

    fn set_up(
        &mut self,
        event_id: Option<&str>,
        session: Option<&RawValue>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        let event_id = event_id.filter(|id| !id.is_empty());
        if event_id.is_some_and(|id| repeated(&mut self.updates, id)) {
            return Ok(());
        }
        let parsed = session
            .and_then(|raw| serde_json::from_str(raw.get()).ok())
            .unwrap_or(Value::Null);
        let returned_lang = self.sync_session_flags(&parsed);
        if std::mem::replace(&mut self.ready, true) {
            let pending = &mut self.pending_language_updates;
            if let Some(lang) = returned_lang
                && let Some((command, _)) = pending.take(|_, (tag, frame)| {
                    out.handed_over(*frame) && tag.as_str().eq_ignore_ascii_case(lang)
                })
            {
                out.emit(LiveEvent::Accepted {
                    command,
                    receipt: Receipt {
                        event_id: event_id.map(str::to_owned),
                        ..Receipt::default()
                    },
                })?;
            }
            return Ok(());
        }
        let field = |key: &str| parsed.get(key).and_then(Value::as_str);
        // A track's codec and a sideband's call are set up elsewhere: only a socket's echo is read.
        let echo = |ptr| {
            (W::AUDIO == AudioRoute::Events)
                .then(|| decode_audio_format(parsed.pointer(ptr)?))
                .flatten()
        };
        let (input, output) = (echo("/audio/input/format"), echo("/audio/output/format"));
        self.input_format = input.unwrap_or(self.input_format);
        self.replies.format = output.unwrap_or(self.replies.format);
        out.emit(LiveEvent::Ready {
            session: field("id").filter(|id| !id.is_empty()).map(str::to_owned),
            model: field("model").unwrap_or_default().to_owned(),
            input,
            output,
        })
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
        self.replies.provider_end(reply, status, retire, out)?;
        for unheard in self.truncations.remove(&reply).into_iter().flatten() {
            truncate(unheard, out)?;
        }
        self.answer(out)
    }

    /// The id to send with the item `command` gives, by which an error names
    /// it. xAI is not known to take one.
    fn item_id(
        &mut self,
        command: CommandId,
        now: Duration,
        result_of: Option<String>,
    ) -> Result<Option<String>, LiveError> {
        if self.dialect != RealtimeDialect::OpenAi {
            return Ok(None);
        }
        let ids = &mut self.ids;
        let (wire, register) = self.item_errors.prepare(ids, command, now, None)?;
        register(result_of);
        Ok(Some(wire))
    }

    /// Send the result of a call. One item can go under the id of its command.
    fn result(
        &mut self,
        command: Option<CommandId>,
        now: Duration,
        (call, output): (&str, &str),
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), Stop> {
        let event_id = match command {
            Some(command) => self.item_id(command, now, Some(call.to_owned()))?,
            None => None,
        };
        let (event_id, call_id) = (event_id.as_deref(), call);
        let item = ResponseItem::FunctionCallOutput { call_id, output };
        send(out, ConversationCreate { event_id, item })?;
        self.crossed |= self.asked;
        Ok(self.replies.queued(call, out)?)
    }

    /// Ask for a reply to what the provider has to answer: the results that were sent, and
    /// what the person wrote, which is sent here. It waits until the provider generates no
    /// reply and owes the person none: what comes during another stands before what that
    /// one says, and the model then takes it as dealt with. The answer to a turn the app
    /// ended is asked for again where the provider refused it: it does not wait for itself,
    /// but for the results of the reply that was in the way.
    fn answer(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        let (free, refused_in) = (self.floor.is_free(), self.refused_in);
        let again = self.manual && self.floor.is_asked();
        // It would refuse a second request too.
        if self.generating.is_some()
            || self.asked
            || !(free || again)
            || (again && refused_in.is_some_and(|reply| self.replies.awaits(reply)))
        {
            return Ok(());
        }
        // A reply that is still played goes on until it is over.
        let mut asks = self.owes && self.replies.open().is_none();
        let written = if free { self.written.len() } else { 0 };
        for (event_id, said) in self.written.drain(..written) {
            let (event_id, item) = (event_id.as_deref(), ResponseItem::user(said));
            send(out, ConversationCreate { event_id, item })?;
            asks = true;
        }
        if asks {
            self.owes = false;
            send(out, signal("response.create"))?;
            self.asked = true;
        }
        Ok(())
    }

    /// The provider begins the reply it calls `id`.
    fn begins(
        &mut self,
        id: &str,
        text_only: bool,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        (self.generating, self.asked, self.skipped) = (Some(id.to_owned()), false, None);
        // What went out after it was asked for is not in it.
        (self.owes, self.crossed) = (self.crossed, false);
        self.refused_in = None;
        self.floor.answers();
        if self.replies.of(id).is_none() {
            self.replies.make_room(out)?;
        }
        if let Some(reply) = self.replies.named(id, text_only)? {
            self.interrupting = false;
            out.emit(LiveEvent::ReplyStarted { reply })?;
        }
        Ok(())
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ResponseItem<'a> {
    Message {
        role: MessageRole,
        content: [MessageContent; 1],
    },
    FunctionCallOutput {
        call_id: &'a str,
        output: &'a str,
    },
    #[serde(untagged)]
    Backend(&'a Value),
}

impl ResponseItem<'_> {
    pub(super) fn user(text: String) -> Self {
        Self::Message {
            role: MessageRole::User,
            content: [MessageContent::InputText { text }],
        }
    }
}

/// A type-only frame, sent directly or inside a GPT Live command envelope.
pub(super) fn signal(kind: &'static str) -> impl Serialize {
    #[derive(Serialize)]
    struct Signal {
        r#type: &'static str,
    }
    Signal { r#type: kind }
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "response.cancel")]
struct ResponseCancel<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    response_id: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "conversation.item.create")]
struct ConversationCreate<'a, T> {
    #[serde(skip_serializing_if = "Option::is_none")]
    event_id: Option<&'a str>,
    item: T,
}

/// The provider's `error` object as an event, parsed lazily from its raw slice.
#[derive(Default)]
pub(super) struct ParsedProviderError {
    pub(super) code: Option<String>,
    pub(super) message: String,
    pub(super) param: Option<String>,
    pub(super) client_event_id: Option<String>,
    pub(super) event_id: Option<String>,
}

pub(super) fn parse_provider_error(error: Option<&RawValue>) -> ParsedProviderError {
    let Some(Value::Object(mut parsed)) =
        error.and_then(|raw| serde_json::from_str(raw.get()).ok())
    else {
        return ParsedProviderError::default();
    };
    let mut field = |name: &str| match parsed.get_mut(name).map(Value::take) {
        Some(Value::String(s)) if !s.is_empty() => Some(s),
        _ => None,
    };
    ParsedProviderError {
        code: field("code"),
        message: field("message").unwrap_or_default(),
        param: field("param"),
        client_event_id: field("client_event_id"),
        event_id: field("event_id"),
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RealtimeFrame<'a> {
    #[serde(rename = "type", borrow)]
    kind: OptStr<'a>,
    event_id: OptStr<'a>,
    response_id: OptStr<'a>,
    item_id: OptStr<'a>,
    content_index: OptU64,
    delta: OptStr<'a>,
    text: OptStr<'a>,
    transcript: OptStr<'a>,
    call_id: OptStr<'a>,
    name: OptStr<'a>,
    arguments: OptStr<'a>,
    audio_end_ms: OptU64,
    response: OptObj<RealtimeResponse<'a>>,
    part: OptObj<RealtimePart<'a>>,
    item: OptObj<RealtimeItem<'a>>,
    session: Option<&'a RawValue>,
    error: Option<&'a RawValue>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RealtimeResponse<'a> {
    #[serde(borrow)]
    id: OptStr<'a>,
    status: OptStr<'a>,
    output_modalities: Option<Value>,
}

/// What only `response.done` reports, read apart from the shared frame. A
/// repeated member here must not end a session that never asked for it, nor a
/// bad call hide the usage.
#[derive(Default, Deserialize)]
#[serde(default)]
struct ResponseDone<'a> {
    #[serde(borrow)]
    response: ResponseReport<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ResponseReport<'a> {
    usage: OptObj<ResponseCounts>,
    #[serde(borrow)]
    output: Option<&'a RawValue>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ReportedCall<'a> {
    #[serde(rename = "type", borrow)]
    kind: OptStr<'a>,
    call_id: OptStr<'a>,
    name: OptStr<'a>,
    arguments: OptStr<'a>,
    status: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ResponseCounts {
    input_tokens: OptU64,
    output_tokens: OptU64,
    total_tokens: OptU64,
}

#[derive(Deserialize)]
struct RealtimePart<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RealtimeItem<'a> {
    #[serde(rename = "type", borrow)]
    kind: OptStr<'a>,
    call_id: OptStr<'a>,
}

impl<W: LiveWire> LiveMachine for Realtime<W> {
    type NativeControl = RealtimeControl;
    type NativeEvent = Infallible;

    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }

    fn capabilities(&self) -> LiveCapabilities {
        LiveCapabilities {
            text_input: true,
            language_in_place: self.transcription_model.is_some(),
            habits: Habits {
                reads_before_reply: true,
                between_replies: true,
                ..Habits::default()
            },
            ..LiveCapabilities::for_wire::<W>(
                CutSupport::Provider,
                self.dialect.formats(),
                self.input_format,
                self.replies.format,
            )
        }
    }

    fn tells(&self, tells: Vec<Tell>) -> Vec<LiveControl<RealtimeControl>> {
        vec![LiveControl::Native(RealtimeControl::Tell(tells))]
    }

    fn input_format(&self) -> AudioFormat {
        self.input_format
    }

    fn output_format(&self) -> AudioFormat {
        self.replies.format
    }

    fn validate_setup(&self) -> Result<(), SetupError> {
        if let Some(setup) = &self.setup {
            self.validate_wire(setup)?;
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

fn validate_realtime_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    setup.validate_named_voice("Realtime")?;
    validate_tools(&setup.tools, "tools", false)?;
    if !setup.history.is_empty() {
        return Err(SetupError::new(
            "history",
            setup.history.len().to_string(),
            "Realtime does not support startup history in LiveSetup",
        ));
    }
    let extra = validate_extra_object(&setup.extra, "extra")?;
    // Typed and raw transcription language would race in one merged setup.
    if setup.input_language.is_some()
        && let Some(extra) = extra
        && ["language", "language_hint"]
            .iter()
            .any(|leaf| extra_overrides(extra, &["audio", "input", "transcription", leaf]))
    {
        let why =
            "extra cannot set or replace the transcription language LiveSetup::input_language sets";
        return Err(SetupError::new("extra", "audio.input.transcription", why));
    }
    Ok(())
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
    ) -> Result<ControlFlow<()>, ProviderError> {
        let came = matches!(input, Input::Frame(..));
        let turn = self.advance(now, input, out);
        self.silent = match self.generating.is_some() || self.asked {
            true => self.silent.filter(|_| !came).or(Some(now)),
            false => None,
        };
        self.replies.finish_turn(turn, out)
    }

    fn transport_failed(&mut self, out: &mut Tx<W, LiveEvent>) {
        let _ = self.replies.close(CallClosed::MachineFailed, out);
    }

    fn deadline(&self) -> Option<Duration> {
        let updates = self.pending_language_updates.next_deadline();
        let others = self.stalls().into_iter().chain(self.floor.until());
        updates.into_iter().chain(others).min()
    }
}

impl<W: LiveWire> Realtime<W> {
    /// When the provider will have been silent for too long.
    fn stalls(&self) -> Option<Duration> {
        Some(self.silent?.saturating_add(self.reply_timeout?))
    }

    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput<RealtimeControl>, W>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Command(command) => {
                return command.apply(self.ready, out, |input, out| self.ask(now, input, out));
            }
            Input::Closed(close) => return self.replies.link_end(Ok(close), out),
            Input::Failed(error) => return self.replies.link_end(Err(error), out),
            other => {
                match other {
                    // An attached socket is told of no session: its setup opens it.
                    Input::Opened(_) if W::AUDIO == AudioRoute::Elsewhere => self.configure(out)?,
                    Input::Tick => {
                        self.pending_language_updates.expire(now, out)?;
                        if self.floor.until().is_some_and(|at| now >= at) {
                            self.floor.clear();
                            self.answer(out)?;
                        }
                        if let Some(limit) = self.reply_timeout
                            && self.stalls().is_some_and(|at| now >= at)
                        {
                            let silent = LiveError::abnormal("reply timeout");
                            self.replies.close(CallClosed::Session(silent), out)?;
                            return Err(ProviderError::Stalled(limit));
                        }
                    }
                    _ => {}
                }
                return Ok(ControlFlow::Continue(()));
            }
        };
        let event = parse_object::<RealtimeFrame<'_>>(&frame);
        if event.is_err() {
            self.skipped.get_or_insert(false);
        }
        let Some(Some(event)) = readable(&self.options, frame.len(), event, out)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let response_id = event.response_id.as_str();
        let of = event.response.0.as_ref().map(|of| of.id.as_str());
        let named = of.unwrap_or(response_id);
        if let Some(refused) = self.skipped
            && event.kind.as_str() != "response.created"
            && !named.is_empty()
            && self.replies.of(named).is_none()
        {
            // It began before this frame: what was refused since then is still owed.
            let owes = self.owes && refused;
            self.begins(named, self.text_only, out)?;
            self.owes = owes;
        }
        let (reply, mode) = self.replies.output(response_id).unzip();
        let text_only = mode.unwrap_or(self.text_only);
        // The item an event names, where it names one.
        let item = event.item_id.as_option().filter(|item| !item.is_empty());
        // The part of a reply's audio an event names. No index is the first.
        let part = (
            event.item_id.as_str(),
            event.content_index.0.unwrap_or_default(),
        );
        // The two wire spellings differ only in the output prefix.
        let kind = event.kind.as_str();
        let output = kind
            .strip_prefix("response.output_")
            .or_else(|| kind.strip_prefix("response."));
        let mut mirror = false;
        match kind {
            "session.created" => self.configure(out)?,
            "conversation.created" if self.dialect == RealtimeDialect::Xai => {
                self.configure(out)?
            }
            "session.updated" if self.setup.is_none() => {
                self.set_up(event.event_id.as_option(), event.session, out)?
            }
            "input_audio_buffer.speech_started" => {
                // A repeated start must not mark a newer reply as interrupted.
                if item.is_some_and(|id| repeated(&mut self.starts, id)) {
                    return Ok(ControlFlow::Continue(()));
                }
                self.interrupting = self.interrupts && self.replies.open().is_some();
                if self.answers {
                    self.floor.speaks(now);
                }
                let item = item.map(str::to_owned);
                out.emit(LiveEvent::PersonStarted {
                    item,
                    stop_follows: true,
                })?;
            }
            "input_audio_buffer.speech_stopped" => {
                if self.answers {
                    self.floor.stopped(now);
                }
                out.emit(LiveEvent::PersonStopped)?;
            }
            kind @ ("conversation.item.input_audio_transcription.delta"
            | "conversation.item.input_audio_transcription.completed") => {
                let done = kind.ends_with(".completed");
                let text = if done { event.transcript } else { event.delta };
                if let Some(text) = text.0 {
                    out.emit(LiveEvent::Heard {
                        item: item.map(str::to_owned),
                        content_index: event.content_index.0,
                        text: text.into_owned(),
                        done,
                    })?;
                }
                mirror = !done;
            }
            "response.created" => {
                let Some(response) = event.response.0 else {
                    return Ok(ControlFlow::Continue(()));
                };
                let text_only = self.text_mode(response.output_modalities.as_ref());
                self.begins(response.id.as_str(), text_only, out)?;
            }
            // Where the audio is on a track or elsewhere, none is taken from an event.
            _ if output == Some("audio.delta") && W::AUDIO == AudioRoute::Events => {
                // Its format may change at Ready: audio before it is not taken.
                if !self.ready || text_only {
                    return Ok(ControlFlow::Continue(()));
                }
                let data = decode(event.delta.as_str());
                let Some(data) = readable(&self.options, frame.len(), data, out)? else {
                    return Ok(ControlFlow::Continue(()));
                };
                // Audio names its own reply: a late chunk is not the next
                // reply's, and audio that names none is held back.
                if let Some(chunk) = self.replies.audio(reply, Some(part), data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            kind if matches!(
                (text_only, output),
                (true, Some("text.delta" | "text.done"))
                    | (
                        false,
                        Some("audio_transcript.delta" | "audio_transcript.done")
                    )
            ) =>
            {
                let done = kind.ends_with(".done");
                // Only a completed audio transcript may correct a reply that ended.
                // Text for playback must still belong to a live, uncut reply.
                let (reply, body) = match (text_only, done) {
                    (_, false) => (self.replies.saying(response_id), event.delta),
                    (true, true) => (self.replies.saying(response_id), event.text),
                    (false, true) => (reply, event.transcript),
                };
                if let Some(reply) = reply
                    && (!text_only || !self.replies.is_cut(reply))
                    && let Some(text) = body.0
                {
                    out.emit(LiveEvent::Said {
                        reply,
                        item: item.map(str::to_owned),
                        content_index: event.content_index.0,
                        text: text.into_owned(),
                        done,
                    })?;
                }
                mirror = text_only || done;
            }
            "response.function_call_arguments.done" => {
                let (call, name) = (event.call_id.as_str(), Caller::Client(event.name.as_str()));
                let arguments = event.arguments.into_owned();
                // A call is announced once: one without a name waits for the final report.
                if let Some(reply) = reply
                    && !(self.terminal_calls && event.name.as_str().is_empty())
                    && let Some(called) = self.replies.announce(reply, call, name, arguments)?
                {
                    out.emit(called)?;
                }
            }
            "response.done" => {
                let Some(resp) = event.response.0 else {
                    return Ok(ControlFlow::Continue(()));
                };
                self.generating.take_if(|id| id == resp.id.as_str());
                if self.manual && self.owes {
                    // The provider refused to answer them during this one, whenever it began.
                    self.floor.unanswered(now);
                }
                self.floor.said();
                let Some(reply) = self.replies.of(resp.id.as_str()) else {
                    self.answer(out)?;
                    return Ok(ControlFlow::Continue(()));
                };
                let status = match resp.status.as_str() {
                    "completed" => ReplyStatus::Completed,
                    "cancelled" => ReplyStatus::Cut,
                    other => ReplyStatus::Other(other.to_owned()),
                };
                let report = match serde_json::from_str::<ResponseDone<'_>>(&frame) {
                    Err(_) if self.terminal_calls => {
                        return Err(Malformed.because("invalid response report"));
                    }
                    done => done.unwrap_or_default().response,
                };
                if let Some(counts) = report.usage.0 {
                    let usage = ReplyUsage {
                        input_tokens: counts.input_tokens.0,
                        output_tokens: counts.output_tokens.0,
                        total_tokens: counts.total_tokens.0,
                    };
                    self.replies.record_usage(reply, usage);
                }
                // A track may still play a reply whose first report already counted.
                let reported = matches!(&self.playing, Some((id, Some(_))) if *id == reply);
                if self.terminal_calls
                    && status == ReplyStatus::Completed
                    && !reported
                    && let Some(output) = report.output
                {
                    let items: InlineList<OptObj<ReportedCall<'_>>> =
                        serde_json::from_str(output.get())
                            .map_err(|_| Malformed.because("invalid response output"))?;
                    for item in items.as_slice().iter().filter_map(|item| item.0.as_ref()) {
                        let (call, name) = (item.call_id.as_str(), item.name.as_str());
                        if item.kind.as_str() == "function_call"
                            && matches!(item.status.as_str(), "" | "completed")
                            && !call.is_empty()
                            && !name.is_empty()
                            && let Some(arguments) = item.arguments.as_option()
                            && let Some(called) = self.replies.announce(
                                reply,
                                call,
                                Caller::Client(name),
                                arguments.to_owned(),
                            )?
                        {
                            out.emit(called)?;
                        }
                    }
                }
                let completed = status == ReplyStatus::Completed;
                if self.owes && completed && self.replies.has_waiting_calls(reply) {
                    self.refused_in = Some(reply);
                }
                // What the provider still plays of it is the reply's: it ends when that stops.
                match &mut self.playing {
                    Some((playing, done)) if *playing == reply && status != ReplyStatus::Cut => {
                        *done = Some(status);
                    }
                    _ => self.finish(reply, status, out)?,
                }
                self.answer(out)?;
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
                if !text_only && let Some(reply) = reply {
                    self.replies.part(reply, part.0, part.1);
                }
            }
            "output_audio_buffer.started" if W::AUDIO == AudioRoute::Track => {
                // A start that names no reply in progress and uncut is late: the one playing goes on.
                let named = self.replies.saying(response_id).filter(|_| !text_only);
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
                    && !text_only
                    && let Some(reply) = self.replies.saying(response_id)
                {
                    self.replies.interrupt(reply, out)?;
                }
                // A stop that names another reply than the one playing is late: that one goes on.
                let stopped = self.playing.take_if(|playing| Some(playing.0) == reply);
                if let Some((reply, Some(status))) = stopped {
                    self.finish(reply, status, out)?;
                }
            }
            "conversation.item.added" | "conversation.item.done" => {
                if let Some(item) = event.item.0
                    && item.kind.as_str() == "function_call_output"
                {
                    // Whichever connection gave the result, the call waits for none.
                    self.replies
                        .cancel(item.call_id.as_str(), CallClosed::Withdrawn, out)?;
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
                // Whatever it refuses, it is not silent.
                self.asked = false;
                // A response of the provider's own crossed the request on the wire.
                if parsed.code.as_deref() == Some("conversation_already_has_active_response") {
                    // It ends later than this error: asked before that, it refuses again.
                    self.owes = true;
                    self.skipped = self.skipped.map(|_| true);
                    return Ok(ControlFlow::Continue(()));
                }
                let command = parsed
                    .client_event_id
                    .as_deref()
                    .or(parsed.event_id.as_deref())
                    .and_then(|wire| {
                        let update = self.pending_language_updates.take_wire(
                            &self.ids,
                            wire,
                            |(_, frame)| out.handed_over(*frame),
                        );
                        let update = update.map(|(command, _)| (command, false));
                        update.or_else(|| {
                            let item = self.item_errors.take_wire(&self.ids, wire, |_| true);
                            item.map(|(command, _)| (command, true))
                        })
                    })
                    // OpenAI names a call it does not know in the message only.
                    .or_else(|| {
                        let unknown = parsed.code.as_deref() == Some("invalid_tool_call_id");
                        let item = self.item_errors.take(|_, call| {
                            let call = call.as_deref().filter(|_| unknown);
                            call.is_some_and(|call| contains_token(&parsed.message, call))
                        });
                        item.map(|(command, _)| (command, true))
                    });
                // The provider refused one item and keeps the session.
                let class = match command {
                    Some((_, true)) => ErrorClass::Survivable,
                    _ => self.options.error_policy.classify(
                        parsed.code.as_deref(),
                        parsed.param.as_deref(),
                        &parsed.message,
                    ),
                };
                let command = command.map(|(command, _)| command);
                let error = LiveError::Provider {
                    code: parsed.code,
                    message: parsed.message,
                    param: parsed.param,
                    class,
                };
                if class == ErrorClass::EndsSession {
                    self.replies
                        .close(CallClosed::Session(error.clone()), out)?;
                }
                self.pending_language_updates.report(command, error, out)?;
                if class != ErrorClass::EndsSession {
                    // What waited for the response that was refused waits no more.
                    self.answer(out)?;
                }
            }
            _ => mirror = true,
        }
        if mirror && self.options.raw_events {
            out.emit(LiveEvent::Raw(RawFrame {
                kind: event.kind.into_owned(),
                body: frame,
            }))?;
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Cut `reply` where playback stopped, or without a position where the app
    /// gives none.
    fn cut(
        &mut self,
        reply: u64,
        played: Option<Duration>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), Stop> {
        if W::AUDIO == AudioRoute::Elsewhere {
            let why = "a sideband cuts nothing: cuts are the call's";
            return Err(LiveError::Unsupported(why).into());
        }
        let playing = self.playing.as_ref().filter(|playing| playing.0 == reply);
        // The provider generates a reply until its `response.done`.
        let generating =
            self.replies.open() == Some(reply) && playing.is_none_or(|playing| playing.1.is_none());
        let (playing, in_events) = (playing.is_some(), W::AUDIO == AudioRoute::Events);
        // The provider says where a track's cut is: this side's guess rules out no part.
        let known = played.filter(|_| in_events);
        let Some(unheard) = self
            .replies
            .cut(reply, known.unwrap_or(Duration::MAX), out)?
        else {
            return Ok(());
        };
        // A reply the provider is cancelling itself takes no cancel.
        if generating && !self.interrupting {
            // By its id: one that began meanwhile is not the one to cancel.
            let of = self.dialect == RealtimeDialect::OpenAi;
            let response_id = self.generating.as_deref().filter(|id| of && !id.is_empty());
            send(out, ResponseCancel { response_id })?;
        }
        // The provider paces a track itself: it drops what it has
        // not sent of the reply it plays, and no other reply's.
        if playing {
            send(out, signal("output_audio_buffer.clear"))?;
        } else if known.is_none() || unheard.is_empty() {
            out.emit(LiveEvent::NotTruncated { reply })?;
        } else if self.dialect == RealtimeDialect::OpenAi && self.replies.is_cut(reply) {
            // OpenAI writes the whole transcript back when the reply ends, so an
            // earlier truncation takes only the audio and the model still knows
            // what nobody heard.
            self.truncations.insert(reply, unheard);
        } else {
            for unheard in unheard {
                truncate(unheard, out)?;
            }
        }
        Ok(())
    }

    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput<RealtimeControl>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), Stop> {
        use LiveControl::{Close, Cut, Native, Text, ToolResult};
        use LiveInput::{Control, Media};
        match input {
            Media(LiveMedia::Track(data)) => {
                // A frame is of the reply the provider said it plays: one handed over
                // outside any reply, or before the session is ready, is held back.
                let playing = self.playing.as_ref().filter(|_| self.ready);
                let reply = playing.map(|playing| playing.0);
                if let Some(chunk) = self.replies.audio(reply, None, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            Media(LiveMedia::Audio(samples)) => {
                let append = encode_audio_frame(
                    r#"{"audio":""#,
                    &samples,
                    r#"","type":"input_audio_buffer.append"}"#,
                );
                send_mic_frame(out, now, append)?;
            }
            // The provider tells nothing of the person's speech where it detects no turns.
            Media(LiveMedia::Activity(mark)) if self.manual => match mark {
                Activity::Started => self.floor.speaks(now),
                Activity::Ended | Activity::EndedAt(_) => self.floor.stopped(now),
                Activity::Stopped => {
                    self.floor.clear();
                    self.answer(out)?;
                }
                Activity::Lagging { .. } => {}
            },
            Media(LiveMedia::Activity(_)) => {}
            // The provider ends the turn itself unless turns are manual.
            Media(LiveMedia::EndOfSpeech) if !self.manual => {}
            Media(LiveMedia::EndOfSpeech) => {
                // After the appends before it, where they share a wire with it.
                let lane = match W::AUDIO {
                    AudioRoute::Events => LiveLane::Audio,
                    AudioRoute::Track | AudioRoute::Elsewhere => LiveLane::Control,
                };
                out.send(lane, r#"{"type":"input_audio_buffer.commit"}"#.to_owned())?;
                out.send(lane, r#"{"type":"response.create"}"#.to_owned())?;
                self.asked = true;
                self.floor.stopped(now);
            }
            Control(command, Text(said)) => {
                let event_id = self.item_id(command, now, None)?;
                self.written.push((event_id, said));
                self.answer(out)?;
            }
            Control(_, Cut { reply, played }) => self.cut(reply, Some(played), out)?,
            Control(_, Native(RealtimeControl::Cancel { reply })) => self.cut(reply, None, out)?,
            Control(
                command,
                ToolResult {
                    reply,
                    call,
                    output,
                },
            ) => {
                self.replies.name(reply, &call)?;
                self.result(Some(command), now, (&call, &output), out)?;
                // One reply is asked for to all of them.
                self.owes |= !self.replies.has_waiting_calls(reply);
                self.answer(out)?;
            }
            Control(command, Native(RealtimeControl::Tell(tells))) => {
                for (reply, call) in tells.iter().filter_map(|tell| tell.call.as_ref()) {
                    self.replies.name(*reply, call)?;
                }
                let mut command = Some(command);
                for tell in tells {
                    match tell.call {
                        Some((_, call)) => {
                            self.result(command.take(), now, (&call, &tell.text), out)?;
                            self.owes = true;
                        }
                        None => self.written.push((None, tell.text)),
                    }
                }
                self.answer(out)?;
            }
            Control(command, Native(RealtimeControl::Append(item))) => {
                if self.dialect != RealtimeDialect::OpenAi {
                    return Err(LiveError::Unsupported(
                        "conversation history requires OpenAI Realtime",
                    )
                    .into());
                }
                // An echoed historical output must not withdraw an outstanding call.
                if let ConversationItem::FunctionCall { call_id, .. }
                | ConversationItem::FunctionCallOutput { call_id, .. } = &item
                    && self.replies.made(call_id)
                {
                    return Err(LiveError::Unsupported("history reuses a live call id").into());
                }
                let result_of = match &item {
                    ConversationItem::FunctionCallOutput { call_id, .. } => Some(call_id.clone()),
                    _ => None,
                };
                let event_id = self.item_id(command, now, result_of)?;
                let event_id = event_id.as_deref();
                send(out, ConversationCreate { event_id, item })?;
            }
            Control(command, Native(RealtimeControl::SetLanguage(tag))) => {
                let model = self.transcription_model.as_deref().ok_or(LiveError::Unsupported(
                    "Realtime session cannot change transcription language when input transcription is disabled",
                ))?;
                let (wire_id, register) = self.pending_language_updates.prepare(
                    &mut self.ids,
                    command,
                    now,
                    self.options.receipt_deadline,
                )?;
                let transcription = transcription_json(self.dialect, model, &tag);
                let audio = object! {"input": object! {"transcription": transcription}};
                let session = match self.dialect {
                    RealtimeDialect::OpenAi => object! {"type": "realtime", "audio": audio},
                    RealtimeDialect::Xai => object! {"audio": audio},
                };
                let update = object! {
                    "type": "session.update", "event_id": wire_id, "session": session,
                };
                let frame =
                    out.send_main_tracked(update.to_string())?
                        .ok_or(LiveError::Unsupported(
                            "no more control frames can be tracked",
                        ))?;
                register((tag, frame));
            }
            Control(_, Close) => self.replies.local_close(out)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
