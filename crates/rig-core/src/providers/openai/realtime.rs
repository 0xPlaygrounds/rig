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

use std::collections::VecDeque;
use std::convert::Infallible;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};

use super::{OpenAIConfig, encode_audio_format};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{MultipartForm, NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Answer, AudioFormat, AudioRoute, CallClosed, CommandId, CommandIds, CutSupport, ErrorClass,
    LanguageTag, LiveCapabilities, LiveChannel, LiveControl, LiveError, LiveEvent, LiveExtension,
    LiveInput, LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSideband,
    LiveSocket, LiveWire, Offer, OptObj, OptStr, OptU64, RawFrame, Receipt, Receipts, Replies,
    ReplyEndReason, ReplyStatus, SetupError, Voice, VoiceId, admitted, closed, decode,
    encode_audio_frame, extra_overrides, merged, parse_object, send, send_mic_frame, text,
    validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::session::{Input, Machine, MainHandoff, Turn, Tx};

/// OpenAI Realtime–specific control commands sent via
/// [`LinkSession::native`](crate::session::LinkSession::native) or
/// [`LiveControl::Native`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RealtimeControl {
    /// Update the input audio transcription language in place via
    /// `session.update`. A matching language echo can acknowledge the
    /// command only after the link takes its frame. Stepping with a bare
    /// [`Tx`] queues frames but does not hand them to a link.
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

/// Remember a new id, or report a repeat without refreshing its place.
fn repeated(recent: &mut VecDeque<String>, id: &str) -> bool {
    const KEPT: usize = 64;
    if recent.iter().any(|seen| seen == id) {
        return true;
    }
    if recent.len() == KEPT {
        recent.pop_front();
    }
    recent.push_back(id.to_owned());
    false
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
/// own: [`Voice::input_format`] and [`Voice::output_format`] say which it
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
    ready: bool,
    /// Input transcription model when input transcription is enabled (`None`
    /// disables in-place `SetLanguage`).
    transcription_model: Option<String>,
    /// Pending in-place `SetLanguage` commands waiting on a matching
    /// `session.updated` (bounded and deadline-tracked via [`Receipts`]).
    pending_language_updates: Receipts<(LanguageTag, MainHandoff)>,
    /// Server event ids, including the update that made the session ready.
    updates: VecDeque<String>,
    /// The provider cancels a reply the person speaks over, by the setup as sent.
    interrupts: bool,
    replies: Replies,
    /// The provider heard the person over the reply in progress, and cancels it itself.
    interrupting: bool,
    /// The items of the latest speech starts, oldest first.
    starts: VecDeque<String>,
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
            updates: VecDeque::new(),
            interrupts: false,
            replies: Replies::new(format),
            interrupting: false,
            starts: VecDeque::new(),
            playing: None,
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
        let tools: Vec<_> = setup
            .tools
            .iter()
            .map(|tool| {
                json!({"type": "function", "name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
            })
            .collect();
        // A sideband changes only what its setup holds: the call keeps the rest.
        if W::AUDIO == AudioRoute::Elsewhere {
            let instructions = (!setup.instructions.is_empty())
                .then(|| json!({"instructions": setup.instructions}));
            let tools = (!tools.is_empty()).then(|| json!({"tools": tools}));
            let voice = voice_name.map(|voice| json!({"audio": {"output": {"voice": voice}}}));
            let session = merged(json!({"type": "realtime"}), instructions);
            return merged(merged(merged(session, tools), voice), setup.extra);
        }
        let detection = match self.manual {
            true => Value::Null,
            false => json!({"type": "server_vad"}),
        };
        let formats = (W::AUDIO == AudioRoute::Events).then(|| {
            json!({
                "input": {"format": encode_audio_format(self.input_format)},
                "output": {"format": encode_audio_format(self.replies.format)},
            })
        });
        let transcription = |model: &str| match &setup.input_language {
            Some(tag) => transcription_json(self.dialect, model, tag),
            None => json!({"model": model}),
        };
        let session = match self.dialect {
            RealtimeDialect::Xai => {
                let voice = voice_name.map(|voice| json!({"voice": voice}));
                let audio = formats.map(|formats| json!({"audio": formats}));
                let language = setup
                    .input_language
                    .as_ref()
                    .map(|_| json!({"audio": {"input": {"transcription": transcription("")}}}));
                let base = json!({
                    "instructions": setup.instructions,
                    "turn_detection": detection,
                    "tools": tools,
                });
                merged(merged(merged(base, voice), audio), language)
            }
            RealtimeDialect::OpenAi => {
                let voice = voice_name.map(|voice| json!({"output": {"voice": voice}}));
                let audio = json!({
                    "input": {
                        "turn_detection": detection,
                        "transcription": transcription("gpt-4o-mini-transcribe"),
                    },
                    "output": {},
                });
                let audio = merged(merged(audio, formats), voice);
                let base = json!({
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "instructions": setup.instructions,
                    "audio": audio,
                    "tools": tools,
                });
                // A call's offer names the model: a socket's dial does.
                let model = (W::AUDIO == AudioRoute::Track).then(|| json!({"model": setup.model}));
                merged(base, model)
            }
        };
        merged(session, setup.extra)
    }

    fn turn_detection_pointer(&self) -> &'static str {
        match self.dialect {
            RealtimeDialect::OpenAi => "/audio/input/turn_detection",
            RealtimeDialect::Xai => "/turn_detection",
        }
    }

    /// Read from `session`, the setup as it is sent, who ends the turns
    /// and whether the provider cancels a reply the person speaks over.
    fn detects(&mut self, session: &Value) {
        let detection = session.pointer(self.turn_detection_pointer());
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
        if session.pointer(self.turn_detection_pointer()).is_some() {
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
        let event_id = event_id.filter(|id| !id.is_empty());
        if event_id.is_some_and(|id| repeated(&mut self.updates, id)) {
            return Ok(());
        }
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
            let pending = &mut self.pending_language_updates;
            if let Some(lang) = returned_lang
                && let Some((command, _)) = pending.take_first_matching(|(tag, frame)| {
                    out.handed_over(*frame) && tag.as_str().eq_ignore_ascii_case(lang)
                })
            {
                out.emit(LiveEvent::Accepted {
                    command,
                    receipt: Receipt {
                        event_id: event_id.map(str::to_owned),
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
        // A track's codec and a sideband's call are set up elsewhere: only a socket's echo is read.
        let echo = |pointer: &str| {
            let echoed = parsed.as_ref().and_then(|s| s.pointer(pointer));
            echoed
                .filter(|_| W::AUDIO == AudioRoute::Events)
                .and_then(decode_audio_format)
        };
        let (input, output) = (echo("/audio/input/format"), echo("/audio/output/format"));
        if let Some(format) = input {
            self.input_format = format;
        }
        if let Some(format) = output {
            self.replies.format = format;
        }
        out.emit(LiveEvent::Ready {
            session,
            model,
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
        let why = if status == ReplyStatus::Cut {
            ReplyEndReason::Cut
        } else {
            ReplyEndReason::Provider
        };
        if let Some(ended) = self.replies.end(reply, status, why) {
            if retire {
                self.replies.retire(reply, CallClosed::ReplyEnded, out)?;
            }
            out.emit(ended)?;
        }
        self.answer(out)
    }

    /// Send the results that may go: those of calls whose reply ended. The
    /// reply is asked to go on once none of that reply's calls is left.
    fn answer(&mut self, out: &mut Tx<W, LiveEvent>) -> Result<(), ProviderError> {
        while let Some(due) = self.replies.due() {
            send(
                out,
                json!({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": due.call,
                        "output": due.output,
                    }
                }),
            )?;
            let last = due.last;
            self.replies.queued(&due.call, out)?;
            if last {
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
            AudioRoute::Events => {
                let formats = self.dialect.formats().to_vec();
                (CutSupport::Provider, formats.clone(), formats)
            }
            // A track's audio is decoded to the format the app chose.
            AudioRoute::Track => (
                CutSupport::Provider,
                vec![self.input_format],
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
            ("input_format", input_format),
            ("output_format", output_format),
        ] {
            if !dialect.formats().contains(&format) {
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
        if let Some(extra) = setup.extra.as_ref().and_then(Value::as_object)
            && (extra_overrides(extra, &["audio", "input", "format"])
                || extra_overrides(extra, &["audio", "output", "format"]))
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
    let extra = validate_extra_object(&setup.extra, "extra")?;
    // Typed and raw transcription language would race in one merged setup.
    if setup.input_language.is_some()
        && let Some(extra) = extra
    {
        for leaf in ["language", "language_hint"] {
            if extra_overrides(extra, &["audio", "input", "transcription", leaf]) {
                return Err(SetupError::new(
                    "extra",
                    "audio.input.transcription",
                    "extra cannot set or replace the transcription language LiveSetup::input_language sets",
                ));
            }
        }
    }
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
        let turn = self.advance(now, input, out);
        if turn.is_err() {
            self.replies.close_calls(CallClosed::MachineFailed, out)?;
        }
        turn
    }

    fn transport_failed(&mut self, out: &mut Tx<W, LiveEvent>) {
        let _ = self.replies.close_calls(CallClosed::MachineFailed, out);
    }

    fn deadline(&self) -> Option<Duration> {
        self.pending_language_updates.next_deadline()
    }
}

impl<W: LiveWire> Realtime<W> {
    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput<RealtimeControl>, W>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => {
                let close_err = LiveError::from_close(close.as_ref());
                self.replies
                    .close_calls(CallClosed::Session(close_err), out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                let fail_err = LiveError::Closed {
                    code: 1006,
                    reason: "link failed".to_owned(),
                };
                self.replies
                    .close_calls(CallClosed::Session(fail_err), out)?;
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
        // The item an event names, where it names one.
        let item = event.item_id.as_option().filter(|item| !item.is_empty());
        // The part of a reply's audio an event names. No index is the first.
        let part = (
            event.item_id.as_str(),
            event.content_index.0.unwrap_or_default(),
        );
        match event.kind.as_str() {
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
                let item = item.map(str::to_owned);
                out.emit(LiveEvent::PersonStarted { item })?;
            }
            "input_audio_buffer.speech_stopped" => out.emit(LiveEvent::PersonStopped)?,
            kind @ ("conversation.item.input_audio_transcription.delta"
            | "conversation.item.input_audio_transcription.completed") => {
                let done = kind.ends_with(".completed");
                let text = if done {
                    &event.transcript
                } else {
                    &event.delta
                };
                if let Some(text) = text.as_option() {
                    out.emit(LiveEvent::Heard {
                        item: item.map(str::to_owned),
                        content_index: event.content_index.0,
                        text: text.to_owned(),
                        done,
                    })?;
                }
                if !done {
                    self.mirror(event.kind.as_str(), &frame, out)?;
                }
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
                // Its format may change at Ready: audio before it is not taken.
                if !self.ready {
                    return Ok(ControlFlow::Continue(()));
                }
                let data = decode(event.delta.as_str())?;
                // Audio names its own reply: a late chunk is not the next
                // reply's, and audio that names none is held back.
                let reply = reply(&self.replies);
                if let Some(chunk) = self.replies.audio(reply, Some(part), data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
            kind @ ("response.output_audio_transcript.delta"
            | "response.audio_transcript.delta"
            | "response.output_audio_transcript.done"
            | "response.audio_transcript.done") => {
                let done = kind.ends_with(".done");
                // A piece is of a reply in progress; the whole text may correct one that ended.
                let (reply, text) = match done {
                    false => (self.replies.saying(response_id), &event.delta),
                    true => (self.replies.of(response_id), &event.transcript),
                };
                if let (Some(reply), Some(text)) = (reply, text.as_option()) {
                    out.emit(LiveEvent::Said {
                        reply,
                        item: item.map(str::to_owned),
                        content_index: event.content_index.0,
                        text: text.to_owned(),
                        done,
                    })?;
                }
                if done {
                    self.mirror(event.kind.as_str(), &frame, out)?;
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
                    self.replies.cut_calls(reply, out)?;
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
                let command = parsed
                    .client_event_id
                    .as_deref()
                    .or(parsed.event_id.as_deref())
                    .and_then(|wire| self.ids.parse_wire_id(wire))
                    .filter(|cmd| {
                        self.pending_language_updates
                            .take_if(*cmd, |(_, frame)| out.handed_over(*frame))
                            .is_some()
                    });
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
                    self.replies
                        .close_calls(CallClosed::Session(error.clone()), out)?;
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

    /// Tell a typed frame also as [`LiveEvent::Raw`] when raw events are on,
    /// so an observer of raw frames keeps it.
    fn mirror(
        &self,
        kind: &str,
        frame: &str,
        out: &mut Tx<W, LiveEvent>,
    ) -> Result<(), ProviderError> {
        if self.options.raw_events {
            out.emit(LiveEvent::Raw(RawFrame {
                kind: kind.to_owned(),
                body: frame.to_owned(),
            }))?;
        }
        Ok(())
    }

    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput<RealtimeControl>,
        out: &mut Tx<W, LiveEvent>,
    ) -> Turn {
        if !admitted(W::AUDIO, self.ready, &input, out)? {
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
                send(
                    out,
                    json!({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": said}],
                        }
                    }),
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
                self.replies.cut_calls(reply, out)?;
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
                    send(
                        out,
                        json!({
                            "type": "conversation.item.truncate",
                            "item_id": item,
                            "content_index": index,
                            "audio_end_ms": end,
                        }),
                    )?;
                }
            }
            LiveInput::Control(
                command,
                LiveControl::ToolResult {
                    reply,
                    call,
                    output,
                },
            ) => match self.replies.answer(reply, &call, output) {
                Ok(()) => self.answer(out)?,
                Err(error) => out.emit(LiveEvent::Refused { command, error })?,
            },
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
                let pending = &mut self.pending_language_updates;
                let deadline = self.options.receipt_deadline;
                if let Err(error) = pending.check_register(command, deadline) {
                    out.emit(LiveEvent::Refused { command, error })?;
                    return Ok(ControlFlow::Continue(()));
                }
                let wire_id = self.ids.wire_id(command);
                let transcription = transcription_json(self.dialect, model, &tag);
                let audio = json!({"audio": {"input": {"transcription": transcription}}});
                let session = match self.dialect {
                    RealtimeDialect::OpenAi => merged(json!({"type": "realtime"}), Some(audio)),
                    RealtimeDialect::Xai => audio,
                };
                let update = json!({
                    "type": "session.update",
                    "event_id": wire_id,
                    "session": session,
                });
                let Some(frame) = out.send_main_tracked(update.to_string())? else {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: LiveError::Unsupported("no more control frames can be tracked"),
                    })?;
                    return Ok(ControlFlow::Continue(()));
                };
                // Nothing can change the preflighted table during the enqueue.
                pending
                    .register_with(command, now, deadline, (tag, frame))
                    .map_err(|error| ProviderError::Response(error.to_string()))?;
            }
            LiveInput::Control(_, LiveControl::Close) => {
                self.replies.close_calls(CallClosed::LocalClose, out)?;
                out.close(None);
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
