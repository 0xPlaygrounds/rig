//! The vocabulary of a live voice session: what an app asks ([`LiveInput`],
//! split into high-frequency [`LiveMedia`] and [`LiveControl`] with a
//! [`CommandId`]) and is told ([`LiveEvent`]), audio as chunks placed in the
//! reply they belong to, and the setup every provider's machine reads. A
//! provider's machine on a wire that carries audio in its events is a [`Voice`]:
//! an app written against these types runs on any of them. This module names no
//! provider.
//!
//! A machine is a pure [`Machine`]: a [`LinkSession`]
//! runs it on a link. A [`LiveWire`] says where the audio travels:
//! [`LiveSocket`] is one WebSocket with audio inside the events,
//! [`LiveChannel`] a channel of events beside media tracks, and
//! [`LiveSideband`] a second socket attached to a session whose audio is on
//! another connection. On a channel the app reads the track itself and
//! hands each decoded frame to the machine as [`LiveMedia::Track`]. A
//! track names no reply, so a machine places a frame by a rule of its own,
//! which its documentation states: by what the events said before the
//! frame was handed over, or by the frame's sound. A frame it places in no
//! reply is held back. Nothing orders the events and the track: a frame
//! still on its way when the next reply begins may be placed in that one,
//! so stop the lane the track is read on when a reply is cut.
//!
//! A request made before [`LiveEvent::Ready`] is refused with
//! [`LiveError::NotReady`], so that the setup is the first frame a machine
//! sends. Two are not refused then: [`LiveControl::Close`] is carried out,
//! on the link, and on a wire whose audio is on a track a
//! [`LiveMedia::Track`] frame is taken and placed in no reply. On any
//! other wire that frame is refused like the rest.
//!
//! ```
//! use rig_core::live::{AudioFormat, LiveControl};
//!
//! let format = AudioFormat::PCM_24K;
//! let played = format.duration(4_800);
//! assert_eq!(played.as_millis(), 100);
//! let cut: LiveControl = LiveControl::Cut { reply: 1, played };
//! # drop(cut);
//! ```

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde::Serialize;
use serde_json::Value;

use crate::completion::ToolDefinition;
use crate::driver::Transport;
use crate::error::ProviderError;
use crate::http_client::{self, HttpClientExt, MultipartForm, NoBody, Request, RequestBody};
use crate::link::{Close, Lane, Ordered, Protocol};
use crate::session::{LinkSession, Machine, Tx};

/// The lanes of a live session. Frames of one lane keep their order. A
/// frame of [`Control`](Self::Control) that is ready goes before queued
/// microphone audio, but not before what the link already took.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LiveLane {
    /// Setup, cuts, tool results, text.
    Control,
    /// The microphone, and a request that must follow it in order, which
    /// waits behind it.
    Audio,
}

impl Lane for LiveLane {
    const MAIN: Self = Self::Control;
}

/// Where a wire's audio travels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioRoute {
    /// Inside the events.
    Events,
    /// On media tracks beside the events: the app reads and writes them.
    Track,
    /// On another connection: this wire observes and steers.
    Elsewhere,
}

/// A wire that carries a live provider's JSON events as text.
pub trait LiveWire: Protocol<Up = String, Down = String, Lane = LiveLane, Mode = Ordered> {
    /// Where the audio of a session on this wire travels.
    const AUDIO: AudioRoute;
}

/// The events on a channel that has media tracks beside it, such as the
/// data channel of a peer connection. It has no dial: its opening is the
/// connection's.
pub struct LiveChannel;

/// A socket attached to a session that another connection carries. Its
/// dial is the handshake request.
pub struct LiveSideband;

impl Protocol for LiveChannel {
    type Dial = std::convert::Infallible;
    type Up = String;
    type Down = String;
    type Lane = LiveLane;
    type Mode = Ordered;

    fn size(frame: &String) -> usize {
        frame.len()
    }
}

impl Protocol for LiveSideband {
    type Dial = Request<NoBody>;
    type Up = String;
    type Down = String;
    type Lane = LiveLane;
    type Mode = Ordered;

    fn size(frame: &String) -> usize {
        frame.len()
    }
}

impl LiveWire for LiveChannel {
    const AUDIO: AudioRoute = AudioRoute::Track;
}

impl LiveWire for LiveSideband {
    const AUDIO: AudioRoute = AudioRoute::Elsewhere;
}

/// The answer to a session description offered to a provider. Its `Debug`
/// shows the id and not the description, which holds credentials.
#[derive(Clone)]
pub struct Answer {
    /// The SDP answer.
    pub sdp: String,
    /// The id the answering side gave the connection, if it gave one.
    pub id: Option<String>,
}

impl std::fmt::Debug for Answer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let answer = &mut f.debug_struct("Answer");
        answer.field("id", &self.id).finish_non_exhaustive()
    }
}

/// A session description offered to a provider, as the request that
/// carries it: a provider's configuration builds one, and [`Offer::post`]
/// sends it.
pub struct Offer {
    request: Request<RequestBody>,
    read: fn(&http::HeaderMap, &[u8]) -> Result<Answer, ProviderError>,
}

impl Offer {
    /// An offer posted as a multipart form.
    pub(crate) fn form(
        request: Request<MultipartForm>,
        read: fn(&http::HeaderMap, &[u8]) -> Result<Answer, ProviderError>,
    ) -> Self {
        let request = request.map(RequestBody::Multipart);
        Self { request, read }
    }

    /// An offer posted as a JSON body.
    pub(crate) fn json(
        request: Request<Bytes>,
        read: fn(&http::HeaderMap, &[u8]) -> Result<Answer, ProviderError>,
    ) -> Self {
        let request = request.map(RequestBody::Bytes);
        Self { request, read }
    }

    /// Post the offer through `http` and read the answer.
    ///
    /// # Errors
    ///
    /// The provider's refusal, with its status and body, the transport's
    /// error, or a reply that holds no answer.
    pub async fn post<H: HttpClientExt>(self, http: &H) -> Result<Answer, ProviderError> {
        let sent = async {
            let response = http_client::reject_non_success(http.send(self.request).await?).await?;
            let (reply, body) = response.into_parts();
            Ok::<_, http_client::Error>((reply, body.read_all().await?))
        };
        let (reply, body) = sent.await.map_err(ProviderError::from_transport_error)?;
        let answer = (self.read)(&reply.headers, &body)?;
        let blank = "an offer's reply holds no answer";
        if answer.sdp.trim().is_empty() {
            return Err(ProviderError::Response(blank.into()));
        }
        Ok(answer)
    }
}

/// Opaque HTTP request body whose [`std::fmt::Debug`] never prints its bytes.
///
/// Used by live control-plane builders whose JSON payloads can carry SIP
/// credentials or session instructions so formatting the surrounding
/// [`http::Request`] cannot leak secrets into logs.
#[derive(Clone, Eq, PartialEq)]
pub struct RedactedBytes(Bytes);

impl RedactedBytes {
    /// Wrap raw body bytes with redacted `Debug` formatting.
    #[must_use]
    pub fn new(bytes: Bytes) -> Self {
        Self(bytes)
    }

    /// Borrow the underlying bytes explicitly (for transport handoff or tests).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Consume the wrapper and recover the underlying [`Bytes`].
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.0
    }

    /// Byte length of the wrapped payload.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the wrapped payload is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Debug for RedactedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<redacted {} bytes>", self.0.len())
    }
}

/// Scrubbed HTTP error classification for live HTTP control-plane operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveApiErrorClass {
    /// HTTP 401 or 403.
    Auth,
    /// HTTP 404.
    NotFound,
    /// HTTP 409.
    Conflict,
    /// HTTP 429.
    RateLimit,
    /// Other 4xx status.
    InvalidRequest,
    /// 5xx server failure.
    Server,
    /// Non-2xx status outside 4xx/5xx.
    Other,
}

impl LiveApiErrorClass {
    /// Classify an HTTP status code into a scrubbed [`LiveApiErrorClass`].
    #[must_use]
    pub const fn from_status(status: http::StatusCode) -> Self {
        match status.as_u16() {
            401 | 403 => Self::Auth,
            404 => Self::NotFound,
            409 => Self::Conflict,
            429 => Self::RateLimit,
            400..=499 => Self::InvalidRequest,
            500..=599 => Self::Server,
            _ => Self::Other,
        }
    }
}

/// Scrubbed error returned by single-attempt live HTTP control-plane calls and
/// response decoders.
///
/// Neither [`std::fmt::Display`] nor [`std::fmt::Debug`] ever includes raw
/// HTTP response body text or credentials.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum LiveApiError {
    /// Provider rejected the request with a non-2xx HTTP status.
    Http {
        /// HTTP status code returned by the provider.
        status: http::StatusCode,
    },
    /// Response body failed JSON or schema decoding.
    Decode {
        /// Short static decode failure category (never includes payload text).
        category: &'static str,
    },
    /// Transport-level failure before a valid HTTP reply was received.
    Transport {
        /// Whether the transport marked the error retryable.
        retryable: bool,
    },
}

impl LiveApiError {
    /// Construct a scrubbed HTTP refusal error from `status`.
    #[must_use]
    pub const fn from_status(status: http::StatusCode) -> Self {
        Self::Http { status }
    }

    /// Scrubbed HTTP error class when this is [`Self::Http`].
    #[must_use]
    pub const fn class(&self) -> Option<LiveApiErrorClass> {
        match self {
            Self::Http { status } => Some(LiveApiErrorClass::from_status(*status)),
            Self::Decode { .. } | Self::Transport { .. } => None,
        }
    }
}

impl std::fmt::Debug for LiveApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http { status } => f
                .debug_struct("LiveApiError::Http")
                .field("status", &status.as_u16())
                .field("class", &LiveApiErrorClass::from_status(*status))
                .finish(),
            Self::Decode { category } => f
                .debug_struct("LiveApiError::Decode")
                .field("category", category)
                .finish(),
            Self::Transport { retryable } => f
                .debug_struct("LiveApiError::Transport")
                .field("retryable", retryable)
                .finish(),
        }
    }
}

impl std::fmt::Display for LiveApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http { status } => {
                write!(
                    f,
                    "live API refused request with HTTP {} ({:?})",
                    status.as_u16(),
                    LiveApiErrorClass::from_status(*status),
                )
            }
            Self::Decode { category } => write!(f, "live API response decode failed: {category}"),
            Self::Transport { retryable } => {
                write!(f, "live API transport failed (retryable={retryable})")
            }
        }
    }
}

impl std::error::Error for LiveApiError {}

fn map_live_http_error(err: http_client::Error) -> LiveApiError {
    match err.non_success_status() {
        Some(status) => LiveApiError::from_status(status),
        None => LiveApiError::Transport {
            retryable: err.is_transient(),
        },
    }
}

/// Send one `Request<RedactedBytes>` at most once through `http` without
/// following redirects or retrying, returning its raw HTTP status and body.
///
/// Control-plane operations (such as SIP call creation or transfer) are not
/// safe to retry or redirect automatically, so this helper enforces
/// [`http_client::NoRedirects`] on the outgoing request, executes one attempt,
/// and scrubs any transport-level error body into [`LiveApiError`].
pub async fn send_bytes_once<H: HttpClientExt>(
    http: &H,
    request: Request<RedactedBytes>,
) -> Result<(http::StatusCode, Bytes), LiveApiError> {
    execute_once(http, request.map(|b| RequestBody::Bytes(b.into_bytes()))).await
}

/// Send one `Request<NoBody>` at most once through `http` without following
/// redirects or retrying, returning its raw HTTP status and body.
pub async fn send_empty_once<H: HttpClientExt>(
    http: &H,
    request: Request<NoBody>,
) -> Result<(http::StatusCode, Bytes), LiveApiError> {
    execute_once(http, request.map(|NoBody| RequestBody::Bytes(Bytes::new()))).await
}

async fn execute_once<H: HttpClientExt>(
    http: &H,
    mut request: Request<RequestBody>,
) -> Result<(http::StatusCode, Bytes), LiveApiError> {
    request.extensions_mut().insert(http_client::NoRedirects);
    let response = http.send(request).await.map_err(map_live_http_error)?;
    let (parts, body) = response.into_parts();
    let bytes = body.read_all().await.map_err(map_live_http_error)?;
    Ok((parts.status, bytes))
}

/// The events on one WebSocket, with audio inside them. Its dial is the
/// handshake request.
pub struct LiveSocket;

impl Protocol for LiveSocket {
    type Dial = Request<NoBody>;
    type Up = String;
    type Down = String;
    type Lane = LiveLane;
    type Mode = Ordered;

    fn size(frame: &String) -> usize {
        frame.len()
    }
}

impl LiveWire for LiveSocket {
    const AUDIO: AudioRoute = AudioRoute::Events;
}

/// One chunk of a reply's audio.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioChunk {
    /// The reply it belongs to.
    pub reply: u64,
    /// Where it starts in that reply's audio.
    pub at: Duration,
    /// Its format.
    pub format: AudioFormat,
    /// The samples.
    pub data: Bytes,
}

/// What a session is set up with. Each machine puts each field where its
/// provider reads it.
#[derive(Clone, Debug, Default)]
pub struct LiveSetup {
    /// The model, where the setup names it. A provider whose dial names
    /// the model does not read this.
    pub model: String,
    /// The instructions.
    pub instructions: String,
    /// The voice, or the provider's default.
    pub voice: Option<VoiceId>,
    /// The language the provider transcribes the person's speech in, or its
    /// own choice. It names no language of the replies. A machine that
    /// cannot set it at startup refuses `Some` with [`SetupError`]; one that
    /// can rejects extra fields that set or replace the same setting.
    pub input_language: Option<LanguageTag>,
    /// The tools the model may call. A provider that takes no tool list is
    /// told only that there are tools, and its call names none.
    pub tools: Vec<ToolDefinition>,
    /// Retained conversation the session starts with, asking for no reply.
    pub history: Vec<HistoryItem>,
    /// A JSON object of provider fields merged over the setup the machine
    /// builds, such as a setting this type has no field for.
    pub extra: Option<Value>,
}

/// High-frequency media input handed to a live session without a [`CommandId`].
#[derive(Clone, Debug, PartialEq)]
pub enum LiveMedia {
    /// Microphone samples in the machine's configured input [`AudioFormat`].
    Audio(Bytes),
    /// A frame read from the wire's media track, decoded to the format the
    /// machine was built with. The machine places it in a reply by its own
    /// rule, or holds it back. Only a wire whose audio is on a track takes it.
    Track(Bytes),
    /// Caller speech activity mark from a [`SpeechDetector`] or application.
    Activity(Activity),
    /// The microphone's audio ended for now. A machine whose provider
    /// decides the turns alone sends nothing for it.
    EndOfSpeech,
}

/// Control command sent to a live session and correlated by [`CommandId`].
///
/// Provider-specific controls live in `C` via [`LiveControl::Native`], so
/// providers without native controls use `C = Infallible` and cannot even be
/// sent unsupported provider-only commands at compile time.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveControl<C = Infallible> {
    /// Text from the person. A provider that takes none answers it with
    /// [`LiveEvent::Error`] or [`LiveEvent::Refused`]. It interrupts a reply on some
    /// providers, and on OpenAI Realtime is told and answered after it: to have it
    /// answered now, [`Self::Cut`] that reply first.
    Text(String),
    /// Stop the reply: no more of its audio is emitted and no new tool call
    /// of it is announced. Each machine states which cuts and ends retire
    /// a reply's calls. A cut after the reply's end changes none of its calls:
    /// one that end left waiting still waits, and one it retired takes no result.
    /// A transcript that comes for it before its end is still told. Where the
    /// audio is in the events and the provider keeps what was said, that is
    /// cut at `played`, or at the end of the audio that came if that is
    /// sooner. Where the audio is on a track `played` is not sent: a
    /// provider that paces the track cuts its own record. A second cut of a
    /// reply does nothing.
    Cut {
        /// The reply.
        reply: u64,
        /// How much of its audio the person heard.
        played: Duration,
    },
    /// The result of a tool call that waits for one. The machine sends it
    /// when the provider can take it: at once, or once the reply that made
    /// the call has ended.
    ToolResult {
        /// The reply from the original [`LiveEvent::ToolCall`], even after it ends.
        reply: u64,
        /// The call id from that same event.
        call: String,
        /// The result.
        output: String,
    },
    /// Provider-specific control command.
    Native(C),
    /// End the session in order.
    Close,
}

/// What an app asks of a live session: either unnumbered media or a
/// [`CommandId`]-tagged control command.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveInput<C = Infallible> {
    /// High-frequency microphone, track, or turn-end media input.
    Media(LiveMedia),
    /// Control command correlated by [`CommandId`].
    Control(CommandId, LiveControl<C>),
}

impl<C> From<LiveMedia> for LiveInput<C> {
    fn from(media: LiveMedia) -> Self {
        Self::Media(media)
    }
}

/// How a reply ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplyStatus {
    /// It ended and was not cut before that. Where the provider marks no
    /// end, the machine takes its silence for one.
    Completed,
    /// It was cut before its end: by a [`LiveControl::Cut`], or by the
    /// provider, as when the person spoke, or by the end of the session.
    Cut,
    /// Any other end, in the provider's word.
    Other(String),
}

/// What an app is told by a live session.
///
/// Provider-specific events arrive in [`LiveEvent::Native`]. Generic consumers
/// handling multiple providers can drop provider-specific payloads with
/// [`LiveEvent::into_common`].
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEvent<E = Infallible> {
    /// The session is set up: audio and requests may be sent.
    Ready {
        /// The provider's id of the session, where it has one.
        session: Option<String>,
        /// The model: as the provider named it, or as the setup did where
        /// the provider names none.
        model: String,
        /// The microphone format the provider reported it set up, where it
        /// reported one this type represents. `None` confirms nothing: the
        /// machine keeps its configured format.
        input: Option<AudioFormat>,
        /// The reply audio format the provider reported, on the same terms.
        output: Option<AudioFormat>,
    },
    /// The provider reported the person speaking. Some providers report it
    /// only when it interrupts a reply, and some never.
    PersonStarted {
        /// The provider's id of the item the speech becomes, where it names one.
        item: Option<String>,
    },
    /// The provider heard the person stop.
    PersonStopped,
    /// What the provider heard the person say. A piece that is not `done`
    /// adds to the text of its item and part. A `done` one is the whole
    /// text of that item and part, and replaces what the pieces said.
    Heard {
        /// The provider's id of the item, where it names one.
        item: Option<String>,
        /// The part of the item, where the provider names one.
        content_index: Option<u64>,
        /// The text.
        text: String,
        /// Whether this is the whole text rather than a piece.
        done: bool,
    },
    /// A reply began.
    ReplyStarted {
        /// Its number in this session, from 1.
        reply: u64,
    },
    /// Audio of a reply. None is emitted for a reply after it was cut or ended.
    Audio(AudioChunk),
    /// What a reply says, as text. A piece that is not `done` adds to
    /// the text of its reply, item and part. A `done` piece replaces it.
    /// Audio transcripts can continue after a cut and a final transcript
    /// may follow the reply's end. OpenAI Realtime text-only output stops
    /// at a cut or end. This event alone is not a cue to synthesize audio.
    Said {
        /// The reply.
        reply: u64,
        /// The provider's id of the item, where it names one.
        item: Option<String>,
        /// The part of the item, where the provider names one.
        content_index: Option<u64>,
        /// The text.
        text: String,
        /// Whether this is the whole text rather than a piece.
        done: bool,
    },
    /// The model calls a tool. Answer with [`LiveControl::ToolResult`]. A
    /// call is announced once, and none for a reply that was cut or ended.
    ToolCall {
        /// The reply that made the call: one that began before this event.
        reply: u64,
        /// The call's id.
        call: String,
        /// The tool, empty where the provider names none.
        name: String,
        /// Its arguments as the model wrote them, empty where the provider
        /// gives none. They may not be valid JSON: parse them before running
        /// the tool, and answer a bad call with the error, since the provider
        /// waits for a result either way.
        arguments: String,
    },
    /// The machine finished tracking an announced call. Match both ids to
    /// [`Self::ToolCall`]. A reply can end before its calls do. Built-in
    /// machines emit this once per call on settlement or shutdown. Drain events
    /// on the final turn, including on error. Dropping a session emits nothing.
    ToolCallEnded {
        /// The reply that announced the call.
        reply: u64,
        /// The provider's call id.
        call: String,
        /// Whether the result entered the local send queue or the call closed.
        end: CallEnd,
    },
    /// A reply ended. Told once for each [`Self::ReplyStarted`], also where the
    /// session ends first. Dropping a session tells nothing.
    ReplyEnded {
        /// The reply.
        reply: u64,
        /// How.
        status: ReplyStatus,
        /// What boundary closed the reply.
        why: ReplyEndReason,
    },
    /// Queued input audio reached a [`InputTrack::backlog_report`] threshold
    /// (or one of its doublings).
    InputBacklog {
        /// Duration of audio currently queued on the input track.
        queued: Duration,
    },
    /// One assembled caller utterance closed by [`Utterances`].
    PersonSaid {
        /// Joined spoken words of the utterance.
        text: String,
        /// Why the utterance closed.
        why: UtteranceClose,
    },
    /// The provider cut what it keeps of the reply at `played`: where this
    /// side asked on a wire with audio in its events, where the provider
    /// had played to on a track.
    Truncated {
        /// The reply.
        reply: u64,
        /// Where it was cut.
        played: Duration,
    },
    /// The reply was cut on this side only: the provider takes no cut, or
    /// keeps none of its audio past what was heard.
    NotTruncated {
        /// The reply.
        reply: u64,
    },
    /// The provider acknowledged a control command correlated by `command`.
    Accepted {
        /// The command that was accepted.
        command: CommandId,
        /// Provider event id and optional audio offsets.
        receipt: Receipt,
    },
    /// The provider or local admission refused a specific control command.
    Refused {
        /// The command that was refused.
        command: CommandId,
        /// Why it was refused.
        error: LiveError,
    },
    /// Cumulative live session token usage and optional context-window fill.
    Usage {
        /// Cumulative token counters (`None` when omitted by the provider).
        usage: LiveUsage,
        /// Context window fill ratio, when reported.
        context: Option<ContextFill>,
    },
    /// Provider-specific live event.
    Native(E),
    /// An unrecognized JSON object frame received on the wire (emitted only
    /// when [`LiveOptions::raw_events`] is enabled). A machine may also
    /// mirror a frame it types, where its documentation names that frame.
    Raw(RawFrame),
    /// The provider ended the session in order, for this reason.
    Ended(String),
    /// Something was refused. The session goes on unless the error ends it or
    /// the link ends.
    Error(LiveError),
}

impl<E> LiveEvent<E> {
    /// Transform the provider-specific payload of [`LiveEvent::Native`].
    #[must_use]
    pub fn map_provider<F>(self, f: impl FnOnce(E) -> F) -> LiveEvent<F> {
        match self {
            Self::Ready {
                session,
                model,
                input,
                output,
            } => LiveEvent::Ready {
                session,
                model,
                input,
                output,
            },
            Self::PersonStarted { item } => LiveEvent::PersonStarted { item },
            Self::PersonStopped => LiveEvent::PersonStopped,
            Self::Heard {
                item,
                content_index,
                text,
                done,
            } => LiveEvent::Heard {
                item,
                content_index,
                text,
                done,
            },
            Self::ReplyStarted { reply } => LiveEvent::ReplyStarted { reply },
            Self::Audio(chunk) => LiveEvent::Audio(chunk),
            Self::Said {
                reply,
                item,
                content_index,
                text,
                done,
            } => LiveEvent::Said {
                reply,
                item,
                content_index,
                text,
                done,
            },
            Self::ToolCall {
                reply,
                call,
                name,
                arguments,
            } => LiveEvent::ToolCall {
                reply,
                call,
                name,
                arguments,
            },
            Self::ToolCallEnded { reply, call, end } => {
                LiveEvent::ToolCallEnded { reply, call, end }
            }
            Self::ReplyEnded { reply, status, why } => LiveEvent::ReplyEnded { reply, status, why },
            Self::InputBacklog { queued } => LiveEvent::InputBacklog { queued },
            Self::PersonSaid { text, why } => LiveEvent::PersonSaid { text, why },
            Self::Truncated { reply, played } => LiveEvent::Truncated { reply, played },
            Self::NotTruncated { reply } => LiveEvent::NotTruncated { reply },
            Self::Accepted { command, receipt } => LiveEvent::Accepted { command, receipt },
            Self::Refused { command, error } => LiveEvent::Refused { command, error },
            Self::Usage { usage, context } => LiveEvent::Usage { usage, context },
            Self::Native(native) => LiveEvent::Native(f(native)),
            Self::Raw(raw) => LiveEvent::Raw(raw),
            Self::Ended(reason) => LiveEvent::Ended(reason),
            Self::Error(error) => LiveEvent::Error(error),
        }
    }

    /// Erase the provider-specific payload of [`LiveEvent::Native`] so events
    /// from heterogeneous [`LiveMachine`] sessions share one common type.
    #[must_use]
    pub fn into_common(self) -> LiveEvent<()> {
        self.map_provider(|_| ())
    }
}

/// Why a request of a live session was not carried out, or why the provider closed it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LiveError {
    /// The provider's error event, in its words.
    #[error("the provider refused a request: {message} (code {code:?})")]
    Provider {
        /// Its code, when it gave one.
        code: Option<String>,
        /// Its message.
        message: String,
        /// The parameter named by the provider, when it gave one.
        param: Option<String>,
        /// Whether the session survives this refusal or ends.
        class: ErrorClass,
    },
    /// The provider closed the link with a status other than a normal end.
    #[error("the provider closed the session: {code} {reason}")]
    Closed {
        /// The close code.
        code: u64,
        /// The close reason.
        reason: String,
    },
    /// No call with this id is waiting for a result on the specified reply.
    #[error("no tool call `{0}` is waiting for a result")]
    UnknownCall(String),
    /// A cut of a reply that never began or is no longer kept.
    #[error("no reply {0} is kept")]
    UnknownReply(u64),
    /// A request made before [`LiveEvent::Ready`], other than a close or a
    /// frame of a wire's track. It was not carried out.
    #[error("the session is not ready")]
    NotReady,
    /// The request cannot be made on this wire or of this provider.
    #[error("{0}")]
    Unsupported(&'static str),
    /// A caller-supplied runtime argument or patch was malformed.
    #[error("{0}")]
    Invalid(#[from] SetupError),
    /// A receipted command received no acknowledgment before [`LiveOptions::receipt_deadline`].
    #[error("command timed out waiting for a receipt")]
    ReceiptTimedOut,
    /// Too many unacknowledged commands are already in flight.
    #[error("too many pending commands waiting for receipts (limit {limit})")]
    TooManyPendingCommands {
        /// Maximum number of pending receipted commands allowed at once.
        limit: usize,
    },
    /// The provider sent a frame, or audio in one, that could not be read. It
    /// was skipped, as [`LiveOptions::skip_unreadable`] asks.
    #[error("a frame of {bytes} bytes could not be read and was skipped")]
    Unreadable {
        /// The size of the frame.
        bytes: usize,
    },
    /// A context append exceeded the provider's size or token limit.
    #[error("command exceeded provider size limit")]
    TooLong {
        /// Provider limit parsed from the refusal, when available.
        limit: Option<u32>,
    },
}

impl LiveError {
    pub(crate) fn abnormal(reason: &str) -> Self {
        Self::Closed {
            code: 1006,
            reason: reason.to_owned(),
        }
    }

    /// The error a link's close is to work it leaves unsettled: the close's
    /// code and reason, or `1006` and `"connection closed"` where the link
    /// ended with no close frame.
    #[must_use]
    pub fn from_close(close: Option<&Close>) -> Self {
        match close {
            Some(Close { code, reason }) => Self::Closed {
                code: *code,
                reason: reason.clone(),
            },
            None => Self::abnormal("connection closed"),
        }
    }
}

/// A live voice machine on a [`LiveSocket`], [`LiveChannel`] or [`LiveSideband`].
/// Use [`Infallible`] for either native payload the provider does not support.
pub trait LiveMachine:
    Machine<
        Command = LiveInput<<Self as LiveMachine>::NativeControl>,
        Event = LiveEvent<<Self as LiveMachine>::NativeEvent>,
        Link: LiveWire,
    >
{
    /// Provider-specific commands carried by [`LiveControl::Native`].
    type NativeControl;
    /// Provider-specific events carried by [`LiveEvent::Native`].
    type NativeEvent;

    /// Allocate the next [`CommandId`] for a control command. Built-in
    /// allocators increase monotonically and saturate at `u64::MAX`.
    fn next_command_id(&self) -> CommandId;

    /// Wire command id prefix used by this machine to prevent collisions
    /// across connections attached to one session.
    fn command_id_prefix(&self) -> &'static str;

    /// Capabilities declared by this machine.
    fn capabilities(&self) -> LiveCapabilities;

    /// Validate this machine's initial setup before opening a transport
    /// connection.
    ///
    /// # Errors
    /// Returns [`SetupError`] naming the offending field when the setup cannot
    /// be sent to the provider.
    fn validate_setup(&self) -> Result<(), SetupError> {
        Ok(())
    }

    /// Whether a parsed JSON wire object carries audio payload that should be
    /// withheld from [`LinkObserver`] unless [`ObserverOptions::observe_audio`]
    /// is enabled.
    fn is_audio_wire_frame(obj: &serde_json::Map<String, Value>) -> bool;

    /// Whether an outbound control JSON wire object is this machine's initial
    /// startup configuration frame (reported via [`LinkObservation::Startup`]).
    fn is_startup_wire_frame(obj: &serde_json::Map<String, Value>) -> bool;
}

/// A provider's live machine on a wire with audio in its events: any of
/// them runs an app written against [`LiveInput`] and [`LiveEvent`].
pub trait Voice: LiveMachine {
    /// Validate `setup` for this provider before dialing.
    ///
    /// # Errors
    /// Returns [`SetupError`] naming the offending field and value.
    fn validate(setup: &LiveSetup) -> Result<(), SetupError>;
    /// The format of the microphone audio this session takes.
    fn input_format(&self) -> AudioFormat;
    /// The format of the reply audio this session emits.
    fn output_format(&self) -> AudioFormat;
}

impl<M: LiveMachine> LinkSession<M> {
    /// Validate `machine`'s setup before opening a transport connection.
    ///
    /// Unlike [`LinkSession::open`], this refuses an invalid setup before
    /// touching `edge`, so no socket or HTTP request is dialed.
    ///
    /// # Errors
    /// Returns [`SetupError`] when [`LiveMachine::validate_setup`] rejects the
    /// setup.
    pub fn open_validated<T: Transport<M::Link>>(
        machine: M,
        edge: &T,
        dial: <M::Link as Protocol>::Dial,
    ) -> Result<Self, SetupError> {
        machine.validate_setup()?;
        Ok(Self::open(machine, edge, dial))
    }

    /// Step the live machine with a control command and return its [`CommandId`]
    /// if the session remains open. Not every command receives a provider
    /// acknowledgment. Built-in machines refuse further receipted
    /// commands once a receipted command with id `u64::MAX` has been queued.
    /// GPT Live counts error-only Responses items toward that limit too.
    /// The ID correlates events, not acceptance: even a local refusal can
    /// return `Continue(id)` with a queued [`LiveEvent::Refused`].
    pub fn control(
        &mut self,
        now: Duration,
        control: LiveControl<M::NativeControl>,
    ) -> Result<ControlFlow<(), CommandId>, ProviderError> {
        let id = self.machine.next_command_id();
        Ok(self
            .command(now, LiveInput::Control(id, control))?
            .map_continue(|()| id))
    }

    /// Send a provider-specific command with the same id allocation and
    /// refusal semantics as [`Self::control`].
    pub fn native(
        &mut self,
        now: Duration,
        control: M::NativeControl,
    ) -> Result<ControlFlow<(), CommandId>, ProviderError> {
        self.control(now, LiveControl::Native(control))
    }

    /// Step the live machine with high-frequency media input (no [`CommandId`]).
    pub fn media(
        &mut self,
        now: Duration,
        media: LiveMedia,
    ) -> Result<ControlFlow<()>, ProviderError> {
        self.command(now, LiveInput::Media(media))
    }

    /// Install a [`LinkObserver`] with default [`ObserverOptions`] (`observe_audio: false`).
    /// Handshake headers and credentials never reach the observer.
    #[must_use]
    pub fn with_observer(self, observer: Arc<dyn LinkObserver>) -> Self {
        self.with_observer_options(observer, ObserverOptions::default())
    }

    /// Install a [`LinkObserver`] with explicit [`ObserverOptions`].
    #[must_use]
    pub fn with_observer_options(
        self,
        observer: Arc<dyn LinkObserver>,
        options: ObserverOptions,
    ) -> Self {
        let tap = LiveTap::new(&self.machine, observer, options);
        self.with_tap(Box::new(tap))
    }
}

mod audio;
mod control;
mod floor;
mod json;
mod observer;
mod replies;
mod setup;
mod track;
mod transcript;
mod utterance;

pub use crate::session::LinkHealth;
pub use audio::{AudioFormat, SilenceLevel};
pub use control::{
    CommandId, ContextFill, DEFAULT_CLOSE_WAIT, ErrorClass, ErrorMatch, ErrorPolicy, LanguageTag,
    LiveOptions, LiveUsage, MAX_PENDING_RECEIPTS, RawFrame, Receipt, split_at_lines,
};
pub use observer::{LinkObservation, LinkObserver, ObserverOptions, StartupOutcome, StartupPhase};
pub use replies::{CallClosed, CallEnd, ReplyBoundary, ReplyEndReason, ReplyUsage};
pub use setup::{CutSupport, HistoryItem, LiveCapabilities, LiveLimits, SetupError, VoiceId};
pub use track::{DEFAULT_INPUT_TRACK_CAPACITY_BYTES, InputTrack, MIC_STALE, Pacing, TrackAt};
pub use transcript::{FilterTranscript, FilteredFragment, TranscriptFilter};
pub use utterance::{
    Activity, ActivityBatch, CaptionAdmission, SpeechDetector, UtteranceClose, Utterances,
};

pub(crate) use control::{CommandIds, Receipts};
pub(crate) use floor::Floor;
pub(crate) use json::{InlineList, OptBool, OptObj, OptStr, OptU64, parse_object};
use observer::LiveTap;
#[cfg(test)]
use replies::{CALLS, KEPT};
pub(crate) use replies::{Caller, Replies, Reply, contains_token};
pub(crate) use setup::{
    extra_overrides, valid_voice_id, validate_extra_object, validate_named_voice, validate_tools,
};
pub(crate) use track::InputTrackState;
#[cfg(test)]
pub(crate) use transcript::filter_fragment;
pub(crate) use utterance::UtteranceTracker;

/// `built` with the setup's extra fields merged over it, object by object.
pub(crate) fn merged(mut built: Value, extra: Option<Value>) -> Value {
    if let (Value::Object(lower), Some(Value::Object(upper))) = (&mut built, extra) {
        crate::json_utils::deep_merge(lower, upper);
    }
    built
}

/// Audio out of a base64 field.
pub(crate) fn decode(field: &str) -> Result<Bytes, ProviderError> {
    let decoded = STANDARD.decode(field);
    let decoded =
        decoded.map_err(|_| ProviderError::Response("live audio that is not base64".into()))?;
    Ok(decoded.into())
}

/// What was `read` of a frame of `bytes`, or `None` once it was told as
/// skipped.
pub(crate) fn readable<T, W: LiveWire, E>(
    options: &LiveOptions,
    bytes: usize,
    read: Result<T, ProviderError>,
    out: &mut Tx<W, LiveEvent<E>>,
) -> Result<Option<T>, ProviderError> {
    match read {
        Err(_) if options.skip_unreadable => {
            out.emit(LiveEvent::Error(LiveError::Unreadable { bytes }))?;
            Ok(None)
        }
        read => read.map(Some),
    }
}

/// Audio as a base64 field.
#[cfg(test)]
pub(crate) fn encode(audio: &[u8]) -> String {
    STANDARD.encode(audio)
}

/// Builds a JSON frame wrapping base64-encoded `samples` between literal JSON
/// `prefix` and `suffix` in a single exact-capacity allocation. Base64 uses
/// only ASCII `[A-Za-z0-9+/=]`, which requires no JSON escaping.
pub(crate) fn encode_audio_frame(prefix: &str, samples: &[u8], suffix: &str) -> String {
    let b64_len = base64::encoded_len(samples.len(), true).unwrap_or(0);
    let mut out = String::with_capacity(
        prefix
            .len()
            .saturating_add(b64_len)
            .saturating_add(suffix.len()),
    );
    out.push_str(prefix);
    STANDARD.encode_string(samples, &mut out);
    out.push_str(suffix);
    out
}

/// The string at `pointer` of `event`, or `""`.
pub(crate) fn text<'a>(event: &'a Value, pointer: &str) -> &'a str {
    event
        .pointer(pointer)
        .and_then(Value::as_str)
        .unwrap_or_default()
}

/// An admitted control was refused or the session failed.
pub(crate) enum Stop {
    Refused(LiveError),
    Failed(ProviderError),
}

impl From<LiveError> for Stop {
    fn from(error: LiveError) -> Self {
        Self::Refused(error)
    }
}

impl From<ProviderError> for Stop {
    fn from(error: ProviderError) -> Self {
        Self::Failed(error)
    }
}

impl<C> LiveInput<C> {
    fn command_id(&self) -> Option<CommandId> {
        match self {
            Self::Control(command, _) => Some(*command),
            Self::Media(_) => None,
        }
    }

    /// Keep admission and provider refusals local to this command. A failed
    /// send instead fails the turn, including any outstanding calls.
    pub(crate) fn apply<W: LiveWire, E>(
        self,
        ready: bool,
        out: &mut Tx<W, LiveEvent<E>>,
        run: impl FnOnce(Self, &mut Tx<W, LiveEvent<E>>) -> Result<(), Stop>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let id = self.command_id();
        if admitted(W::AUDIO, ready, &self, out)? {
            match run(self, out) {
                Ok(()) => {}
                Err(Stop::Refused(error)) => out.emit(LiveEvent::refusal(id, error))?,
                Err(Stop::Failed(error)) => return Err(error),
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

impl<E> LiveEvent<E> {
    /// Setup accepted without a format echo. Keep the negotiated codecs.
    pub(crate) fn ready(session: Option<String>, model: String) -> Self {
        Self::Ready {
            session,
            model,
            input: None,
            output: None,
        }
    }

    pub(crate) fn heard_delta(text: String) -> Self {
        Self::Heard {
            item: None,
            content_index: None,
            text,
            done: false,
        }
    }

    pub(crate) fn said_delta(reply: u64, text: String) -> Self {
        Self::Said {
            reply,
            item: None,
            content_index: None,
            text,
            done: false,
        }
    }

    fn refusal(id: Option<CommandId>, error: LiveError) -> Self {
        match id {
            Some(command) => Self::Refused { command, error },
            None => Self::Error(error),
        }
    }
}

/// Whether a session whose audio is on `route` takes `input` now: `Ok(true)`
/// when it does. The setup is the first frame, so before the session is
/// `ready` only a close, an activity mark and a frame of the wire's own track
/// are taken. Input it does not take is told on `out`, as
/// [`LiveEvent::Refused`] for a control command and as [`LiveEvent::Error`]
/// for media, and the answer is `Ok(false)`.
///
/// # Errors
/// Returns the error of queueing that event.
pub fn admitted<P: Protocol, C, E>(
    route: AudioRoute,
    ready: bool,
    input: &LiveInput<C>,
    out: &mut Tx<P, LiveEvent<E>>,
) -> Result<bool, ProviderError> {
    let Err(error) = admit(route, ready, input) else {
        return Ok(true);
    };
    out.emit(LiveEvent::refusal(input.command_id(), error))?;
    Ok(false)
}

fn admit<C>(route: AudioRoute, ready: bool, input: &LiveInput<C>) -> Result<(), LiveError> {
    use AudioRoute::{Elsewhere, Events, Track};
    use LiveControl::{Close, Cut, Native, Text, ToolResult};
    use LiveInput::{Control, Media};
    use LiveMedia::{Audio, EndOfSpeech};
    let why = match (ready, route, input) {
        (_, _, Control(_, Close) | Media(LiveMedia::Activity(_)))
        | (_, Track, Media(LiveMedia::Track(_))) => return Ok(()),
        (
            false,
            _,
            Media(Audio(_) | EndOfSpeech)
            | Control(_, Text(_) | Cut { .. } | ToolResult { .. } | Native(_)),
        )
        | (false, Events | Elsewhere, Media(LiveMedia::Track(_))) => {
            return Err(LiveError::NotReady);
        }
        (true, _, Control(_, Text(_) | ToolResult { .. } | Native(_)))
        | (true, Events, Media(Audio(_)))
        | (true, Events | Track, Media(EndOfSpeech) | Control(_, Cut { .. })) => return Ok(()),
        (true, Events | Elsewhere, Media(LiveMedia::Track(_))) => "this wire has no media track",
        (true, Track, Media(Audio(_))) => "this wire carries the microphone on its media track",
        (true, Elsewhere, Media(Audio(_) | EndOfSpeech) | Control(_, Cut { .. })) => {
            "a sideband hears and plays nothing: audio, turns and cuts are the call's"
        }
    };
    Err(LiveError::Unsupported(why))
}

/// Serialize `event` directly onto the control lane.
pub(crate) fn send<W: LiveWire, E>(
    out: &mut Tx<W, LiveEvent<E>>,
    event: impl Serialize,
) -> Result<(), ProviderError> {
    let frame = serde_json::to_string(&event).map_err(|error| {
        ProviderError::Response(format!("live event serialization failed: {error}"))
    })?;
    out.send(LiveLane::Control, frame)
}

/// Queue a pre-serialized microphone audio frame on [`LiveLane::Audio`],
/// optionally expiring at `stale_until` (or reliably when `None`).
pub(crate) fn send_mic_frame_until<W: LiveWire, E>(
    out: &mut Tx<W, LiveEvent<E>>,
    stale_until: Option<Duration>,
    frame: String,
) -> Result<(), ProviderError> {
    match stale_until {
        Some(until) => out.send_until(LiveLane::Audio, frame, until),
        None => out.send(LiveLane::Audio, frame),
    }
}

/// Queue a pre-serialized microphone audio frame until [`MIC_STALE`] from `now`.
pub(crate) fn send_mic_frame<W: LiveWire, E>(
    out: &mut Tx<W, LiveEvent<E>>,
    now: Duration,
    frame: String,
) -> Result<(), ProviderError> {
    send_mic_frame_until(out, Some(now.saturating_add(MIC_STALE)), frame)
}

/// Append `entry` to a bounded `VecDeque` ring buffer of capacity `cap`.
pub(crate) fn remember_bounded<T>(
    recent: &mut std::collections::VecDeque<T>,
    cap: usize,
    entry: T,
) {
    if recent.len() == cap {
        recent.pop_front();
    }
    recent.push_back(entry);
}

/// Remember a new `id` in a bounded ring buffer of capacity `cap`, or report a
/// repeat without refreshing its place.
pub(crate) fn repeated_bounded(
    recent: &mut std::collections::VecDeque<String>,
    cap: usize,
    id: &str,
) -> bool {
    if recent.iter().any(|seen| seen == id) {
        return true;
    }
    remember_bounded(recent, cap, id.to_owned());
    false
}

/// The link's close as the end of the session: a close frame with a status
/// other than a normal end is told as [`LiveEvent::Error`] first. A close
/// with no frame is told as no error.
///
/// # Errors
/// Returns the error of queueing that event.
pub fn closed<P: Protocol, E>(
    close: Option<Close>,
    out: &mut Tx<P, LiveEvent<E>>,
) -> Result<ControlFlow<()>, ProviderError> {
    if let Some(Close { code, reason }) = close.filter(|close| close.code != 1000) {
        out.emit(LiveEvent::Error(LiveError::Closed { code, reason }))?;
    }
    Ok(ControlFlow::Break(()))
}

#[cfg(test)]
pub(crate) mod tests;
