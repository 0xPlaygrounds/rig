//! The vocabulary of a live voice session: what an app asks ([`LiveRequest`])
//! and is told ([`LiveEvent`]), audio as chunks placed in the reply they
//! belong to, and the setup every provider's machine reads. A provider's
//! machine on a wire that carries audio in its events is a [`Voice`]: an app
//! written against these types runs on any of them. This module names no provider.
//!
//! A machine is a pure [`Machine`]: a [`LinkSession`](crate::session::LinkSession)
//! runs it on a link. A [`LiveWire`] says where the audio travels:
//! [`LiveSocket`] is one WebSocket with audio inside the events,
//! [`LiveChannel`] a channel of events beside media tracks, and
//! [`LiveSideband`] a second socket attached to a session whose audio is on
//! another connection. On a channel the app reads the track itself and
//! hands each decoded frame to the machine as [`LiveRequest::Track`]. A
//! track names no reply, so a machine places a frame by a rule of its own,
//! which its documentation states: by what the events said before the
//! frame was handed over, or by the frame's sound. A frame it places in no
//! reply is held back. Nothing orders the events and the track: a frame
//! still on its way when the next reply begins may be placed in that one,
//! so stop the lane the track is read on when a reply is cut.
//!
//! A request made before [`LiveEvent::Ready`] is refused with
//! [`LiveError::NotReady`], so that the setup is the first frame a machine
//! sends. Two are not refused then: [`LiveRequest::Close`] is carried out,
//! on the link, and on a wire whose audio is on a track a
//! [`LiveRequest::Track`] frame is taken and placed in no reply. On any
//! other wire that frame is refused like the rest.
//!
//! ```
//! use rig_core::live::{AudioFormat, LiveRequest};
//!
//! let format = AudioFormat::pcm16(24_000);
//! let played = format.duration(4_800);
//! assert_eq!(played.as_millis(), 100);
//! let cut = LiveRequest::Cut { reply: 1, played };
//! # drop(cut);
//! ```

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde::Serialize;
use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use crate::completion::ToolDefinition;
use crate::error::ProviderError;
use crate::http_client::{self, HttpClientExt, MultipartForm, NoBody, Request, RequestBody};
use crate::link::{Close, Lane, Ordered, Protocol};
use crate::session::{Machine, Turn, Tx};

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

/// How a provider reads the answer in the headers and the body of a reply.
type ReadAnswer = fn(&http::HeaderMap, &[u8]) -> Result<Answer, ProviderError>;

enum Offered {
    Form(Request<MultipartForm>),
    Json(Request<Bytes>),
}

/// A session description offered to a provider, as the request that
/// carries it: a provider's configuration builds one, and [`Offer::post`]
/// sends it.
pub struct Offer {
    request: Offered,
    read: ReadAnswer,
}

impl Offer {
    /// An offer posted as a multipart form.
    pub(crate) fn form(request: Request<MultipartForm>, read: ReadAnswer) -> Self {
        let request = Offered::Form(request);
        Self { request, read }
    }

    /// An offer posted as a JSON body.
    pub(crate) fn json(request: Request<Bytes>, read: ReadAnswer) -> Self {
        let request = Offered::Json(request);
        Self { request, read }
    }

    /// Post the offer through `http` and read the answer.
    ///
    /// # Errors
    ///
    /// The provider's refusal, with its status and body, the transport's
    /// error, or a reply that holds no answer.
    pub async fn post<H: HttpClientExt>(self, http: &H) -> Result<Answer, ProviderError> {
        let request = match self.request {
            Offered::Form(request) => request.map(RequestBody::Multipart),
            Offered::Json(request) => request.map(RequestBody::Bytes),
        };
        let sent = async {
            let response = http_client::reject_non_success(http.send(request).await?).await?;
            let (reply, body) = response.into_parts();
            Ok::<_, http_client::Error>((reply, http_client::read_all(body).await?))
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

/// How long a microphone frame may wait in the session before it is dropped.
pub const MIC_STALE: Duration = Duration::from_secs(2);

/// Audio as 16-bit little-endian mono PCM at `rate` samples a second.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AudioFormat {
    /// Samples a second.
    pub rate: u32,
}

impl AudioFormat {
    /// PCM at `rate` samples a second.
    #[must_use]
    pub const fn pcm16(rate: u32) -> Self {
        Self { rate }
    }

    /// How long `bytes` bytes of this format play.
    #[must_use]
    pub fn duration(self, bytes: u64) -> Duration {
        let (samples, rate) = (bytes / 2, u64::from(self.rate.max(1)));
        // The part of a second is under a thousand million nanoseconds.
        let nanos = (samples % rate) * 1_000_000_000 / rate;
        Duration::new(samples / rate, u32::try_from(nanos).unwrap_or(u32::MAX))
    }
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
    pub voice: Option<String>,
    /// The tools the model may call. A provider that takes no tool list is
    /// told only that there are tools, and its call names none.
    pub tools: Vec<ToolDefinition>,
    /// A JSON object of provider fields merged over the setup the machine
    /// builds, such as a setting this type has no field for.
    pub extra: Option<Value>,
}

/// What an app asks of a live session.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveRequest {
    /// Microphone samples in the machine's [`Voice::INPUT`] format. They may
    /// be dropped if still queued when [`MIC_STALE`] has elapsed.
    Audio(Bytes),
    /// A frame read from the wire's media track, decoded to the format the
    /// machine was built with. The machine places it in a reply by its own
    /// rule, or holds it back. Only a wire whose audio is on a track takes it.
    Track(Bytes),
    /// The microphone's audio ended for now. A machine whose provider
    /// decides the turns alone sends nothing for it.
    EndOfSpeech,
    /// Text from the person. A provider that takes none answers it with
    /// [`LiveEvent::Error`].
    Text(String),
    /// Stop the reply: no more of its audio is emitted and no new tool call
    /// of it is announced. The calls it made wait for no result if it has
    /// not ended. A cut after the reply's end changes none of its calls: one
    /// that end left waiting still waits, and one it retired takes no result.
    /// Each machine says which ends retire a reply's calls. A transcript
    /// that comes for it before its end is still told. Where the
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
        /// The call, as [`LiveEvent::ToolCall`] named it.
        call: String,
        /// The result.
        output: String,
    },
    /// End the session in order.
    Close,
}

/// How a reply ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplyStatus {
    /// It ended and was not cut before that. Where the provider marks no
    /// end, the machine takes its silence for one.
    Completed,
    /// It was cut before its end: by a [`LiveRequest::Cut`], or by the
    /// provider, as when the person spoke.
    Cut,
    /// Any other end, in the provider's word.
    Other(String),
}

/// What an app is told by a live session.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEvent {
    /// The session is set up: audio and requests may be sent.
    Ready {
        /// The provider's id of the session, where it has one.
        session: Option<String>,
        /// The model: as the provider named it, or as the setup did where
        /// the provider names none.
        model: String,
    },
    /// The provider reported the person speaking. Some providers report it
    /// only when it interrupts a reply, and some never.
    PersonStarted,
    /// The provider heard the person stop.
    PersonStopped,
    /// What the provider heard the person say, in pieces.
    Heard(String),
    /// A reply began.
    ReplyStarted {
        /// Its number in this session, from 1.
        reply: u64,
    },
    /// Audio of a reply. None is emitted for a reply after it was cut or ended.
    Audio(AudioChunk),
    /// What a reply says, as text, in pieces. A cut does not stop them: a
    /// piece that comes for a cut reply before its end is told.
    Said {
        /// The reply.
        reply: u64,
        /// The text.
        text: String,
    },
    /// The model calls a tool. Answer with [`LiveRequest::ToolResult`]. A
    /// call is announced once, and none for a reply that was cut or ended.
    ToolCall {
        /// The reply that made the call: one that began before this event.
        reply: u64,
        /// The call's id.
        call: String,
        /// The tool, empty where the provider names none.
        name: String,
        /// Its arguments as JSON text, empty where the provider gives none.
        arguments: String,
    },
    /// A reply ended.
    ReplyEnded {
        /// The reply.
        reply: u64,
        /// How.
        status: ReplyStatus,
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
    /// The provider ended the session in order, for this reason.
    Ended(String),
    /// Something was refused. The session goes on unless the link ends.
    Error(LiveError),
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
    },
    /// The provider closed the link with a status other than a normal end.
    #[error("the provider closed the session: {code} {reason}")]
    Closed {
        /// The close code.
        code: u64,
        /// The close reason.
        reason: String,
    },
    /// A tool result for a call that is not waiting for one: it was never
    /// announced, was answered or taken back, its reply was cut before it
    /// ended, or its reply ended in a way that retires its calls on that machine.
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
}

/// A provider's live machine on a wire with audio in its events: any of
/// them runs an app written against [`LiveRequest`] and [`LiveEvent`].
pub trait Voice: Machine<Command = LiveRequest, Event = LiveEvent> {
    /// The format of the microphone audio it takes.
    const INPUT: AudioFormat;
    /// The format of the reply audio it emits.
    const OUTPUT: AudioFormat;
}

/// How many replies a session keeps.
const KEPT: usize = 8;

/// How many tool calls one reply may make.
const CALLS: usize = 32;

/// Where a reply is. A cut holds how much of the reply the person heard.
enum Stage {
    /// The provider is saying it.
    Open,
    /// Cut, by this side or the provider, while the provider may still send it.
    Cut(Duration),
    /// Ended, and cut if it was cut before its end, or by this side since.
    Ended(Option<Duration>),
}

/// A stretch of a reply's audio, as the provider names it.
struct Part {
    item: String,
    index: u64,
    bytes: u64,
}

/// What became of a tool call's result.
enum Owed {
    Waiting,
    /// Given, and not yet sent.
    Given(String),
    /// Sent, or never to be: the call was taken back or retired with its reply.
    Done,
}

struct Call {
    id: String,
    name: String,
    answer: Owed,
}

struct Reply {
    number: u64,
    /// The provider's name for it, where it gave one.
    key: Option<String>,
    stage: Stage,
    parts: Vec<Part>,
    calls: Vec<Call>,
}

impl Reply {
    fn ended(&self) -> bool {
        matches!(self.stage, Stage::Ended(_))
    }

    /// Whether a call of this reply still waits for its result or to be sent.
    fn waits(&self) -> bool {
        let done = |call: &Call| matches!(call.answer, Owed::Done);
        !self.calls.iter().all(done)
    }

    fn retire(&mut self) {
        let calls = self.calls.iter_mut();
        calls.for_each(|call| call.answer = Owed::Done);
    }

    /// Each part with the bytes of this reply's audio before it.
    fn placed(&self) -> impl Iterator<Item = (u64, &Part)> {
        self.parts.iter().scan(0_u64, |before, part| {
            let start = *before;
            *before = start.saturating_add(part.bytes);
            Some((start, part))
        })
    }

    fn bytes(&self) -> u64 {
        let bytes = self.parts.iter().map(|part| part.bytes);
        bytes.fold(0, u64::saturating_add)
    }
}

/// A tool result that may be sent.
pub(crate) struct Due {
    pub(crate) call: String,
    pub(crate) output: String,
    /// No other call of its reply waits.
    pub(crate) last: bool,
}

fn too_many(what: &str) -> ProviderError {
    ProviderError::Response(format!("a live session with too many {what}"))
}

/// The replies of one session. A reply owns its audio, its cut and its tool
/// calls, so none of them is another reply's.
///
/// What comes too late is dropped by rule. Audio for a reply that was cut,
/// that ended or that is no longer kept is held back and counted. A call
/// for such a reply, or with the id of a call a kept reply made, is not
/// announced. A second start of a named reply and a second cut do nothing.
///
/// Eight replies are kept. The next one takes the place of the oldest that
/// ended with no call waiting. Where there is none, or a reply makes a
/// thirty-third call, the session fails.
pub(crate) struct Replies {
    pub(crate) format: AudioFormat,
    count: u64,
    kept: VecDeque<Reply>,
    held: u64,
}

impl Replies {
    /// No reply yet. Reply audio is in `format`.
    pub(crate) fn new(format: AudioFormat) -> Self {
        Self {
            format,
            count: 0,
            kept: VecDeque::new(),
            held: 0,
        }
    }

    fn reply(&mut self, number: u64) -> Option<&mut Reply> {
        self.kept.iter_mut().find(|reply| reply.number == number)
    }

    /// Begin the next reply and return its number, from 1.
    pub(crate) fn start(&mut self) -> Result<u64, ProviderError> {
        if self.kept.len() == KEPT {
            let settled = |reply: &Reply| reply.ended() && !reply.waits();
            let oldest = self.kept.iter().position(settled);
            self.kept
                .remove(oldest.ok_or_else(|| too_many("replies in progress"))?);
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| too_many("replies"))?;
        self.kept.push_back(Reply {
            number: self.count,
            key: None,
            stage: Stage::Open,
            parts: Vec::new(),
            calls: Vec::new(),
        });
        Ok(self.count)
    }

    /// Begin the reply the provider knows as `key`. `None` for one already
    /// kept, and for no name.
    pub(crate) fn named(&mut self, key: &str) -> Result<Option<u64>, ProviderError> {
        if key.is_empty() || self.of(key).is_some() {
            return Ok(None);
        }
        let number = self.start()?;
        if let Some(reply) = self.kept.back_mut() {
            reply.key = Some(key.to_owned());
        }
        Ok(Some(number))
    }

    fn keyed(&self, key: &str) -> Option<&Reply> {
        let mut kept = self.kept.iter();
        kept.find(|reply| reply.key.as_deref() == Some(key))
    }

    /// The reply the provider knows as `key`, ended or not.
    pub(crate) fn of(&self, key: &str) -> Option<u64> {
        self.keyed(key).map(|reply| reply.number)
    }

    /// The reply the provider knows as `key`, while it has not ended.
    pub(crate) fn saying(&self, key: &str) -> Option<u64> {
        let named = self.keyed(key).filter(|reply| !reply.ended());
        named.map(|reply| reply.number)
    }

    /// The newest reply, while it has not ended.
    pub(crate) fn open(&self) -> Option<u64> {
        let newest = self.kept.back().filter(|reply| !reply.ended());
        newest.map(|reply| reply.number)
    }

    /// Place `data` in `reply`: in the part `part` names by its item and
    /// index, or in the newest part where it names none. `None`, and counted
    /// as held, unless the reply is open.
    pub(crate) fn audio(
        &mut self,
        reply: Option<u64>,
        part: Option<(&str, u64)>,
        data: Bytes,
    ) -> Option<AudioChunk> {
        let format = self.format;
        let open = |reply: &&mut Reply| matches!(reply.stage, Stage::Open);
        let Some(placed) = reply.and_then(|reply| self.reply(reply)).filter(open) else {
            self.held = self.held.saturating_add(1);
            return None;
        };
        let (at, bytes) = (format.duration(placed.bytes()), data.len() as u64);
        let same =
            |newest: &&mut Part| part.is_none_or(|named| (&*newest.item, newest.index) == named);
        match placed.parts.last_mut().filter(same) {
            Some(newest) => newest.bytes = newest.bytes.saturating_add(bytes),
            None => {
                let (item, index) = part.unwrap_or_default();
                let item = item.to_owned();
                placed.parts.push(Part { item, index, bytes });
            }
        }
        let reply = placed.number;
        Some(AudioChunk {
            reply,
            at,
            format,
            data,
        })
    }

    /// Note the part `item` and `index` of `reply`'s audio, before any of
    /// it came, unless it is the newest part already. Audio placed before
    /// any part was named is this part's.
    pub(crate) fn part(&mut self, reply: u64, item: &str, index: u64) {
        let Some(reply) = self.reply(reply) else {
            return;
        };
        match reply.parts.last_mut() {
            Some(part) if part.item == item && part.index == index => {}
            Some(unnamed) if unnamed.item.is_empty() => {
                unnamed.item = item.to_owned();
                unnamed.index = index;
            }
            _ => reply.parts.push(Part {
                item: item.to_owned(),
                index,
                bytes: 0,
            }),
        }
    }

    /// Cut `reply` where the person heard it to: at `played`, or at the end
    /// of the audio that came if that is sooner. A reply that has not ended
    /// loses its calls. `Ok(None)` for one already cut. Otherwise each part
    /// from the one the person was hearing, with where in it they stopped.
    /// The last part of a reply that has not ended is one: more of it may come.
    pub(crate) fn cut(
        &mut self,
        reply: u64,
        played: Duration,
    ) -> Result<Option<Vec<(String, u64, Duration)>>, LiveError> {
        let format = self.format;
        let cut = self.reply(reply).ok_or(LiveError::UnknownReply(reply))?;
        let heard = played.min(format.duration(cut.bytes()));
        let growing = (!cut.ended()).then(|| cut.parts.len().saturating_sub(1));
        cut.stage = match cut.stage {
            Stage::Open => {
                cut.retire();
                Stage::Cut(heard)
            }
            Stage::Ended(None) => Stage::Ended(Some(heard)),
            Stage::Cut(_) | Stage::Ended(Some(_)) => return Ok(None),
        };
        let unheard = cut.placed().enumerate().filter_map(|(at, (start, part))| {
            let end = format.duration(start.saturating_add(part.bytes));
            let within = heard.saturating_sub(format.duration(start));
            (end > heard || growing == Some(at)).then(|| (part.item.clone(), part.index, within))
        });
        Ok(Some(unheard.collect()))
    }

    /// The reply whose cut the provider confirms by cutting the part `item`
    /// and `index` at `end`, and where in the reply that is. `None` for a
    /// part past the one the person was hearing.
    pub(crate) fn truncated(
        &self,
        item: &str,
        index: u64,
        end: Duration,
    ) -> Option<(u64, Duration)> {
        let format = self.format;
        self.kept.iter().find_map(|reply| {
            let (Stage::Cut(heard) | Stage::Ended(Some(heard))) = reply.stage else {
                return None;
            };
            let mut parts = reply.placed();
            let (start, _) = parts.find(|(_, part)| part.item == item && part.index == index)?;
            let start = format.duration(start);
            (start <= heard).then_some((reply.number, start.saturating_add(end)))
        })
    }

    /// End `reply` with `status`, or as cut if it was cut, and with `retire`
    /// its calls. The event of its end, unless it had ended.
    pub(crate) fn end(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        retire: bool,
    ) -> Option<LiveEvent> {
        let ended = self.reply(reply)?;
        let (cut, status) = match ended.stage {
            Stage::Open => (None, status),
            Stage::Cut(heard) => (Some(heard), ReplyStatus::Cut),
            Stage::Ended(_) => return None,
        };
        ended.stage = Stage::Ended(cut);
        if retire {
            ended.retire();
        }
        Some(LiveEvent::ReplyEnded { reply, status })
    }

    /// Whether `reply` was cut and has not ended.
    pub(crate) fn is_cut(&self, reply: u64) -> bool {
        let cut = |kept: &Reply| kept.number == reply && matches!(kept.stage, Stage::Cut(_));
        self.kept.iter().any(cut)
    }

    /// Note the call `id` of `reply`. Its announcement, if it is to be
    /// announced: an open reply made it, and no kept reply made a call of
    /// that id before.
    pub(crate) fn call(
        &mut self,
        reply: u64,
        (id, name): (&str, &str),
        arguments: String,
    ) -> Result<Option<LiveEvent>, ProviderError> {
        let known = self.made(id);
        let open = |reply: &&mut Reply| !known && matches!(reply.stage, Stage::Open);
        let Some(made) = self.reply(reply).filter(open) else {
            return Ok(None);
        };
        if made.calls.len() == CALLS {
            return Err(too_many("tool calls in one reply"));
        }
        let (call, name) = (id.to_owned(), name.to_owned());
        made.calls.push(Call {
            id: call.clone(),
            name: name.clone(),
            answer: Owed::Waiting,
        });
        Ok(Some(LiveEvent::ToolCall {
            reply,
            call,
            name,
            arguments,
        }))
    }

    /// Whether a kept reply made a call of the id `id`.
    pub(crate) fn made(&self, id: &str) -> bool {
        let mut calls = self.kept.iter().flat_map(|reply| &reply.calls);
        calls.any(|call| call.id == id)
    }

    /// Take back the call `id`: it waits for no result.
    pub(crate) fn cancel(&mut self, id: &str) {
        let mut calls = self.kept.iter_mut().flat_map(|reply| &mut reply.calls);
        if let Some(call) = calls.find(|call| call.id == id) {
            call.answer = Owed::Done;
        }
    }

    /// The call `id`, which waits for its result, now as `answer`.
    fn settle(&mut self, id: &str, answer: Owed) -> Result<&Call, LiveError> {
        let mut calls = self.kept.iter_mut().flat_map(|reply| &mut reply.calls);
        let waiting = calls.find(|call| call.id == id && matches!(call.answer, Owed::Waiting));
        let call = waiting.ok_or_else(|| LiveError::UnknownCall(id.to_owned()))?;
        call.answer = answer;
        Ok(call)
    }

    /// Give the call `id` its result, to be taken by [`Self::due`].
    pub(crate) fn answer(&mut self, id: &str, output: String) -> Result<(), LiveError> {
        self.settle(id, Owed::Given(output)).map(drop)
    }

    /// The call `id` is answered as this is called: the name of its tool.
    pub(crate) fn take(&mut self, id: &str) -> Result<&str, LiveError> {
        self.settle(id, Owed::Done).map(|call| &*call.name)
    }

    /// The next result to send: one that was given, of a reply that ended.
    pub(crate) fn due(&mut self) -> Option<Due> {
        let mut ended = self.kept.iter_mut().filter(|reply| reply.ended());
        ended.find_map(|reply| {
            let given = |call: &&mut Call| matches!(call.answer, Owed::Given(_));
            let call = reply.calls.iter_mut().find(given)?;
            let Owed::Given(output) = std::mem::replace(&mut call.answer, Owed::Done) else {
                return None;
            };
            let (call, last) = (call.id.clone(), !reply.waits());
            Some(Due { call, output, last })
        })
    }

    /// How many chunks of audio were held back.
    pub(crate) fn held(&self) -> u64 {
        self.held
    }
}

/// `built` with the setup's extra fields merged over it, object by object.
pub(crate) fn merged(mut built: Value, extra: Option<Value>) -> Value {
    if let (Value::Object(lower), Some(Value::Object(upper))) = (&mut built, extra) {
        crate::json_utils::deep_merge(lower, upper);
    }
    built
}

/// Parse a live JSON frame directly into a borrowed typed object `T` without
/// building a `serde_json::Value` DOM tree. Valid non-object JSON (such as
/// `null` or `[]`) returns `Ok(None)` without allocating; invalid JSON fails
/// with the live JSON parse error.
pub(crate) fn parse_object<'a, T: Deserialize<'a>>(
    frame: &'a str,
) -> Result<Option<T>, ProviderError> {
    let err = |error| ProviderError::Response(format!("a live event that is not JSON: {error}"));
    if frame.trim_start().as_bytes().first() == Some(&b'{') {
        serde_json::from_str::<T>(frame).map(Some).map_err(err)
    } else {
        serde_json::from_str::<IgnoredAny>(frame)
            .map(|_| None)
            .map_err(err)
    }
}

/// Zero-copy borrowed JSON string field that ignores non-string JSON values
/// without allocating (matching `Value::as_str`).
#[derive(Default)]
pub(crate) struct OptStr<'a>(pub(crate) Option<Cow<'a, str>>);

impl<'a> OptStr<'a> {
    pub(crate) fn as_str(&self) -> &str {
        self.0.as_deref().unwrap_or_default()
    }

    pub(crate) fn as_option(&self) -> Option<&str> {
        self.0.as_deref()
    }

    pub(crate) fn into_owned(self) -> String {
        self.0.map(Cow::into_owned).unwrap_or_default()
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for OptStr<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrOrIgnore;
        impl<'de> Visitor<'de> for StrOrIgnore {
            type Value = OptStr<'de>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Borrowed(v))))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v.to_owned()))))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v))))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptStr(None))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptStr(None))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(OptStr(None))
            }
        }
        deserializer.deserialize_any(StrOrIgnore)
    }
}

/// Optional `u64` JSON field that ignores non-unsigned-integer values without
/// allocating (matching `Value::as_u64`).
#[derive(Default)]
pub(crate) struct OptU64(pub(crate) Option<u64>);

impl<'de> Deserialize<'de> for OptU64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct U64OrIgnore;
        impl<'de> Visitor<'de> for U64OrIgnore {
            type Value = OptU64;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(OptU64(Some(v)))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(OptU64(u64::try_from(v).ok()))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptU64(None))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptU64(None))
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(OptU64(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptU64(None))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptU64(None))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptU64(None))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(OptU64(None))
            }
        }
        deserializer.deserialize_any(U64OrIgnore)
    }
}

/// Optional `bool` JSON field that ignores non-boolean values without
/// allocating (matching `Value::as_bool`).
#[derive(Default)]
pub(crate) struct OptBool(pub(crate) bool);

impl<'de> Deserialize<'de> for OptBool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoolOrIgnore;
        impl<'de> Visitor<'de> for BoolOrIgnore {
            type Value = OptBool;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OptBool(v))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptBool(false))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptBool(false))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(OptBool(false))
            }
        }
        deserializer.deserialize_any(BoolOrIgnore)
    }
}

/// Optional nested JSON object that ignores non-object values without
/// allocating (matching `Value::pointer` through sub-objects).
pub(crate) struct OptObj<T>(pub(crate) Option<T>);

impl<T> Default for OptObj<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OptObj<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjOrIgnore<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjOrIgnore<T> {
            type Value = OptObj<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(|v| OptObj(Some(v)))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptObj(None))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptObj(None))
            }
        }
        deserializer.deserialize_any(ObjOrIgnore(std::marker::PhantomData))
    }
}

/// Optional JSON array storing 0 or 1 element inline on the stack (zero heap
/// allocation for single-element arrays such as Gemini `modelTurn.parts`),
/// ignoring non-array JSON values.
#[derive(Default)]
pub(crate) enum InlineList<T> {
    #[default]
    Empty,
    One(T),
    Many(Vec<T>),
}

impl<T> InlineList<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(item) => std::slice::from_ref(item),
            Self::Many(items) => items.as_slice(),
        }
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for InlineList<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ListOrIgnore<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for ListOrIgnore<T> {
            type Value = InlineList<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let Some(first) = seq.next_element::<T>()? else {
                    return Ok(InlineList::Empty);
                };
                let Some(second) = seq.next_element::<T>()? else {
                    return Ok(InlineList::One(first));
                };
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).saturating_add(2));
                items.push(first);
                items.push(second);
                while let Some(item) = seq.next_element::<T>()? {
                    items.push(item);
                }
                Ok(InlineList::Many(items))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(InlineList::Empty)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(InlineList::Empty)
            }
        }
        deserializer.deserialize_any(ListOrIgnore(std::marker::PhantomData))
    }
}

/// Audio out of a base64 field.
pub(crate) fn decode(field: &str) -> Result<Bytes, ProviderError> {
    let decoded = STANDARD.decode(field);
    let decoded =
        decoded.map_err(|_| ProviderError::Response("live audio that is not base64".into()))?;
    Ok(decoded.into())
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

/// Whether a session whose audio is on `route` takes `request` now. The
/// setup is the first frame, so before the session is `ready` only a close
/// and a frame of the wire's own track are taken.
pub(crate) fn admit(
    route: AudioRoute,
    ready: bool,
    request: &LiveRequest,
) -> Result<(), LiveError> {
    use AudioRoute::{Elsewhere, Events, Track};
    use LiveRequest::{Audio, Close, Cut, EndOfSpeech, Text, ToolResult};
    let why = match (ready, route, request) {
        (_, _, Close) | (_, Track, LiveRequest::Track(_)) => return Ok(()),
        (false, _, Audio(_) | EndOfSpeech | Text(_) | Cut { .. } | ToolResult { .. })
        | (false, Events | Elsewhere, LiveRequest::Track(_)) => return Err(LiveError::NotReady),
        (true, _, Text(_) | ToolResult { .. })
        | (true, Events, Audio(_))
        | (true, Events | Track, EndOfSpeech | Cut { .. }) => return Ok(()),
        (true, Events | Elsewhere, LiveRequest::Track(_)) => "this wire has no media track",
        (true, Track, Audio(_)) => "this wire carries the microphone on its media track",
        (true, Elsewhere, Audio(_) | EndOfSpeech | Cut { .. }) => {
            "a sideband hears and plays nothing: audio, turns and cuts are the call's"
        }
    };
    Err(LiveError::Unsupported(why))
}

/// Queue `event` on the control lane.
pub(crate) fn send<W: LiveWire>(
    out: &mut Tx<W, LiveEvent>,
    event: Value,
) -> Result<(), ProviderError> {
    out.send(LiveLane::Control, event.to_string())
}

/// Serialize `event` directly to JSON and queue it on the control lane without
/// allocating an intermediate `serde_json::Value`.
pub(crate) fn send_typed<W: LiveWire, T: Serialize>(
    out: &mut Tx<W, LiveEvent>,
    event: &T,
) -> Result<(), ProviderError> {
    let frame = serde_json::to_string(event).map_err(|error| {
        ProviderError::Response(format!("live event serialization failed: {error}"))
    })?;
    out.send(LiveLane::Control, frame)
}

/// Queue a pre-serialized microphone audio frame until [`MIC_STALE`] from `now`.
pub(crate) fn send_mic_frame<W: LiveWire>(
    out: &mut Tx<W, LiveEvent>,
    now: Duration,
    frame: String,
) -> Result<(), ProviderError> {
    let stale = now.saturating_add(MIC_STALE);
    out.send_until(LiveLane::Audio, frame, stale)
}

/// The link's close as the end of the session: a status other than a normal
/// end is told as an error first.
pub(crate) fn closed<P: Protocol>(close: Option<Close>, out: &mut Tx<P, LiveEvent>) -> Turn {
    if let Some(Close { code, reason }) = close.filter(|close| close.code != 1000) {
        out.emit(LiveEvent::Error(LiveError::Closed { code, reason }))?;
    }
    Ok(ControlFlow::Break(()))
}

#[cfg(test)]
pub(crate) mod tests;
