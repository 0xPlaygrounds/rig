//! Record and replay for two-way links. A link is recorded as the reply to
//! the request that opened it: `then.link`, a format number and one tape of
//! the connection's messages in both directions, in the order the session
//! saw them. Replay hands the session a taped socket whose sends are
//! compared with the tape and whose events come in tape order, in virtual
//! time that only [`Links::drive`] moves.
//!
//! The engine names no provider. What may be recorded, which sends cause
//! which events and what a send needs reach it as data, in [`LinkRules`].
//!
//! ```no_run
//! # use rig_cassette::http::{ProviderCassette, link::LinkRules};
//! # async fn cell(cassette: ProviderCassette, rules: LinkRules, live: impl rig_core::ws_client::WebSocketClientExt) {
//! let links = cassette.links(rules, live);
//! let (sockets, clock) = (links.clone(), links.clone());
//! links.drive(async move { /* open a session on `sockets`, timed by `clock` */ }).await;
//! cassette.finish().await;
//! # }
//! ```

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use axum::http;
use futures::future::{BoxFuture, Either};
use futures::{Sink, Stream};
use rig_core::http_client::{Error, NoBody, Request};
use rig_core::ws_client::{CloseFrame, ConnectOptions, Frame, WebSocket, WebSocketClientExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[cfg(test)]
use super::CassetteResponse;
use super::{
    CassetteError, CassetteInteraction, DirectRecorder, IncomingRequest, LinkFault, ReplayState,
    Unplayable, candidates, recorded_request, recorded_response,
};
use crate::lock;
use crate::scrub::{
    HeaderText, RequestBodyRef, Scrubber, decode_json, header_pairs, recordable_pairs,
};

mod media;
mod player;
use media::Media;
use player::{Due, Player};

/// What refuses to hold a message.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rule {
    BeforeSend,
    Classify,
    Layout,
    Media,
    MediaTooLarge,
    Payload,
    Unsafe,
    Binary,
    Control,
    DuplicateKey,
    JsonLimit,
    Transport,
}

impl Rule {
    /// The engine's own words for it, as the marks and refusals of a recording hold them.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::BeforeSend => "before_send",
            Self::Classify => "classify",
            Self::Layout => "layout",
            Self::Media => "media",
            Self::MediaTooLarge => "media too large",
            Self::Payload => "payload",
            Self::Unsafe => "unsafe",
            Self::Binary => "binary",
            Self::Control => "control",
            Self::DuplicateKey => "duplicate key",
            Self::JsonLimit => "json limit",
            Self::Transport => "transport error",
        }
    }
}

/// A tape that cannot be replayed or committed.
fn broken(detail: impl Into<std::borrow::Cow<'static, str>>) -> Unplayable {
    Unplayable::Link {
        detail: detail.into(),
    }
}

/// The format this engine writes, and the only one it reads.
const FORMAT: u32 = 1;

/// The most bytes a fixture that holds a link may have when recorded or committed.
pub const MAX_LINK_FIXTURE: usize = 262_144;

/// A link as the reply to the request that opened it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Link {
    pub(crate) v: u32,
    #[serde(flatten)]
    pub(crate) dial: Dial,
}

/// How a link's dial went. A key its case does not name is refused, and a null.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum Dial {
    /// Refused: the reply beside the link is the refusal, which came at this
    /// many microseconds since [`Links::drive`] began.
    Rejected { rejected_us: u64 },
    /// Accepted: the connection's messages, from its opening.
    Accepted { tape: Vec<Entry> },
}

/// Which way a tape entry went.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Dir {
    /// From this side.
    Up,
    /// From the peer or the transport.
    Down,
}

impl Dir {
    fn name(self) -> &'static str {
        match self {
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// One event of a connection: its direction, its time in whole microseconds
/// since [`Links::drive`] began, and what it was.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Entry {
    pub(crate) dir: Dir,
    pub(crate) us: u64,
    #[serde(flatten)]
    pub(crate) what: What,
}

/// What an entry holds: exactly one of `open`, `text`, `close` and `end`. A
/// key its case does not name is refused, and a null.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum What {
    /// The connection opened.
    Open { open: Open },
    /// A text message.
    Text {
        text: String,
        /// What each media field of `text` held, in place of its payload.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        media: Vec<Media>,
        /// The transport carried `text` as a binary message.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        binary: bool,
    },
    /// A close frame.
    Close { close: Closed },
    /// The stream ended with no close frame, after this side's close.
    End { end: Open },
}

/// The `{}` of an `open` and of an `end`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Open {}

/// A close: its code and reason, or `{}` with no status.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum Closed {
    Status { code: u16, reason: String },
    Bare {},
}

impl Entry {
    fn kind(&self) -> &'static str {
        match self.what {
            What::Open { .. } => "open",
            What::Text { .. } => "text",
            What::Close { .. } => "close",
            What::End { .. } => "end",
        }
    }

    /// The text of a message.
    pub(crate) fn text(&self) -> Option<&str> {
        match &self.what {
            What::Text { text, .. } => Some(text),
            What::Open { .. } | What::Close { .. } | What::End { .. } => None,
        }
    }

    /// Why this entry's `text` cannot be committed or replayed: a document
    /// the decode refuses, as recording does, a media descriptor that does
    /// not fit it, or a payload nobody declared.
    fn check_text(&self) -> std::result::Result<(), Unplayable> {
        let What::Text { text, media, .. } = &self.what else {
            return Ok(());
        };
        let message =
            document(text).map_err(|rule| broken(format!("a document with a {}", rule.name())))?;
        let Some(message) = message else {
            let plain = media.is_empty() && !media::payload(text);
            return plain
                .then_some(())
                .ok_or_else(|| broken("text that is not JSON holds media or a payload"));
        };
        media.iter().try_for_each(|item| item.check(&message))?;
        let mut places = media.iter().map(|item| &item.at);
        if places.any(|at| media.iter().filter(|item| item.at == *at).count() > 1) {
            return Err(broken("two media descriptors name one field"));
        }
        match media::undeclared(&message) {
            true => Err(broken("a message holds a payload no layout declared")),
            false => Ok(()),
        }
    }
}

impl Link {
    /// Why this link cannot be replayed or committed: an unknown format, a tape
    /// that does not begin with the connection's `open` or holds another, a
    /// time that goes back,
    /// closes other than at most one `up` and exactly one `down` (an `end`
    /// stands for the `down` one, as the last entry and only after the `up`
    /// one), an entry after its own side's close, media that does not fit
    /// its message, a document recording refuses, or an undeclared payload
    /// in a message or a close reason.
    pub(crate) fn check(&self) -> std::result::Result<(), Unplayable> {
        if self.v != FORMAT {
            return Err(broken(format!("link format {} is not {FORMAT}", self.v)));
        }
        let tape = match &self.dial {
            Dial::Rejected { .. } => return Ok(()),
            Dial::Accepted { tape } => tape,
        };
        let (mut last, mut up_closed, mut down_closed) = (0, false, false);
        for (index, entry) in tape.iter().enumerate() {
            let opens = matches!(entry.what, What::Open { .. });
            if opens != (index == 0) || (opens && entry.dir != Dir::Down) {
                return Err(broken(format!(
                    "entry {index}: entry 0, and only it, is the `down` `open`"
                )));
            }
            if entry.us < last {
                return Err(broken(format!("entry {index} goes back in time")));
            }
            let (closed, whose) = match entry.dir {
                Dir::Up => (&mut up_closed, "this side's"),
                Dir::Down => (&mut down_closed, "the peer's"),
            };
            if *closed {
                return Err(broken(format!("entry {index} comes after {whose} close")));
            }
            match &entry.what {
                What::Close { close } => {
                    // Read as recording holds a reason.
                    let reason = match close {
                        Closed::Status { reason, .. } => reason.as_str(),
                        Closed::Bare {} => "",
                    };
                    let json = document(reason).map_err(|rule| {
                        let rule = rule.name();
                        broken(format!("entry {index}: a close reason with a {rule}"))
                    })?;
                    if json.map_or_else(|| media::payload(reason), |json| media::undeclared(&json))
                    {
                        return Err(broken(format!(
                            "entry {index}: a close reason holds a payload"
                        )));
                    }
                    *closed = true;
                }
                What::End { .. } => {
                    if !(index + 1 == tape.len() && entry.dir == Dir::Down && up_closed) {
                        return Err(broken(format!(
                            "entry {index}: an `end` is the last entry, `down`, after this side's close"
                        )));
                    }
                    down_closed = true;
                }
                What::Text { binary: true, .. } if entry.dir != Dir::Down => {
                    return Err(broken(format!(
                        "entry {index}: only a `down` text is `binary`"
                    )));
                }
                What::Text { .. } | What::Open { .. } => {}
            }
            entry
                .check_text()
                .map_err(|why| broken(format!("entry {index}: {why}")))?;
            last = entry.us;
        }
        (!tape.is_empty() && down_closed).then_some(()).ok_or_else(|| {
            broken(
                "a tape holds its `open`, at most one `up` close and exactly one `down` close or \
                 `end`",
            )
        })
    }

    /// Scrub every message and close reason again: the peer's with `scrubber`,
    /// as the session's last scrub does once it knows every credential, and a
    /// send by what the link's sends name alone, the scrub replay repeats on one.
    pub(crate) fn scrub(&mut self, scrubber: &mut Scrubber) -> bool {
        let mut sends = Scrubber::default();
        let Dial::Accepted { tape } = &mut self.dial else {
            return false;
        };
        let mut changed = false;
        for entry in tape {
            let up = entry.dir == Dir::Up;
            let scrubber = if up { &mut sends } else { &mut *scrubber };
            if let What::Text { text, .. }
            | What::Close {
                close: Closed::Status { reason: text, .. },
            } = &mut entry.what
            {
                let next = scrubbed(scrubber, text, decode_json(text).ok());
                if next != *text {
                    *text = next;
                    changed = true;
                }
            }
        }
        changed
    }
}

/// `text` scrubbed, `json` being what it decodes to, if anything: the
/// scrubber learns every credential in the whole of it before it redacts
/// any part, field by field when it is JSON.
fn scrubbed(scrubber: &mut Scrubber, text: &str, json: Option<Value>) -> String {
    match json {
        Some(mut value) => {
            scrubber.scrub_json_value(None, &mut value);
            value.to_string()
        }
        None => {
            scrubber.learn_body(text);
            scrubber.scrub_text(text)
        }
    }
}

/// The gate: the only way text of a message or of a close reason is held, on
/// a tape or to be compared with one. It is [`scrubbed`], and text the
/// committed-fixture check refuses even then is not held at all. Nor is
/// text that holds a payload no layout declared as media.
fn held(
    scrubber: &mut Scrubber,
    text: &str,
    json: Option<Value>,
) -> std::result::Result<String, Rule> {
    let payload = json
        .as_ref()
        .map_or_else(|| media::payload(text), media::undeclared);
    let held = scrubbed(scrubber, text, json);
    let unsafe_ = super::artifact_safety_failures(std::path::Path::new(""), &held);
    match payload {
        true => Err(Rule::Payload),
        false => unsafe_.is_empty().then_some(held).ok_or(Rule::Unsafe),
    }
}

/// The kind of a frame, as a refusal names it.
fn kind(frame: &Frame) -> &'static str {
    match frame {
        Frame::Text(_) => "text",
        Frame::Binary(_) => "binary",
        Frame::Ping(_) => "ping",
        Frame::Pong(_) => "pong",
        Frame::Close(_) => "close",
    }
}

/// One message as the rules see it, from the one decode the capture shares.
pub enum Message<'a> {
    /// A text message that is JSON.
    Json(&'a Value),
    /// A text message that is not.
    Text(&'a str),
    /// A close, with its code and reason when it has a status.
    Close(Option<(u16, &'a str)>),
    /// The stream ended with no close frame.
    End,
}

/// The type of a kept field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    /// A string.
    String,
    /// A number.
    Number,
    /// A boolean.
    Bool,
    /// Null.
    Null,
    /// A string that is standard base64 of audio. It is never held: the
    /// entry keeps its length and whether it is all zeros.
    Media,
}

/// What is kept of a message of one kind.
#[derive(Clone, Copy, Debug)]
pub enum Layout {
    /// Every field, after the scrubber. For a close, its reason too. A
    /// message that holds a long base64 string is refused under it.
    Whole,
    /// These fields only, each by its JSON pointer (an array index is `*`, so
    /// no key may be) and type. A field, a list or an object outside the list
    /// refuses the message; the message itself, a list or object that holds
    /// nothing, does not. A close keeps its code, with `''` for its reason.
    Fields(&'static [(&'static str, Kind)]),
}

/// "The value at this JSON pointer is one of these strings", or, with no
/// strings, "this JSON pointer holds a value".
#[derive(Clone, Copy, Debug)]
pub struct Like {
    /// The JSON pointer.
    pub pointer: &'static str,
    /// The values. Empty: any value.
    pub values: &'static [&'static str],
}

impl Like {
    fn is(&self, message: &Value) -> bool {
        let value = message.pointer(self.pointer);
        let listed = value.and_then(Value::as_str);
        match self.values.is_empty() {
            true => value.is_some(),
            false => listed.is_some_and(|value| self.values.contains(&value)),
        }
    }
}

/// A wire's rules for its links, written once in its test support. The
/// first two are asked of what is recorded and of what a replay is sent, and
/// a refusal names the one that refused, not anything it returned; the last
/// two are replay's.
#[derive(Clone, Copy)]
pub struct LinkRules {
    /// Before a text message or a close goes to the live socket: `false`
    /// refuses the send, and it is not forwarded. On replay such a send
    /// matches no entry.
    pub before_send: fn(&Message<'_>) -> bool,
    /// For every message and close in both directions, before it is held:
    /// the layout it is held by. A kind with no layout is refused.
    pub classify: fn(Dir, &Message<'_>) -> Option<Layout>,
    /// The sends that cause what follows them: an event recorded after one
    /// is delivered only once that send was made. A close always is one.
    pub causes: &'static [Like],
    /// Pairs of a send and an event: such a send needs the nearest earlier
    /// such event, if there is one, to have been read, or is [`LinkFault::Early`].
    pub needs: &'static [(Like, Like)],
}

/// What the recorder holds of `frame`, or the engine's name for what refuses
/// it. The peer's ping or pong is not recorded, and this side's is refused.
/// The peer's binary message that is UTF-8 is held as text, marked. The
/// order is parse, `before_send`, `classify`, media, then [`held`], the rules
/// outside the scrubber's lock. The session's scrubber learns from a send,
/// which is then held, and judged once, by `sends`, the link's own. Replay
/// holds a send by this function too, with the link's own scrubber alone.
fn capture(
    rules: &LinkRules,
    (scrubber, sends): (&Mutex<Scrubber>, Option<&Mutex<Scrubber>>),
    dir: Dir,
    frame: &Frame,
) -> std::result::Result<Option<What>, Rule> {
    let layout = |message: &Message<'_>| {
        if dir == Dir::Up && !(rules.before_send)(message) {
            return Err(Rule::BeforeSend);
        }
        (rules.classify)(dir, message).ok_or(Rule::Classify)
    };
    let hold = |text: &str, json: Option<Value>| {
        if sends.is_some() {
            scrubbed(&mut lock(scrubber), text, json.clone());
        }
        held(&mut lock(sends.unwrap_or(scrubber)), text, json)
    };
    let (text, binary) = match frame {
        Frame::Ping(_) | Frame::Pong(_) if dir == Dir::Down => return Ok(None),
        Frame::Ping(_) | Frame::Pong(_) => return Err(Rule::Control),
        Frame::Binary(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) if dir == Dir::Down => (text, true),
            _ => return Err(Rule::Binary),
        },
        Frame::Close(close) => {
            let status = close
                .as_ref()
                .map(|close| (close.code, close.reason.as_str()));
            let layout = layout(&Message::Close(status))?;
            let close = match status {
                None => Closed::Bare {},
                Some((code, reason)) => {
                    // Even a discarded reason must pass the gate and teach the scrubber.
                    let mut reason = hold(reason, document(reason)?)?;
                    if matches!(layout, Layout::Fields(_)) {
                        reason = String::new();
                    }
                    Closed::Status { code, reason }
                }
            };
            return Ok(Some(What::Close { close }));
        }
        Frame::Text(text) => (text.as_str(), false),
    };
    let mut json = document(text)?;
    let message = json.as_ref().map_or(Message::Text(text), Message::Json);
    let media = match (layout(&message)?, &mut json) {
        (Layout::Whole, _) => Vec::new(),
        (Layout::Fields(kept), Some(json)) => described(json, kept)?,
        (Layout::Fields(_), None) => return Err(Rule::Layout),
    };
    let text = hold(text, json)?;
    Ok(Some(What::Text {
        text,
        media,
        binary,
    }))
}

/// What a text message is to a link: `None`, plain text, unless it is one
/// complete JSON document by a syntax check that builds no value and has no
/// limit. A document is then decoded, and one that repeats a key or that the
/// decode cannot hold is refused, by the name of which.
fn document(text: &str) -> std::result::Result<Option<Value>, Rule> {
    match decode_json(text) {
        Ok(json) => Ok(Some(json)),
        Err(_) if serde_json::from_str::<serde::de::IgnoredAny>(text).is_err() => Ok(None),
        Err(crate::scrub::JsonFailure::DuplicateKey) => Err(Rule::DuplicateKey),
        Err(crate::scrub::JsonFailure::Invalid) => Err(Rule::JsonLimit),
    }
}

/// Check `message` against the fields `kept` lists, and take each media
/// field out of it: its descriptor is returned and `""` is left in its place.
fn described(message: &mut Value, kept: &[(&str, Kind)]) -> std::result::Result<Vec<Media>, Rule> {
    let mut media = Vec::new();
    let mut at = (String::new(), String::new());
    fields(message, &mut at, kept, &mut media)?;
    Ok(media)
}

/// Refuse what `kept` does not list at `at`: a field with its type, or a
/// list or object over none that is not the message itself. `at` is the
/// place twice: as the layout names it, a list's step `*`, and as the message
/// has it.
fn fields(
    value: &mut Value,
    at: &mut (String, String),
    kept: &[(&str, Kind)],
    media: &mut Vec<Media>,
) -> std::result::Result<(), Rule> {
    let kind = match value {
        Value::Object(_) | Value::Array(_) => None,
        Value::String(_) => Some(Kind::String),
        Value::Number(_) => Some(Kind::Number),
        Value::Bool(_) => Some(Kind::Bool),
        Value::Null => Some(Kind::Null),
    };
    let listed =
        |(pointer, listed): &&(&str, Kind)| match (kind, pointer.strip_prefix(at.0.as_str())) {
            (Some(Kind::String), Some("")) => matches!(listed, Kind::String | Kind::Media),
            (Some(kind), Some("")) => *listed == kind,
            (None, Some(under)) => under.starts_with('/'),
            _ => false,
        };
    let found = kept.iter().find(listed);
    if !(found.is_some() || (kind.is_none() && at.0.is_empty())) {
        return Err(Rule::Layout);
    }
    if let (Some((_, Kind::Media)), Value::String(field)) = (found, &mut *value) {
        media.push(Media::describe(&at.1, field)?);
        field.clear();
        return Ok(());
    }
    let mut under = |key: &str, step: &str, value: &mut Value| {
        let lengths = (at.0.len(), at.1.len());
        at.0.push('/');
        at.0.push_str(key);
        at.1.push('/');
        at.1.push_str(step);
        let checked = fields(value, at, kept, media);
        at.0.truncate(lengths.0);
        at.1.truncate(lengths.1);
        checked
    };
    match value {
        // A key is one escaped step of a pointer, and `*` is a list's step only.
        Value::Object(object) => {
            object
                .iter_mut()
                .try_for_each(|(key, value)| match key.as_str() {
                    "*" => Err(Rule::Layout),
                    key => {
                        let key = key.replace('~', "~0").replace('/', "~1");
                        under(&key, &key, value)
                    }
                })
        }
        Value::Array(array) => {
            let mut items = array.iter_mut().enumerate();
            items.try_for_each(|(index, value)| under("*", &index.to_string(), value))
        }
        _ => Ok(()),
    }
}

/// The links of one cassette session: its sockets, its clock and its driver.
/// As a websocket backend, recording dials the real upstream origin, whatever
/// host the request names, and copies each message to the tape through the
/// rules, and replay returns taped sockets. As the clock of `LinkSession::turn`,
/// `LinkSession::close` and the time given to `LinkSession::command`, it is wall time
/// while recording and virtual time on replay, both from the start of the
/// first [`Self::drive`].
#[derive(Clone)]
pub struct Links(Arc<Shared>);

struct Shared {
    rules: LinkRules,
    path: std::path::PathBuf,
    mode: Mode,
}

enum Mode {
    Record {
        recorder: DirectRecorder,
        live: Box<
            dyn Fn(Request<NoBody>, ConnectOptions) -> BoxFuture<'static, Result<WebSocket, Error>>
                + Send
                + Sync,
        >,
        /// The start of [`Links::drive`]: time zero.
        zero: OnceLock<Instant>,
    },
    Replay {
        state: Arc<tokio::sync::Mutex<ReplayState>>,
        deck: Arc<Mutex<Deck>>,
    },
}

impl super::ProviderCassette {
    /// The session's links, under a wire's `rules`. `live` is the backend a
    /// recording dials the provider with; replay never calls it.
    pub fn links(&self, rules: LinkRules, live: impl WebSocketClientExt) -> Links {
        let mode = match &self.server {
            super::CassetteServer::Replay(server) => Mode::Replay {
                state: server.state.clone(),
                deck: server.links.clone(),
            },
            super::CassetteServer::Recording(session) => Mode::Record {
                recorder: session.recorder.clone(),
                live: Box::new(move |request, options| {
                    let live = live.clone();
                    Box::pin(async move { live.connect(request, options).await })
                }),
                zero: OnceLock::new(),
            },
        };
        let path = self.cassette_path.clone();
        Links(Arc::new(Shared { rules, path, mode }))
    }
}

impl Links {
    /// Run `body`, which holds every session on these links and all their
    /// waits, and makes no HTTP call. Call it once for a cassette session:
    /// the first call's start is time zero. Recording
    /// awaits it. Replay polls it, and whenever it is pending and nothing
    /// woke it, makes the earliest thing happen: the next entry a tape may
    /// deliver, or the earliest timer of the clock. Panics with
    /// [`LinkFault::Stalled`] when nothing can.
    #[allow(clippy::panic)]
    pub async fn drive<F: Future>(&self, body: F) -> F::Output {
        self.try_drive(body)
            .await
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Self::drive`] without panicking.
    pub async fn try_drive<F: Future>(
        &self,
        body: F,
    ) -> std::result::Result<F::Output, CassetteError> {
        let deck = match &self.0.mode {
            Mode::Record { zero, .. } => {
                zero.get_or_init(Instant::now);
                return Ok(body.await);
            }
            Mode::Replay { deck, .. } => deck,
        };
        let mut body = std::pin::pin!(body);
        let woken = Arc::new(Woken(AtomicBool::new(false)));
        let waker = Waker::from(woken.clone());
        loop {
            woken.0.store(false, Ordering::SeqCst);
            lock(deck).driving = true;
            let polled = body.as_mut().poll(&mut Context::from_waker(&waker));
            lock(deck).driving = false;
            if let Poll::Ready(output) = polled {
                return Ok(output);
            }
            // A body that woke itself is polled again. Otherwise nothing
            // can run until something happens.
            if !woken.0.load(Ordering::SeqCst) {
                let path = || self.0.path.clone();
                let happened = lock(deck).happen();
                happened.map_err(|fault| CassetteError::Link {
                    path: path(),
                    fault,
                })?;
            }
        }
    }
}

/// Whether the body was woken since its poll began.
struct Woken(AtomicBool);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Replay's state for every link of a session: virtual time, the tapes, the
/// timers, and the failures kept for `finish`.
#[derive(Default)]
pub(crate) struct Deck {
    /// Virtual microseconds since the driver began.
    now: u64,
    /// Whether the driver is polling the body.
    driving: bool,
    players: Vec<(Player, Option<Waker>)>,
    /// The timers of the link clock that have not fired, by their virtual
    /// microseconds and then the order they were registered in.
    timers: std::collections::BTreeMap<(u64, u64), Option<Waker>>,
    registered: u64,
    first_fault: Option<LinkFault>,
}

impl Deck {
    /// Make the earliest happening happen, one at a time: a tape's next
    /// entry before a timer at the same instant, and two timers in the
    /// order they were registered.
    fn happen(&mut self) -> std::result::Result<(), LinkFault> {
        let now = self.now;
        let players = self.players.iter_mut().enumerate();
        let entries = players.filter_map(|(slot, (player, waiter))| match player.due() {
            Due::At(_, us) => Some(((us.max(now), slot), player, waiter)),
            Due::Blocked { .. } | Due::Done => None,
        });
        let entry = entries.min_by_key(|(at, ..)| *at);
        let timer = self.timers.first_key_value().map(|(timer, _)| *timer);
        let timer_at = timer.map(|(at, _)| at.max(now));
        let entry = entry.filter(|((at, _), ..)| timer_at.is_none_or(|timer| *at <= timer));
        let waiter = if let Some(((at, _), player, waiter)) = entry {
            self.now = at;
            player.release();
            waiter.take()
        } else if let Some(timer) = timer {
            self.now = timer.0.max(now);
            self.timers.remove(&timer).flatten()
        } else {
            return Err(self.stalled());
        };
        waiter.into_iter().for_each(Waker::wake);
        Ok(())
    }

    /// Nothing can run: the entry the tapes wait for and the send that holds it back.
    fn stalled(&self) -> LinkFault {
        let mut players = self.players.iter();
        LinkFault::Stalled(players.find_map(|(player, _)| match player.due() {
            Due::Blocked { waits, by } => Some((player.place(waits), player.place(by))),
            Due::At(..) | Due::Done => None,
        }))
    }

    /// Keep `fault` for `finish` and the drop guard, and fail the call with its text.
    fn fault(&mut self, fault: LinkFault) -> Error {
        let failed = Error::permanent(std::io::Error::other(fault.to_string()));
        self.first_fault.get_or_insert(fault);
        failed
    }

    /// The first failure a link kept, or the entries no session played (R4).
    pub(crate) fn finish(
        &mut self,
        path: &std::path::Path,
    ) -> std::result::Result<(), CassetteError> {
        let fault = self.first_fault.take().unwrap_or_else(|| {
            LinkFault::Unplayed(
                self.players
                    .iter()
                    .flat_map(|(player, _)| player.unplayed())
                    .collect(),
            )
        });
        if matches!(&fault, LinkFault::Unplayed(entries) if entries.is_empty()) {
            return Ok(());
        }
        let path = path.to_path_buf();
        Err(CassetteError::Link { path, fault })
    }
}

impl rig_core::session::Clock for Links {
    fn now(&self) -> Duration {
        match &self.0.mode {
            Mode::Record { zero, .. } => zero.get().map_or(Duration::ZERO, Instant::elapsed),
            Mode::Replay { deck, .. } => Duration::from_micros(lock(deck).now),
        }
    }

    fn wait_until(&self, at: Duration) -> BoxFuture<'static, ()> {
        match &self.0.mode {
            Mode::Record { .. } => Box::pin(tokio::time::sleep(at.saturating_sub(self.now()))),
            Mode::Replay { deck, .. } => {
                // A time the virtual clock cannot reach never comes.
                let Ok(at) = u64::try_from(at.as_nanos().div_ceil(1_000)) else {
                    return Box::pin(std::future::pending());
                };
                let mut held = lock(deck);
                held.registered += 1;
                let key = (at, held.registered);
                held.timers.insert(key, None);
                let deck = deck.clone();
                Box::pin(Timer { deck, key })
            }
        }
    }
}

/// A timer of replay's virtual clock, registered until it is dropped.
struct Timer {
    deck: Arc<Mutex<Deck>>,
    key: (u64, u64),
}

impl Future for Timer {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut deck = lock(&self.deck);
        if !deck.driving {
            // A timer cannot fail: the fault is kept, and it completes at once.
            let fault = LinkFault::Undriven("a timer of the link clock");
            deck.first_fault.get_or_insert(fault);
            return Poll::Ready(());
        }
        // Ready once the driver fired it: one happening at a time.
        match deck.timers.get_mut(&self.key) {
            Some(waiter) => {
                *waiter = Some(cx.waker().clone());
                Poll::Pending
            }
            None => Poll::Ready(()),
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        lock(&self.deck).timers.remove(&self.key);
    }
}

impl WebSocketClientExt for Links {
    async fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket, Error> {
        let links = self;
        match &links.0.mode {
            Mode::Record {
                recorder,
                live,
                zero,
            } => record(links, recorder, live, zero, request, options).await,
            Mode::Replay { state, deck } => replay(links, state, deck, request, options).await,
        }
    }
}

/// Replay a dial: it matches only an interaction with `then.link`, by the
/// request line, under the cell's ordered or unordered policy.
async fn replay(
    links: &Links,
    state: &tokio::sync::Mutex<ReplayState>,
    deck: &Arc<Mutex<Deck>>,
    request: Request<NoBody>,
    options: ConnectOptions,
) -> Result<WebSocket, Error> {
    use rig_core::session::Clock;
    let (parts, _) = request.into_parts();
    let dial = IncomingRequest {
        method: parts.method,
        uri: parts.uri,
        headers: parts.headers,
        body: Default::default(),
        context: Default::default(),
        normalized: Default::default(),
    };
    let (index, link, reply) = {
        let mut state = state.lock().await;
        let index = candidates(state.policy, &state.interactions, &dial, |reply| {
            reply.dial.is_some()
        })
        .next()
        .map(|(index, _)| index);
        let found = index.and_then(|index| {
            let mut reply = state.interactions.get_mut(index)?.reply.take()?;
            Some((index, reply.dial.take()?, reply))
        });
        let Some((index, link, reply)) = found else {
            // The dial's request line is not named: no fixture vouches for it.
            let unnamed = "a dial matches no unplayed interaction that holds a link";
            return Err(missed(&mut state, unnamed.to_owned()));
        };
        if reply.withheld.is_some() {
            // Refused as an HTTP exchange recorded without a body is.
            let bodiless = format!("interaction {index}, a dial, was recorded without a body");
            return Err(missed(&mut state, bodiless));
        }
        // An `end` is a tape's only where the wire's rules keep one.
        let ended =
            |tape: &[Entry]| matches!(tape.last().map(|it| &it.what), Some(What::End { .. }));
        let ends = matches!(&link, Dial::Accepted { tape } if ended(tape));
        if ends && (links.0.rules.classify)(Dir::Down, &Message::End).is_none() {
            let ended = "the tape ends with an `end`, which this wire's rules do not keep";
            return Err(missed(&mut state, ended.to_owned()));
        }
        (index, link, reply)
    };
    let scrubber = dial
        .context
        .into_inner()
        .unwrap_or_else(|| Scrubber::for_request(&dial.uri.to_string(), &dial.headers));
    // The reply comes when it came: a refusal at its time, and the socket
    // when its tape's `open` is due. Either is before a timeout at its instant.
    let opening = match link {
        Dial::Rejected { rejected_us } => Err(links.wait_until(Duration::from_micros(rejected_us))),
        Dial::Accepted { tape } => Ok(tape),
    };
    let dialled = async {
        let tape = match opening {
            Ok(tape) => tape,
            Err(refused) => {
                refused.await;
                let body = String::from_utf8_lossy(&reply.body).into_owned();
                return Err(Error::non_success_with_details(
                    reply.status,
                    reply.headers,
                    body,
                ));
            }
        };
        let slot = {
            let mut deck = lock(deck);
            let player = Player::new(index, tape, links.0.rules, scrubber);
            deck.players.push((player, None));
            deck.players.len() - 1
        };
        let mut taped = Taped {
            deck: deck.clone(),
            slot,
            opening: true,
        };
        if let Some(open) = std::future::poll_fn(|cx| taped.read(cx)).await {
            open?;
        }
        taped.opening = false;
        Ok(WebSocket {
            status: reply.status,
            headers: reply.headers,
            sink: Box::pin(taped.clone()),
            stream: Box::pin(futures::stream::poll_fn(move |cx| taped.read(cx))),
        })
    };
    let Some(within) = options.timeout else {
        return dialled.await;
    };
    let late = links.wait_until(links.now().saturating_add(within));
    match futures::future::select(std::pin::pin!(dialled), late).await {
        Either::Left((dialled, _)) => dialled,
        Either::Right(_) => {
            let late = format!("timed out connecting the websocket after {within:?}");
            Err(Error::transient(std::io::Error::other(late)))
        }
    }
}

/// A dial replay refuses: a miss, which the session does not finish past.
fn missed(state: &mut ReplayState, diagnostic: String) -> Error {
    let refused = Error::permanent(std::io::Error::other(diagnostic.clone()));
    state.misses.push(diagnostic);
    refused
}

/// Both halves of a taped socket.
#[derive(Clone)]
struct Taped {
    deck: Arc<Mutex<Deck>>,
    slot: usize,
    /// The dial owns the only handle until it receives `open`.
    opening: bool,
}

impl Drop for Taped {
    fn drop(&mut self) {
        if self.opening
            && let Some((player, waiter)) = lock(&self.deck).players.get_mut(self.slot)
        {
            player.cancel();
            *waiter = None;
        }
    }
}

/// R1 and R6, driven or not. Always ready, and closing it matches nothing.
impl Sink<Frame> for Taped {
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(self: Pin<&mut Self>, frame: Frame) -> Result<(), Error> {
        let mut deck = lock(&self.deck);
        let played = match deck.players.get_mut(self.slot) {
            Some((player, _)) => player.send(&frame),
            None => Err(LinkFault::Undriven("a tape")),
        };
        played.map_err(|fault| deck.fault(fault))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }

    fn poll_close(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }
}

/// R2 and R3: the entries the driver released, in tape order.
impl Taped {
    fn read(&self, cx: &mut Context<'_>) -> Poll<Option<Result<Frame, Error>>> {
        let mut deck = lock(&self.deck);
        if !deck.driving {
            let fault = deck.fault(LinkFault::Undriven("a taped socket"));
            return Poll::Ready(Some(Err(fault)));
        }
        let Some((player, waiter)) = deck.players.get_mut(self.slot) else {
            return Poll::Ready(None);
        };
        let (index, what) = match player.take() {
            Ok(Some(entry)) => entry,
            Ok(None) => return Poll::Ready(None),
            Err(()) => {
                *waiter = Some(cx.waker().clone());
                return Poll::Pending;
            }
        };
        let frame = match what {
            // The dial consumes `open` before handing out the stream.
            What::Open { .. } | What::End { .. } => return Poll::Ready(None),
            What::Text {
                text,
                media,
                binary,
            } => {
                let text = media::rebuild(text, media).map_err(|why| {
                    Error::permanent(std::io::Error::other(format!("entry {index}: {why}")))
                })?;
                if *binary {
                    Frame::Binary(text.into())
                } else {
                    Frame::Text(text)
                }
            }
            What::Close {
                close: Closed::Status { code, reason },
            } => Frame::Close(Some(CloseFrame {
                code: *code,
                reason: reason.clone(),
            })),
            What::Close {
                close: Closed::Bare {},
            } => Frame::Close(None),
        };
        Poll::Ready(Some(Ok(frame)))
    }
}

/// Record a dial. It takes its place among the session's exchanges when it
/// starts, and its interaction is kept when the link ends.
async fn record(
    links: &Links,
    recorder: &DirectRecorder,
    live: &(
         dyn Fn(Request<NoBody>, ConnectOptions) -> BoxFuture<'static, Result<WebSocket, Error>>
             + Send
             + Sync
     ),
    zero: &OnceLock<Instant>,
    mut request: Request<NoBody>,
    options: ConnectOptions,
) -> Result<WebSocket, Error> {
    let invalid =
        |error: &dyn std::fmt::Display| Error::permanent(std::io::Error::other(error.to_string()));
    // The upstream origin, with the request's own path and query.
    let mut uri = url::Url::parse(&recorder.ledger.origin).map_err(|error| invalid(&error))?;
    let secure = uri.scheme() == "https" || uri.scheme() == "wss";
    uri.set_scheme(if secure { "wss" } else { "ws" })
        .map_err(|()| invalid(&"an upstream origin with no websocket form"))?;
    uri.set_path(request.uri().path());
    uri.set_query(request.uri().query());
    *request.uri_mut() = uri.as_str().parse().map_err(|error| invalid(&error))?;
    let number = recorder.next_number();
    recorder.mark(number, None, &["dialled"]);
    let refused = |why: &'static str| {
        recorder.refuse(why.to_owned());
        Err(invalid(&why))
    };
    if !readable(request.headers()) {
        return refused(UNREADABLE);
    }
    // The method and a query's names are recorded as they are, so neither may
    // hold a credential the dial taught the scrubber.
    let named = uri.query_pairs().map(|(name, _)| name.into_owned());
    let mut named = named.chain([request.method().to_string()]);
    let named = {
        let mut scrubber = lock(&recorder.scrubber);
        scrubber.learn_request(uri.as_str(), header_pairs(request.headers()));
        named.any(|name| scrubber.scrub_text(&name) != name)
    };
    if named {
        return refused(NAMED);
    }
    recorder.exchange_opened();
    let dialling = Dialling(recorder, number);
    let sends = Scrubber::for_request(uri.as_str(), request.headers()).into();
    let headers = recordable_pairs(header_pairs(request.headers()));
    let when = recorded_request(request.method().as_str(), uri.as_str(), headers, b"");
    let dialled = live(request, options).await;
    std::mem::forget(dialling);
    let (status, headers, rejection) = match &dialled {
        Ok(socket) => (socket.status, &socket.headers, None),
        Err(Error::InvalidStatusCodeWithDetails {
            status,
            headers,
            body,
        }) => (*status, headers, Some(body.as_str())),
        Err(_) => {
            recorder.refuse(format!("the dial of exchange {number} got no reply"));
            recorder.exchange_closed();
            return dialled.map_err(withheld);
        }
    };
    // Even a refused reply must teach the scrubber.
    {
        let mut scrubber = lock(&recorder.scrubber);
        scrubber.learn_request("", header_pairs(headers));
        scrubber.learn_body(rejection.unwrap_or_default());
    }
    if !readable(headers) {
        recorder.refuse(UNREADABLE.to_owned());
        recorder.exchange_closed();
        return Err(dialled.err().unwrap_or_else(|| invalid(&UNREADABLE)));
    }
    let reply = |body: &str| {
        let headers = recordable_pairs(header_pairs(headers));
        let then = recorded_response(status.as_u16(), headers, body.as_bytes());
        CassetteInteraction { when, then }
    };
    if let Some(body) = rejection {
        let rejected_us = since(*zero.get_or_init(Instant::now));
        let mut scrubber = lock(&recorder.scrubber);
        let empty = RequestBodyRef::Bytes(b"");
        let raw = Some(body.as_bytes());
        let prepared =
            scrubber.prepare_exchange_with_headers("", [], empty, header_pairs(headers), raw);
        let withheld = prepared.response_withheld().cloned();
        let bytes = prepared
            .response_body
            .filter(|_| withheld.is_none())
            .map(|body| scrubber.scrub_prepared(body));
        let mut kept = reply(&String::from_utf8_lossy(
            bytes.as_deref().unwrap_or_default(),
        ));
        kept.then.link = Some(Link {
            v: FORMAT,
            dial: Dial::Rejected { rejected_us },
        });
        if withheld.is_some() {
            (kept.then.body, kept.then.withheld) = (None, withheld);
        }
        drop(scrubber);
        recorder.keep(number, kept);
        recorder.exchange_closed();
        return dialled;
    }
    let taping = Arc::new(Taping {
        recorder: recorder.clone(),
        rules: links.0.rules,
        zero: *zero.get_or_init(Instant::now),
        number,
        accepted: Some(reply("")),
        sends,
        held: Mutex::default(),
    });
    let socket = dialled?;
    let open = What::Open { open: Open {} };
    taping.hold(Dir::Down, "open", Ok(Some(open)));
    let sink = Box::pin(Recording {
        half: socket.sink,
        taping: taping.clone(),
    });
    let stream = Box::pin(Recording {
        half: socket.stream,
        taping,
    });
    Ok(WebSocket {
        status: socket.status,
        headers: socket.headers,
        sink,
        stream,
    })
}

const NAMED: &str = "a credential of a dial is its method or a query's name";

/// [`NAMED`], when it is so of a kept dial by what the scrubber knows once
/// the pass is over: a dial is checked before any message taught it.
pub(super) fn named(recorder: &DirectRecorder) -> Option<&'static str> {
    let named: Vec<_> = {
        let kept = lock(&recorder.interactions);
        let dials = kept.iter().filter(|(_, kept)| kept.then.link.is_some());
        let names = dials.flat_map(|(_, dial)| {
            let names = dial.when.query_param.iter().map(|pair| pair.name.clone());
            names.chain([dial.when.method.clone()])
        });
        names.collect()
    };
    let mut scrubber = lock(&recorder.scrubber);
    let named = named.iter().any(|name| scrubber.scrub_text(name) != *name);
    named.then_some(NAMED)
}

/// Whole microseconds since `zero`, the start of [`Links::drive`].
fn since(zero: Instant) -> u64 {
    u64::try_from(zero.elapsed().as_micros()).unwrap_or(u64::MAX)
}

const UNREADABLE: &str = "a header of a dial or of its reply is not UTF-8";

/// Whether every value is text, so that the scrubber learned it and it is recorded whole.
fn readable(headers: &http::HeaderMap) -> bool {
    header_pairs(headers).all(|(_, value)| matches!(value, HeaderText::Utf8(_)))
}

/// A live socket's failure as a recording session gets it: its kind, and
/// none of its text, which no scrubber read.
fn withheld(error: Error) -> Error {
    let text = std::io::Error::other("the live socket failed; a recording withholds why");
    match error {
        Error::StreamEnded => Error::StreamEnded,
        Error::Transient(_) => Error::transient(text),
        _ => Error::permanent(text),
    }
}

/// A dial under way: dropped unanswered, it is refused and no longer an open exchange.
struct Dialling<'a>(&'a DirectRecorder, u64);

impl Drop for Dialling<'_> {
    fn drop(&mut self) {
        let dropped = format!("the dial of exchange {} was dropped unanswered", self.1);
        self.0.refuse(dropped);
        self.0.exchange_closed();
    }
}

/// One recorded link: its tape so far, and why it is refused.
struct Taping {
    recorder: DirectRecorder,
    rules: LinkRules,
    zero: Instant,
    number: u64,
    /// The dial and its reply, with no link yet.
    accepted: Option<CassetteInteraction>,
    /// What replay's scrubber will know: the dial, and what was sent.
    sends: Mutex<Scrubber>,
    held: Mutex<Held>,
}

#[derive(Default)]
struct Held {
    tape: Vec<Entry>,
    /// Entries reached but not kept.
    refused: usize,
}

impl Taping {
    /// Stamp and hold what [`capture`] made of a frame of `kind`, or mark what refused it.
    fn hold(
        &self,
        dir: Dir,
        kind: &'static str,
        captured: std::result::Result<Option<What>, Rule>,
    ) {
        let mut held = lock(&self.held);
        let place = (self.number, Some(held.tape.len() + held.refused));
        match captured {
            Ok(None) => {}
            Ok(Some(what)) => {
                let us = since(self.zero);
                self.recorder.mark(place.0, place.1, &[dir.name(), kind]);
                held.tape.push(Entry { dir, us, what });
            }
            Err(rule) => {
                let refused = [dir.name(), kind, "refused by", rule.name()];
                self.recorder.mark(place.0, place.1, &refused);
                held.refused += 1;
            }
        }
    }

    /// The stream ended: hold `end` unless the peer's close was read or an
    /// `end` is held, in which case the tape is whole without it.
    fn end(&self, end: std::result::Result<Option<What>, Rule>) {
        let closed = |entry: &Entry| {
            entry.dir == Dir::Down && matches!(entry.what, What::Close { .. } | What::End { .. })
        };
        if !lock(&self.held).tape.iter().any(closed) {
            self.hold(Dir::Down, "end", end);
        }
    }

    /// Capture `frame` through the rules, before it is forwarded or read on.
    fn capture(&self, dir: Dir, frame: &Frame) -> std::result::Result<Option<What>, Rule> {
        let sends = (dir == Dir::Up).then_some(&self.sends);
        capture(&self.rules, (&self.recorder.scrubber, sends), dir, frame)
    }

    /// A write the live socket failed refuses the recording.
    fn wrote(&self, wrote: Poll<Result<(), Error>>) -> Poll<Result<(), Error>> {
        if matches!(wrote, Poll::Ready(Err(_))) {
            self.hold(Dir::Up, "error", Err(Rule::Transport));
        }
        wrote.map_err(withheld)
    }
}

/// The link ended: both halves are gone. A tape that is whole becomes the
/// interaction. A refused or incomplete one leaves its marks, and nothing
/// of its dial or its payload.
impl Drop for Taping {
    fn drop(&mut self) {
        let Held { tape, refused } = std::mem::take(&mut *lock(&self.held));
        let link = Link {
            v: FORMAT,
            dial: Dial::Accepted { tape },
        };
        match (link.check(), self.accepted.take()) {
            (Ok(()), Some(mut interaction)) if refused == 0 => {
                interaction.then.link = Some(link);
                self.recorder.keep(self.number, interaction);
            }
            (checked, _) => {
                let why = checked.err().map_or_else(
                    || "a rule refused a message".to_owned(),
                    |why| why.to_string(),
                );
                self.recorder.refuse(format!(
                    "the link of exchange {} was not recorded: {why}",
                    self.number
                ));
            }
        }
        self.recorder.exchange_closed();
    }
}

/// One half of a live socket, copied to the tape as the session uses it.
struct Recording<H> {
    half: H,
    taping: Arc<Taping>,
}

impl Sink<Frame> for Recording<Pin<Box<dyn Sink<Frame, Error = Error> + Send>>> {
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_ready(cx))
    }

    /// A refused frame is not forwarded, and one the socket did not take is not held.
    fn start_send(mut self: Pin<&mut Self>, frame: Frame) -> Result<(), Error> {
        let (kind, captured) = (kind(&frame), self.taping.capture(Dir::Up, &frame));
        let sent = match captured {
            Ok(_) => self.half.as_mut().start_send(frame).map_err(withheld),
            Err(rule) => {
                let refused = format!("the recorder's `{}` refused a message", rule.name());
                Err(Error::permanent(std::io::Error::other(refused)))
            }
        };
        let taken =
            captured.and_then(|entry| sent.as_ref().map(|()| entry).map_err(|_| Rule::Transport));
        self.taping.hold(Dir::Up, kind, taken);
        sent
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_flush(cx))
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_close(cx))
    }
}

impl Stream for Recording<Pin<Box<dyn Stream<Item = Result<Frame, Error>> + Send>>> {
    type Item = Result<Frame, Error>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame, Error>>> {
        let next = std::task::ready!(self.half.as_mut().poll_next(cx));
        let next = next.map(|next| next.map_err(withheld));
        // What the peer sent is the session's to read: a refusal fails the recording, not the read.
        match &next {
            Some(Ok(frame)) => {
                let captured = self.taping.capture(Dir::Down, frame);
                self.taping.hold(Dir::Down, kind(frame), captured);
            }
            Some(Err(_)) => self.taping.hold(Dir::Down, "error", Err(Rule::Transport)),
            // The stream ended. With no close frame read, that is an entry
            // of its own where the rules keep one.
            None => {
                let ended = (self.taping.rules.classify)(Dir::Down, &Message::End);
                let end = What::End { end: Open {} };
                self.taping
                    .end(ended.map(|_| Some(end)).ok_or(Rule::Classify));
            }
        };
        Poll::Ready(next)
    }
}

#[cfg(test)]
mod tests;
