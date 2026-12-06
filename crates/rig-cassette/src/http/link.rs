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
//! let (sockets, clock) = (links.sockets(), links.clock());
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
use rig_core::http_client::{Error, NoBody, Request, Result};
use rig_core::ws_client::{
    CloseFrame, ConnectOptions, Frame, FrameSink, WebSocket, WebSocketClientExt,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    CassetteError, CassetteInteraction, CassetteResponse, DirectRecorder, IncomingRequest,
    ReplayBody, ReplayMiss, ReplayState, recorded_request, recorded_response, request_line_matches,
    unplayed_matching_index,
};
use crate::lock;
use crate::scrub::{RequestBodyRef, Scrubber, decode_json, header_pairs};

mod media;
mod player;
use media::Media;
use player::{Due, Player, Sent};

/// The format this engine writes, and the only one it reads.
const FORMAT: u32 = 1;

/// The most bytes a fixture that holds a link may have when recorded or committed.
pub const MAX_LINK_FIXTURE: usize = 262_144;

/// A link as the reply to the request that opened it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Link {
    pub(crate) v: u32,
    /// An accepted dial's messages, from the connection's opening.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tape: Vec<Entry>,
    /// The dial was refused: the reply beside this is the refusal, which
    /// came at this many microseconds since [`Links::drive`] began.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) rejected_us: Option<u64>,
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
/// since [`Links::drive`] began, and exactly one of `open`, `text`, `close`,
/// `end`. A `text` may also hold `media` and `binary`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entry {
    pub(crate) dir: Dir,
    pub(crate) us: u64,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) open: Option<Open>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) text: Option<String>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) close: Option<Closed>,
    /// The stream ended with no close frame, after this side's close.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) end: Option<Open>,
    /// What each media field of `text` held, in place of its payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) media: Vec<Media>,
    /// The transport carried `text` as a binary message.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) binary: bool,
}

/// The value of a key that is there: a null is refused, not read as no key.
fn present<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(
    from: D,
) -> std::result::Result<Option<T>, D::Error> {
    match Option::deserialize(from)? {
        None => Err(serde::de::Error::custom("a key of a tape holds no null")),
        present => Ok(present),
    }
}

/// The connection opened.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Open {}

/// A close: `{}` with no status, or its code and reason.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Closed {
    #[serde(deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub(crate) code: Option<u16>,
    #[serde(deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
}

impl Entry {
    /// An entry with no payload yet.
    pub(crate) fn at(dir: Dir, us: u64) -> Self {
        let (open, text, close, end) = (None, None, None, None);
        let (media, binary) = (Vec::new(), false);
        Self {
            dir,
            us,
            open,
            text,
            close,
            end,
            media,
            binary,
        }
    }

    fn kind(&self) -> &'static str {
        let text_only = self.text.is_some() || (self.media.is_empty() && !self.binary);
        match (&self.open, &self.text, &self.close, &self.end) {
            _ if !text_only => "invalid",
            (Some(_), None, None, None) => "open",
            (None, Some(_), None, None) => "text",
            (None, None, Some(_), None) => "close",
            (None, None, None, Some(_)) => "end",
            _ => "invalid",
        }
    }

    /// Why this entry's `text` cannot be committed or replayed: a document
    /// the decode refuses, as recording does, a media descriptor that does
    /// not fit it, or a payload nobody declared.
    fn check_text(&self) -> std::result::Result<(), String> {
        let Some(text) = &self.text else {
            return Ok(());
        };
        let message = document(text).map_err(|why| format!("a document with a {why}"))?;
        let Some(message) = message else {
            let plain = self.media.is_empty() && !media::payload(text);
            return plain
                .then_some(())
                .ok_or_else(|| "text that is not JSON holds media or a payload".to_owned());
        };
        self.media
            .iter()
            .try_for_each(|item| item.check(&message))?;
        let mut places = self.media.iter().map(|item| &item.at);
        if places.any(|at| self.media.iter().filter(|item| item.at == *at).count() > 1) {
            return Err("two media descriptors name one field".to_owned());
        }
        match media::undeclared(&message) {
            true => Err("a message holds a payload no layout declared".to_owned()),
            false => Ok(()),
        }
    }
}

impl Link {
    /// Why this link cannot be replayed or committed: an unknown format, an
    /// entry with no payload key or two, a tape that does not begin with
    /// the connection's `open` or holds another, a time that goes back,
    /// closes other than at most one `up` and exactly one `down` (an `end`
    /// stands for the `down` one, as the last entry and only after the `up`
    /// one), a `down` entry after the peer's close, media that does not fit
    /// its message, a document recording refuses, or an undeclared payload
    /// in a message or a close reason.
    pub(crate) fn check(&self) -> std::result::Result<(), String> {
        if self.v != FORMAT {
            return Err(format!("link format {} is not {FORMAT}", self.v));
        }
        if self.rejected_us.is_some() {
            let empty = self.tape.is_empty();
            return empty
                .then_some(())
                .ok_or_else(|| "a rejected link holds a tape".to_owned());
        }
        let (mut last, mut closes) = (0, [0_usize; 2]);
        for (index, entry) in self.tape.iter().enumerate() {
            let opens = entry.kind() == "open";
            if entry.kind() == "invalid" {
                return Err(format!(
                    "entry {index} does not hold exactly one payload key"
                ));
            }
            if opens != (index == 0) || (opens && entry.dir != Dir::Down) {
                return Err(format!(
                    "entry {index}: entry 0, and only it, is the `down` `open`"
                ));
            }
            if entry.us < last {
                return Err(format!("entry {index} goes back in time"));
            }
            if entry.dir == Dir::Down && closes[1] > 0 {
                return Err(format!("entry {index} comes after the peer's close"));
            }
            if let Some(close) = &entry.close {
                if close.code.is_some() != close.reason.is_some() {
                    return Err(format!(
                        "entry {index}: a close holds a code and a reason, or neither"
                    ));
                }
                // Read as recording holds a reason.
                let reason = close.reason.as_deref().unwrap_or_default();
                let json = document(reason)
                    .map_err(|why| format!("entry {index}: a close reason with a {why}"))?;
                if json.map_or_else(|| media::payload(reason), |json| media::undeclared(&json)) {
                    return Err(format!("entry {index}: a close reason holds a payload"));
                }
                closes[usize::from(entry.dir == Dir::Down)] += 1;
            }
            if entry.end.is_some() {
                let last = index + 1 == self.tape.len();
                if !(last && entry.dir == Dir::Down && closes == [1, 0]) {
                    return Err(format!(
                        "entry {index}: an `end` is the last entry, `down`, after this side's close"
                    ));
                }
                closes[1] += 1;
            }
            if entry.binary && entry.dir != Dir::Down {
                return Err(format!("entry {index}: only a `down` text is `binary`"));
            }
            entry
                .check_text()
                .map_err(|why| format!("entry {index}: {why}"))?;
            last = entry.us;
        }
        match (self.tape.is_empty(), closes) {
            (false, [0 | 1, 1]) => Ok(()),
            _ => Err(
                "a tape holds its `open`, at most one `up` close and exactly one `down` close or `end`"
                    .to_owned(),
            ),
        }
    }

    /// Scrub every message and close reason again: the peer's with `scrubber`,
    /// as the session's last scrub does once it knows every credential, and a
    /// send by what the link's sends name alone, the scrub replay repeats on one.
    pub(crate) fn scrub(&mut self, scrubber: &mut Scrubber) {
        let mut sends = Scrubber::default();
        for entry in &mut self.tape {
            let up = entry.dir == Dir::Up;
            let scrubber = if up { &mut sends } else { &mut *scrubber };
            if let Some(text) = &mut entry.text {
                *text = scrubbed(scrubber, text, decode_json(text).ok());
            }
            if let Some(reason) = entry.close.as_mut().and_then(|close| close.reason.as_mut()) {
                *reason = scrubbed(scrubber, reason, decode_json(reason).ok());
            }
        }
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
) -> std::result::Result<String, &'static str> {
    let payload = json
        .as_ref()
        .map_or_else(|| media::payload(text), media::undeclared);
    let held = scrubbed(scrubber, text, json);
    let unsafe_ = super::artifact_safety_failures(std::path::Path::new(""), &held);
    match payload {
        true => Err("payload"),
        false => unsafe_.is_empty().then_some(held).ok_or("unsafe"),
    }
}

/// A close as it is held under its `layout`: its reason through [`held`]
/// where the layout keeps it, and `''` otherwise. A reason the layout drops
/// still teaches the scrubber. Replay holds a sent close the same way.
fn held_close(
    layout: Layout,
    scrubber: &mut Scrubber,
    close: Option<(u16, &str)>,
) -> std::result::Result<Closed, &'static str> {
    let reason = close
        .map(|(_, reason)| held(scrubber, reason, document(reason)?))
        .transpose()?;
    let reason = reason.map(|reason| match layout {
        Layout::Whole => reason,
        Layout::Fields(_) => String::new(),
    });
    let code = close.map(|(code, _)| code);
    Ok(Closed { code, reason })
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
/// first two are asked while recording, and a refusal names the one that
/// refused, not anything it returned; the last two are replay's.
#[derive(Clone, Copy)]
pub struct LinkRules {
    /// Before a text message or a close goes to the live socket: `false`
    /// refuses the send, and it is not forwarded.
    pub before_send: fn(&Message<'_>) -> bool,
    /// For every message and close in both directions, before it is held:
    /// the layout it is held by. A kind with no layout is refused.
    pub classify: fn(Dir, &Message<'_>) -> Option<Layout>,
    /// The sends that cause what follows them: an event recorded after one
    /// is delivered only once that send was made. A close always is one.
    pub causes: &'static [Like],
    /// Pairs of a send and an event: such a send needs the nearest earlier
    /// such event, if there is one, to have been read, or is [`CassetteError::LinkEarly`].
    pub needs: &'static [(Like, Like)],
}

/// What the recorder holds of `frame`, or the engine's name for what refuses
/// it. The peer's ping or pong is not recorded, and this side's is refused.
/// The peer's binary message that is UTF-8 is held as text, marked. The
/// order is parse, `before_send`, `classify`, media, then [`held`], the rules
/// outside the scrubber's lock. The session's scrubber learns from the frame,
/// and a send is then held by `sends`, the link's own, as replay will hold it.
fn capture(
    rules: &LinkRules,
    (scrubber, sends): (&Mutex<Scrubber>, Option<&Mutex<Scrubber>>),
    dir: Dir,
    frame: &Frame,
) -> std::result::Result<Option<Entry>, &'static str> {
    let layout = |message: &Message<'_>| {
        if dir == Dir::Up && !(rules.before_send)(message) {
            return Err("before_send");
        }
        (rules.classify)(dir, message).ok_or("classify")
    };
    let (text, binary) = match frame {
        Frame::Ping(_) | Frame::Pong(_) if dir == Dir::Down => return Ok(None),
        Frame::Ping(_) | Frame::Pong(_) => return Err("control"),
        Frame::Binary(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) if dir == Dir::Down => (text, true),
            _ => return Err("binary"),
        },
        Frame::Close(close) => {
            let status = close
                .as_ref()
                .map(|close| (close.code, close.reason.as_str()));
            let layout = layout(&Message::Close(status))?;
            let held = |by| held_close(layout, &mut lock(by), status);
            let close = Some(sends.map_or(held(scrubber), held)?);
            return Ok(Some(Entry {
                close,
                ..Entry::at(dir, 0)
            }));
        }
        Frame::Text(text) => (text.as_str(), false),
    };
    let mut json = document(text)?;
    let message = json.as_ref().map_or(Message::Text(text), Message::Json);
    let media = match (layout(&message)?, &mut json) {
        (Layout::Whole, _) => Vec::new(),
        (Layout::Fields(kept), Some(json)) => described(json, kept)?,
        (Layout::Fields(_), None) => return Err("layout"),
    };
    let held = |by| held(&mut lock(by), text, json.clone());
    let held = sends.map_or(held(scrubber), held)?;
    Ok(Some(Entry {
        text: Some(held),
        media,
        binary,
        ..Entry::at(dir, 0)
    }))
}

/// What a text message is to a link: `None`, plain text, unless it is one
/// complete JSON document by a syntax check that builds no value and has no
/// limit. A document is then decoded, and one that repeats a key or that the
/// decode cannot hold is refused, by the name of which.
fn document(text: &str) -> std::result::Result<Option<Value>, &'static str> {
    let mut syntax = serde_json::Deserializer::from_str(text);
    let whole = <serde::de::IgnoredAny as serde::Deserialize>::deserialize(&mut syntax);
    match decode_json(text) {
        _ if whole.is_err() || syntax.end().is_err() => Ok(None),
        Ok(json) => Ok(Some(json)),
        Err(crate::scrub::JsonFailure::DuplicateKey) => Err("duplicate key"),
        Err(crate::scrub::JsonFailure::Invalid) => Err("json limit"),
    }
}

/// Check `message` against the fields `kept` lists, and take each media
/// field out of it: its descriptor is returned and `""` is left in its place.
fn described(
    message: &mut Value,
    kept: &[(&str, Kind)],
) -> std::result::Result<Vec<Media>, &'static str> {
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
) -> std::result::Result<(), &'static str> {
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
        return Err("layout");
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
                    "*" => Err("layout"),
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

type Live =
    dyn Fn(Request<NoBody>, ConnectOptions) -> BoxFuture<'static, Result<WebSocket>> + Send + Sync;

/// The links of one cassette session: its sockets, its clock and its driver.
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
        live: Box<Live>,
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
            super::CassetteServer::Recording { recorder, .. } => Mode::Record {
                recorder: recorder.clone(),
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
    /// The sockets of this session. Recording dials the real upstream
    /// origin, whatever host the request names, and copies each message to
    /// the tape through the rules. Replay returns taped sockets.
    pub fn sockets(&self) -> LinkSockets {
        LinkSockets(self.clone())
    }

    /// The clock of this session's links: wall time while recording,
    /// virtual time on replay, both from the start of the first [`Self::drive`].
    pub fn clock(&self) -> LinkClock {
        LinkClock(self.clone())
    }

    /// Run `body`, which holds every session on these links and all their
    /// waits, and makes no HTTP call. Call it once for a cassette session:
    /// the first call's start is time zero. Recording
    /// awaits it. Replay polls it, and whenever it is pending and nothing
    /// woke it, makes the earliest thing happen: the next entry a tape may
    /// deliver, or the earliest timer of the clock. Panics with
    /// [`CassetteError::LinkStalled`] when nothing can.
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
                lock(deck).happen(&self.0.path)?;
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
    timers: Vec<Registered>,
    registered: u64,
    faults: Vec<CassetteError>,
}

/// A timer of the link clock, from when it was asked for until it is dropped.
struct Registered {
    id: u64,
    /// Virtual microseconds.
    at: u64,
    fired: bool,
    waiter: Option<Waker>,
}

impl Deck {
    /// Make the earliest happening happen, one at a time: a tape's next
    /// entry before a timer at the same instant, and two timers in the
    /// order they were registered.
    fn happen(&mut self, path: &std::path::Path) -> std::result::Result<(), CassetteError> {
        let now = self.now;
        let due = |(slot, (player, _)): (usize, &(Player, Option<Waker>))| match player.due() {
            Due::At(_, us) => Some((us.max(now), slot)),
            Due::Blocked { .. } | Due::Done => None,
        };
        let entry = self.players.iter().enumerate().filter_map(due).min();
        let timers = self.timers.iter_mut().filter(|timer| !timer.fired);
        let timer = timers.min_by_key(|timer| (timer.at, timer.id));
        let timer_at = timer.as_ref().map(|timer| timer.at.max(now));
        let entry = entry.filter(|(at, _)| timer_at.is_none_or(|timer| *at <= timer));
        let waiter = if let Some((at, slot)) = entry {
            self.now = at;
            let (player, waiter) = self
                .players
                .get_mut(slot)
                .ok_or_else(|| undriven(path, "a tape"))?;
            player.release();
            waiter.take()
        } else if let Some(timer) = timer {
            (self.now, timer.fired) = (timer.at.max(now), true);
            timer.waiter.take()
        } else {
            return Err(self.stalled(path));
        };
        waiter.into_iter().for_each(Waker::wake);
        Ok(())
    }

    /// Nothing can run: which entry the tapes wait for, and why.
    fn stalled(&self, path: &std::path::Path) -> CassetteError {
        let blocked = self
            .players
            .iter()
            .find_map(|(player, _)| match player.due() {
                Due::Blocked { waits, by } => Some((player.place(waits), player.place(by))),
                Due::At(..) | Due::Done => None,
            });
        let (waits, why) = match blocked {
            Some((waits, by)) => (
                Some(waits),
                format!("the send recorded as entry {} was not made", by.entry),
            ),
            None => (
                None,
                "no entry is left to deliver and no timer is left to fire".to_owned(),
            ),
        };
        CassetteError::LinkStalled {
            path: path.to_path_buf(),
            waits,
            why,
        }
    }

    /// Keep `fault` for `finish` and the drop guard, and fail the call with its text.
    fn fault(&mut self, fault: CassetteError) -> Error {
        let failed = Error::permanent(std::io::Error::other(fault.to_string()));
        self.faults.push(fault);
        failed
    }

    /// The first failure a link kept, or the entries no session played (R4).
    pub(crate) fn finish(
        &mut self,
        path: &std::path::Path,
    ) -> std::result::Result<(), CassetteError> {
        if !self.faults.is_empty() {
            return Err(self.faults.remove(0));
        }
        let unplayed: Vec<_> = self
            .players
            .iter()
            .flat_map(|(player, _)| player.unplayed())
            .collect();
        match unplayed.is_empty() {
            true => Ok(()),
            false => Err(CassetteError::LinkUnplayed {
                path: path.to_path_buf(),
                unplayed,
            }),
        }
    }
}

fn undriven(path: &std::path::Path, what: &'static str) -> CassetteError {
    CassetteError::LinkUndriven {
        path: path.to_path_buf(),
        what,
    }
}

/// The clock of a session's links, for `Session::turn`, `Session::close` and
/// the time given to `Session::command`.
#[derive(Clone)]
pub struct LinkClock(Links);

impl rig_core::session::Clock for LinkClock {
    fn now(&self) -> Duration {
        match &self.0.0.mode {
            Mode::Record { zero, .. } => zero.get().map_or(Duration::ZERO, Instant::elapsed),
            Mode::Replay { deck, .. } => Duration::from_micros(lock(deck).now),
        }
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + Send + 'static {
        let timer: BoxFuture<'static, ()> = match &self.0.0.mode {
            Mode::Record { .. } => Box::pin(tokio::time::sleep(at.saturating_sub(self.now()))),
            Mode::Replay { deck, .. } => {
                let at = u64::try_from(at.as_nanos().div_ceil(1_000)).unwrap_or(u64::MAX);
                let mut held = lock(deck);
                held.registered += 1;
                let id = held.registered;
                let (fired, waiter) = (false, None);
                held.timers.push(Registered {
                    id,
                    at,
                    fired,
                    waiter,
                });
                Box::pin(Timer {
                    links: self.0.clone(),
                    deck: deck.clone(),
                    id,
                })
            }
        };
        timer
    }
}

/// A timer of replay's virtual clock, registered until it is dropped.
struct Timer {
    links: Links,
    deck: Arc<Mutex<Deck>>,
    id: u64,
}

impl Future for Timer {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut deck = lock(&self.deck);
        if !deck.driving {
            // A timer cannot fail: the fault is kept, and it completes at once.
            let fault = undriven(&self.links.0.path, "a timer of the link clock");
            deck.faults.push(fault);
            return Poll::Ready(());
        }
        // Ready once the driver fired it: one happening at a time.
        match deck.timers.iter_mut().find(|timer| timer.id == self.id) {
            Some(timer) if !timer.fired => {
                timer.waiter = Some(cx.waker().clone());
                Poll::Pending
            }
            _ => Poll::Ready(()),
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        lock(&self.deck).timers.retain(|timer| timer.id != self.id);
    }
}

/// The sockets of a cassette session's links: a websocket backend.
#[derive(Clone)]
pub struct LinkSockets(Links);

impl WebSocketClientExt for LinkSockets {
    async fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket> {
        let links = &self.0;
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
) -> Result<WebSocket> {
    use rig_core::session::Clock;
    let (parts, _) = request.into_parts();
    let scrubber = Scrubber::for_request(&parts.uri.to_string(), &parts.headers);
    let dial = IncomingRequest {
        method: parts.method,
        uri: parts.uri,
        headers: parts.headers,
        body: Default::default(),
        context: Default::default(),
    };
    let (index, link, reply) = {
        let mut state = state.lock().await;
        let policy = state.policy;
        let dialled = |_: usize, interaction: &super::ReplayInteraction| {
            interaction.link.is_some() && request_line_matches(policy, &dial, &interaction.when)
        };
        let found = unplayed_matching_index(policy, &state.interactions, dialled, |_| 0);
        let found = found.and_then(|index| {
            let interaction = state.interactions.get_mut(index)?;
            Some((index, interaction.link.clone()?, interaction))
        });
        let Some((index, link, interaction)) = found else {
            // The dial's request line is not named: no fixture vouches for it.
            let unnamed = "a dial matches no unplayed interaction that holds a link";
            return Err(missed(&mut state, unnamed.to_owned()));
        };
        interaction.consumed = true;
        let (reply, asked) = (&interaction.reply, &interaction.when.withheld);
        // A dial's reply is parsed whole, never in chunks: the other arm is no reply.
        let (ReplayBody::Whole(body), None, None) = (&reply.body, asked, &reply.withheld) else {
            // Refused as an HTTP exchange recorded without a body is.
            let bodiless = format!("interaction {index}, a dial, was recorded without a body");
            return Err(missed(&mut state, bodiless));
        };
        let body = String::from_utf8_lossy(body).into_owned();
        let reply = (reply.status, reply.headers.clone(), body);
        // An `end` is a tape's only where the wire's rules keep one.
        let ends = link.tape.last().is_some_and(|last| last.end.is_some());
        if ends && (links.0.rules.classify)(Dir::Down, &Message::End).is_none() {
            let ended = "the tape ends with an `end`, which this wire's rules do not keep";
            return Err(missed(&mut state, ended.to_owned()));
        }
        (index, link, reply)
    };
    let (status, headers, body) = reply;
    let clock = links.clock();
    // The reply comes when it came: a refusal at its time, and the socket
    // when its tape's `open` is due. Either is before a timeout at its instant.
    let refused = link.rejected_us.map(Duration::from_micros);
    let refused = refused.map(|at| clock.wait_until(at));
    let dialled = async {
        if let Some(refused) = refused {
            refused.await;
            return Err(Error::non_success_with_details(status, headers, body));
        }
        let slot = {
            let mut deck = lock(deck);
            let place = (links.0.path.clone(), index);
            let player = Player::new(place, link.tape, links.0.rules, scrubber);
            deck.players.push((player, None));
            deck.players.len() - 1
        };
        let taped = Taped {
            links: links.clone(),
            deck: deck.clone(),
            slot,
        };
        let mut opening = taped.clone();
        let opened = std::future::poll_fn(|cx| Pin::new(&mut opening).poll_next(cx));
        if let Some(Err(error)) = opened.await {
            return Err(error);
        }
        let (sink, stream) = (Box::pin(taped.clone()), Box::pin(taped));
        Ok(WebSocket {
            status,
            headers,
            sink,
            stream,
        })
    };
    let Some(within) = options.timeout else {
        return dialled.await;
    };
    let late = std::pin::pin!(clock.wait_until(clock.now().saturating_add(within)));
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
    state.misses.push(ReplayMiss { diagnostic });
    refused
}

/// Both halves of a taped socket.
#[derive(Clone)]
struct Taped {
    links: Links,
    deck: Arc<Mutex<Deck>>,
    slot: usize,
}

impl Taped {
    fn with<T>(&self, play: impl FnOnce(&mut Deck, usize) -> T) -> T {
        play(&mut lock(&self.deck), self.slot)
    }
}

/// R1 and R6, driven or not. Always ready, and closing it matches nothing.
impl Sink<Frame> for Taped {
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(self: Pin<&mut Self>, frame: Frame) -> Result<()> {
        let sent = match frame {
            Frame::Text(text) => Sent::Text(text),
            Frame::Close(close) => Sent::Close(close.map(|close| (close.code, close.reason))),
            other => Sent::Other(kind(&other)),
        };
        self.with(|deck, slot| {
            let played = match deck.players.get_mut(slot) {
                Some((player, _)) => player.send(sent),
                None => Err(undriven(&self.links.0.path, "a tape")),
            };
            played.map_err(|fault| deck.fault(fault))
        })
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_close(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// R2 and R3: the entries the driver released, in tape order.
impl Stream for Taped {
    type Item = Result<Frame>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame>>> {
        let path = &self.links.0.path;
        self.with(|deck, slot| {
            if !deck.driving {
                let fault = deck.fault(undriven(path, "a taped socket"));
                return Poll::Ready(Some(Err(fault)));
            }
            let Some((player, waiter)) = deck.players.get_mut(slot) else {
                return Poll::Ready(None);
            };
            let entry = match player.take() {
                Ok(Some(entry)) => entry,
                Ok(None) => return Poll::Ready(None),
                Err(()) => {
                    *waiter = Some(cx.waker().clone());
                    return Poll::Pending;
                }
            };
            if entry.end.is_some() {
                return Poll::Ready(None);
            }
            let frame = match (entry.text, entry.close) {
                (Some(text), _) => match media::rebuild(&text, &entry.media) {
                    Ok(text) if entry.binary => Frame::Binary(text.into()),
                    Ok(text) => Frame::Text(text),
                    Err(why) => {
                        let why = format!("entry {}: {why}", player.taken.saturating_sub(1));
                        let failed = Error::permanent(std::io::Error::other(why));
                        return Poll::Ready(Some(Err(failed)));
                    }
                },
                (
                    None,
                    Some(Closed {
                        code: Some(code),
                        reason,
                    }),
                ) => {
                    let reason = reason.unwrap_or_default();
                    Frame::Close(Some(CloseFrame { code, reason }))
                }
                (None, Some(_)) => Frame::Close(None),
                // The connection's `open`: the dial reads it.
                (None, None) => Frame::Pong(Default::default()),
            };
            Poll::Ready(Some(Ok(frame)))
        })
    }
}

/// Record a dial. It takes its place among the session's exchanges when it
/// starts, and its interaction is kept when the link ends.
async fn record(
    links: &Links,
    recorder: &DirectRecorder,
    live: &Live,
    zero: &OnceLock<Instant>,
    mut request: Request<NoBody>,
    options: ConnectOptions,
) -> Result<WebSocket> {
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
    let headers = request.headers().iter();
    let headers = headers.filter_map(|(name, value)| Some((name.as_str(), utf8(value)?)));
    let when = recorded_request(request.method().as_str(), uri.as_str(), headers, b"");
    let reply = |status: http::StatusCode, headers: &http::HeaderMap, body: &str, link| {
        let headers = headers
            .iter()
            .map(|(name, value)| (name.as_str(), String::from_utf8_lossy(value.as_bytes())));
        let then = CassetteResponse {
            link,
            ..recorded_response(status.as_u16(), headers, body.as_bytes())
        };
        CassetteInteraction {
            when: when.clone(),
            then,
        }
    };
    let dialled = live(request, options).await;
    std::mem::forget(dialling);
    // A reply teaches the scrubber when it comes: not every reply is kept.
    let replied = match &dialled {
        Ok(socket) => Some((&socket.headers, "")),
        Err(Error::InvalidStatusCodeWithDetails { headers, body, .. }) => {
            Some((headers, body.as_str()))
        }
        Err(_) => None,
    };
    if let Some((headers, body)) = replied {
        let mut scrubber = lock(&recorder.scrubber);
        scrubber.learn_request("", header_pairs(headers));
        scrubber.learn_body(body);
    }
    let socket = match dialled {
        Ok(socket) if readable(&socket.headers) => socket,
        dialled => {
            match &dialled {
                Err(Error::InvalidStatusCodeWithDetails {
                    status,
                    body,
                    headers,
                }) if readable(headers) => {
                    let rejected = Link {
                        v: FORMAT,
                        tape: Vec::new(),
                        rejected_us: Some(since(*zero.get_or_init(Instant::now))),
                    };
                    // Its body is captured as an HTTP reply's is: scrubbed, or withheld.
                    let (none, text) = (RequestBodyRef::Bytes(b""), header_pairs(headers));
                    let mut scrubber = lock(&recorder.scrubber);
                    let raw = Some(body.as_bytes());
                    let prepared = scrubber.prepare_exchange_with_headers("", [], none, text, raw);
                    let withheld = prepared.response_withheld().cloned();
                    let body = prepared.response_body.map(|it| scrubber.scrub_prepared(it));
                    let body = String::from_utf8_lossy(body.as_deref().unwrap_or_default());
                    let mut kept = reply(*status, headers, &body, Some(rejected));
                    if withheld.is_some() {
                        (kept.then.body, kept.then.withheld) = (None, withheld);
                    }
                    drop(scrubber);
                    recorder.keep(number, kept);
                }
                Err(Error::InvalidStatusCodeWithDetails { .. }) | Ok(_) => {
                    recorder.refuse(UNREADABLE.to_owned());
                }
                Err(_) => recorder.refuse(format!("the dial of exchange {number} got no reply")),
            }
            recorder.exchange_closed();
            return Err(match dialled {
                Err(rejected @ Error::InvalidStatusCodeWithDetails { .. }) => rejected,
                Err(error) => withheld(error),
                Ok(_) => invalid(&UNREADABLE),
            });
        }
    };
    let taping = Arc::new(Taping {
        recorder: recorder.clone(),
        rules: links.0.rules,
        zero: *zero.get_or_init(Instant::now),
        number,
        accepted: reply(socket.status, &socket.headers, "", None),
        sends,
        held: Mutex::default(),
    });
    let open = Entry {
        open: Some(Open {}),
        ..Entry::at(Dir::Down, 0)
    };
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
    headers.values().all(|value| utf8(value).is_some())
}

fn utf8(value: &http::HeaderValue) -> Option<&str> {
    std::str::from_utf8(value.as_bytes()).ok()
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
    accepted: CassetteInteraction,
    /// What replay's scrubber will know: the dial, and what was sent.
    sends: Mutex<Scrubber>,
    held: Mutex<Held>,
}

#[derive(Default)]
struct Held {
    tape: Vec<Entry>,
    /// How many entries were reached, kept or refused.
    reached: usize,
    refused: bool,
}

impl Taping {
    /// Stamp and hold what [`capture`] made of a frame of `kind`, or mark what refused it.
    fn hold(
        &self,
        dir: Dir,
        kind: &'static str,
        captured: std::result::Result<Option<Entry>, &'static str>,
    ) {
        let mut held = lock(&self.held);
        let place = (self.number, Some(held.reached));
        match captured {
            Ok(None) => return,
            Ok(Some(entry)) => {
                let us = since(self.zero);
                self.recorder.mark(place.0, place.1, &[dir.name(), kind]);
                held.tape.push(Entry { us, ..entry });
            }
            Err(rule) => {
                let refused = [dir.name(), kind, "refused by", rule];
                self.recorder.mark(place.0, place.1, &refused);
                held.refused = true;
            }
        }
        held.reached += 1;
    }

    /// The stream ended: hold `end` unless the peer's close was read, in
    /// which case the tape is whole without it.
    fn end(&self, end: std::result::Result<Option<Entry>, &'static str>) {
        let closed = |entry: &Entry| entry.dir == Dir::Down && entry.close.is_some();
        if !lock(&self.held).tape.iter().any(closed) {
            self.hold(Dir::Down, "end", end);
        }
    }

    /// Capture `frame` through the rules, before it is forwarded or read on.
    fn capture(&self, dir: Dir, frame: &Frame) -> std::result::Result<Option<Entry>, &'static str> {
        let sends = (dir == Dir::Up).then_some(&self.sends);
        capture(&self.rules, (&self.recorder.scrubber, sends), dir, frame)
    }

    /// A write the live socket failed refuses the recording.
    fn wrote(&self, wrote: Poll<Result<()>>) -> Poll<Result<()>> {
        if matches!(wrote, Poll::Ready(Err(_))) {
            self.hold(Dir::Up, "error", Err("transport error"));
        }
        wrote.map_err(withheld)
    }
}

/// The link ended: both halves are gone. A tape that is whole becomes the
/// interaction. A refused or incomplete one leaves its marks, and nothing
/// of its dial or its payload.
impl Drop for Taping {
    fn drop(&mut self) {
        let Held { tape, refused, .. } = std::mem::take(&mut *lock(&self.held));
        let mut interaction = self.accepted.clone();
        let link = Link {
            v: FORMAT,
            tape,
            rejected_us: None,
        };
        match link.check() {
            Ok(()) if !refused => {
                interaction.then.link = Some(link);
                self.recorder.keep(self.number, interaction);
            }
            checked => {
                let why = checked
                    .err()
                    .unwrap_or_else(|| "a rule refused a message".to_owned());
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

impl Sink<Frame> for Recording<FrameSink> {
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_ready(cx))
    }

    /// A refused frame is not forwarded, and one the socket did not take is not held.
    fn start_send(mut self: Pin<&mut Self>, frame: Frame) -> Result<()> {
        let (kind, captured) = (kind(&frame), self.taping.capture(Dir::Up, &frame));
        let sent = match captured {
            Ok(_) => self.half.as_mut().start_send(frame).map_err(withheld),
            Err(rule) => {
                let refused = format!("the recorder's `{rule}` refused a message");
                Err(Error::permanent(std::io::Error::other(refused)))
            }
        };
        let taken =
            captured.and_then(|entry| sent.as_ref().map(|()| entry).map_err(|_| "transport error"));
        self.taping.hold(Dir::Up, kind, taken);
        sent
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_flush(cx))
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let Self { half, taping } = self.get_mut();
        taping.wrote(half.as_mut().poll_close(cx))
    }
}

impl Stream for Recording<Pin<Box<dyn Stream<Item = Result<Frame>> + Send>>> {
    type Item = Result<Frame>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame>>> {
        let next = std::task::ready!(self.half.as_mut().poll_next(cx));
        let next = next.map(|next| next.map_err(withheld));
        // What the peer sent is the session's to read: a refusal fails the recording, not the read.
        match &next {
            Some(Ok(frame)) => {
                let captured = self.taping.capture(Dir::Down, frame);
                self.taping.hold(Dir::Down, kind(frame), captured);
            }
            Some(Err(_)) => self.taping.hold(Dir::Down, "error", Err("transport error")),
            // The stream ended. With no close frame read, that is an entry
            // of its own where the rules keep one.
            None => {
                let ended = (self.taping.rules.classify)(Dir::Down, &Message::End);
                let end = Entry {
                    end: Some(Open {}),
                    ..Entry::at(Dir::Down, 0)
                };
                self.taping.end(ended.map(|_| Some(end)).ok_or("classify"));
            }
        };
        Poll::Ready(next)
    }
}

#[cfg(test)]
mod tests;
