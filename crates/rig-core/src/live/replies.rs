//! Reply tracking for a live voice session: kept replies, audio parts, cuts,
//! and pending tool calls.

use std::collections::VecDeque;
use std::time::Duration;

use bytes::Bytes;

use super::{AudioChunk, AudioFormat, LiveError, LiveEvent, ReplyStatus, SilenceLevel};

/// What boundary closed an assistant reply on [`LiveEvent::ReplyEnded`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplyEndReason {
    /// Ended after [`ReplyBoundary::silence_ends_after`] of silent audio.
    Silence,
    /// Cut by the application or by an inbound caption when
    /// [`ReplyBoundary::cut_on_caption`] is `true`.
    Cut,
    /// Explicitly ended by a provider event (for example `response.done`).
    Provider,
    /// Ended once a held backend delegation settled.
    Backend,
}

/// Configurable reply boundary rules for continuous-stream live wires (`L14`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplyBoundary {
    /// Duration of continuous silence that infers the end of a reply (default `1 s`).
    pub silence_ends_after: Duration,
    /// Amplitude floor treated as silence. `None` defaults to `0` on event wires
    /// and `64` on media tracks.
    pub silence_level: Option<SilenceLevel>,
    /// Whether a spoken caption from the person cuts the active reply on this
    /// side (default `false`).
    pub cut_on_caption: bool,
    /// Minimum sounded duration for a reply to count as substantive (closing an
    /// open caller utterance when `Utterances::close_on_substantive_reply` is
    /// enabled). Default `None`.
    pub substantive_after: Option<Duration>,
    /// Hold a reply open across silence while a delegation/backend call is
    /// still waiting (default `false`).
    pub hold_for_backend: bool,
}

impl Default for ReplyBoundary {
    fn default() -> Self {
        Self {
            silence_ends_after: Duration::from_secs(1),
            silence_level: None,
            cut_on_caption: false,
            substantive_after: None,
            hold_for_backend: false,
        }
    }
}
use crate::error::ProviderError;

/// How many replies a session keeps.
pub(super) const KEPT: usize = 8;

/// How many tool calls one reply may make.
pub(super) const CALLS: usize = 32;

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

    /// End `reply` with `status` and `why`, or as cut (`ReplyEndReason::Cut`)
    /// if it was cut, and with `retire` its calls. The event of its end, unless
    /// it had ended.
    pub(crate) fn end(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        why: ReplyEndReason,
        retire: bool,
    ) -> Option<LiveEvent> {
        let ended = self.reply(reply)?;
        let (cut, status, why) = match ended.stage {
            Stage::Open => (None, status, why),
            Stage::Cut(heard) => (Some(heard), ReplyStatus::Cut, ReplyEndReason::Cut),
            Stage::Ended(_) => return None,
        };
        ended.stage = Stage::Ended(cut);
        if retire {
            ended.retire();
        }
        Some(LiveEvent::ReplyEnded { reply, status, why })
    }

    /// Whether `reply` currently has any tool call waiting for a result.
    pub(crate) fn has_waiting_calls(&self, reply: u64) -> bool {
        self.kept
            .iter()
            .find(|kept| kept.number == reply)
            .is_some_and(Reply::waits)
    }

    /// Total audio duration emitted so far for `reply`.
    pub(crate) fn reply_audio_duration(&self, reply: u64) -> Duration {
        let bytes = self
            .kept
            .iter()
            .find(|kept| kept.number == reply)
            .map_or(0, Reply::bytes);
        self.format.duration(bytes)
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

    /// Retire every call that has not yet been sent (`Waiting` or `Given`) and
    /// return their ids in order so a fatal session error can fail every
    /// unsettled delegation before closing.
    pub(crate) fn drain_unsettled_calls(&mut self) -> Vec<String> {
        let mut unsettled = Vec::new();
        for reply in &mut self.kept {
            for call in &mut reply.calls {
                if matches!(call.answer, Owed::Waiting | Owed::Given(_)) {
                    call.answer = Owed::Done;
                    unsettled.push(call.id.clone());
                }
            }
        }
        unsettled
    }

    /// Retire the waiting call named by a `decision_failed` error: first by
    /// exact equality against `param`, else by an unambiguous token-bounded
    /// match inside `message`. Returns `None` if no call matches or if
    /// multiple distinct calls match in free text.
    pub(crate) fn fail_waiting_call_named(
        &mut self,
        param: Option<&str>,
        message: &str,
    ) -> Option<String> {
        if let Some(param) = param.filter(|p| !p.is_empty()) {
            for reply in &mut self.kept {
                for call in &mut reply.calls {
                    if matches!(call.answer, Owed::Waiting) && call.id == param {
                        call.answer = Owed::Done;
                        return Some(call.id.clone());
                    }
                }
            }
        }
        if message.is_empty() {
            return None;
        }
        let mut matched: Option<(usize, usize)> = None;
        for (r_idx, reply) in self.kept.iter().enumerate() {
            for (c_idx, call) in reply.calls.iter().enumerate() {
                if matches!(call.answer, Owed::Waiting)
                    && !call.id.is_empty()
                    && contains_token(message, &call.id)
                {
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some((r_idx, c_idx));
                }
            }
        }
        let (r_idx, c_idx) = matched?;
        let call = self.kept.get_mut(r_idx)?.calls.get_mut(c_idx)?;
        call.answer = Owed::Done;
        Some(call.id.clone())
    }

    /// How many chunks of audio were held back.
    pub(crate) fn held(&self) -> u64 {
        self.held
    }
}

fn is_id_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

pub(crate) fn contains_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let pos = start.saturating_add(rel);
        let before_ok = pos == 0
            || bytes
                .get(pos.saturating_sub(1))
                .is_none_or(|&b| !is_id_byte(b));
        let end = pos.saturating_add(nlen);
        let after_ok = end >= bytes.len() || bytes.get(end).is_none_or(|&b| !is_id_byte(b));
        if before_ok && after_ok {
            return true;
        }
        let step = haystack
            .get(pos..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        start = pos.saturating_add(step);
    }
    false
}
