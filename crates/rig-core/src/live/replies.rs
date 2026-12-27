//! Reply tracking for a live voice session: kept replies, audio parts, cuts,
//! and pending tool calls.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use bytes::Bytes;

use super::{
    AudioChunk, AudioFormat, LiveError, LiveEvent, LiveWire, ReplyStatus, SilenceLevel, Stop,
};
use crate::link::Close;
use crate::session::Tx;

/// The one local outcome of an announced tool call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CallEnd {
    /// The result entered the outgoing queue. This does not confirm delivery,
    /// provider acceptance or execution of the tool.
    Queued,
    /// The machine stopped waiting without queueing a result.
    Closed {
        /// What stopped the machine from accepting a result.
        why: CallClosed,
        /// A result was already held for the reply's end but never queued.
        unsent: bool,
    },
}

/// Why a live tool call closed without a locally queued result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CallClosed {
    /// A playback cut retired the call.
    Cut,
    /// The provider ended the reply in a way that retires its calls.
    ReplyEnded,
    /// The provider withdrew the call or settled it through another route.
    Withdrawn,
    /// Local tracking reached its limit, as where eight replies waited for results when
    /// the next one began, and this call was of the oldest that ended as
    /// [`ReplyStatus::Other`], or else of the oldest.
    Evicted,
    /// The app asked to close the session. The call closes at the request,
    /// before the provider confirms the shutdown.
    LocalClose,
    /// The link closed or the provider ended the session. A shutdown the
    /// provider confirms closes the calls still outstanding this way.
    Session(LiveError),
    /// The session failed on this side with no provider verdict: the machine
    /// returned an error, for example when the send queue filled, or a
    /// handover or heartbeat failed.
    MachineFailed,
}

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
    /// The session ended in the middle of the reply. Its status is
    /// [`ReplyStatus::Cut`].
    Session,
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
    /// How long a cut reply must fall silent before what sounds next is another
    /// reply (default zero: half a second, or as soon as the provider hears the
    /// person again, not counting late words of the question it answers). A
    /// provider that is not told of the cut can pause in the reply it goes on
    /// speaking, and can also answer the person with no silence before it:
    /// with more than zero, that answer is held back until it pauses.
    pub cut_ends_after: Duration,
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
            cut_ends_after: Duration::ZERO,
            substantive_after: None,
            hold_for_backend: false,
        }
    }
}
use crate::error::{ProviderError, ResponseFault};

/// How many replies a session keeps.
pub(super) const KEPT: usize = 8;

/// How many tool calls one reply may make.
pub(super) const CALLS: usize = 32;

/// A stretch of a reply's audio, as the provider names it.
struct Part {
    item: String,
    index: u64,
    /// Cumulative byte offset, including this part.
    end: u64,
}

/// What became of a tool call's result.
enum Owed {
    /// Only a waiting client result may need the function name on the wire.
    Waiting(String),
    /// A backend tool round survives playback cuts and native client decisions.
    Backend,
    /// Given, and not yet sent: what goes on the wire for it, as its machine wrote it.
    Given {
        payload: String,
        /// The application said that it waits for no other call of its reply.
        alone: bool,
    },
    /// Sent, or never to be: the call was taken back or retired with its reply.
    Done,
}

/// Who runs a tool: this side, or the provider's backend.
pub(crate) enum Caller<'a> {
    Client(&'a str),
    Backend(String),
}

struct Call {
    id: String,
    answer: Owed,
}

/// Token counts for one reply, not a cumulative session counter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplyUsage {
    /// Reported input tokens.
    pub input_tokens: Option<u64>,
    /// Reported output tokens.
    pub output_tokens: Option<u64>,
    /// Reported total, never inferred from the parts.
    pub total_tokens: Option<u64>,
}

#[derive(Default)]
pub(crate) struct Reply {
    pub(crate) number: u64,
    /// The provider's name for it, where it gave one.
    key: Option<String>,
    text_only: bool,
    usage: Option<ReplyUsage>,
    ended: bool,
    /// It ended neither completed nor cut.
    failed: bool,
    /// Playback may be cut before or after generation ends.
    heard: Option<Duration>,
    parts: Vec<Part>,
    calls: Vec<Call>,
}

impl Reply {
    fn accepts_input(&self) -> bool {
        !self.ended && self.heard.is_none()
    }

    pub(crate) fn has_ended(&self) -> bool {
        self.ended
    }

    /// Whether it made a call whose result this side has not given.
    pub(crate) fn awaits(&self) -> bool {
        let mut calls = self.calls.iter();
        calls.any(|call| matches!(call.answer, Owed::Waiting(_)))
    }

    fn pending(&self) -> impl Iterator<Item = &Call> {
        self.calls
            .iter()
            .filter(|call| !matches!(call.answer, Owed::Done))
    }

    /// An unnamed chunk continues the latest part. Only an explicit part
    /// announcement (no data) can name audio that arrived anonymously.
    fn place(&mut self, part: Option<(&str, u64)>, data: Option<&Bytes>) -> u64 {
        let start = self.bytes();
        let end = start.saturating_add(data.map_or(0, Bytes::len) as u64);
        let (item, index) = part.unwrap_or_default();
        match self.parts.last_mut() {
            Some(last) if part.is_none() || (last.item == item && last.index == index) => {
                last.end = end;
            }
            Some(last) if data.is_none() && last.item.is_empty() => {
                last.item = item.to_owned();
                last.index = index;
            }
            _ => self.parts.push(Part {
                item: item.to_owned(),
                index,
                end,
            }),
        }
        start
    }

    /// Each part with the bytes of this reply's audio before it.
    fn placed(&self) -> impl Iterator<Item = (u64, &Part)> {
        let starts = std::iter::once(0).chain(self.parts.iter().map(|part| part.end));
        starts.zip(&self.parts)
    }

    fn bytes(&self) -> u64 {
        self.parts.last().map_or(0, |part| part.end)
    }
}

fn too_many(what: &str) -> ProviderError {
    ProviderError::response(
        ResponseFault::TooMuch,
        format!("a live session with too many {what}"),
    )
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
/// ended with no call waiting, or else of the oldest that ended with only
/// backend calls outstanding. Those calls stay tracked under their reply's
/// number, up to `KEPT * CALLS` of them. Where there is no such reply,
/// [`Replies::make_room`] closes the calls of one that ended. Where none ended, or a
/// reply makes a thirty-third call, the session fails. So does a call whose id an
/// outstanding call of the other kind holds.
pub(crate) struct Replies {
    pub(crate) format: AudioFormat,
    count: u64,
    kept: VecDeque<Reply>,
    /// Outstanding backend calls of replies no longer kept, with their reply.
    detached: Vec<(u64, Call)>,
    held: u64,
}

impl Replies {
    /// No reply yet. Reply audio is in `format`.
    pub(crate) fn new(format: AudioFormat) -> Self {
        Self {
            format,
            count: 0,
            kept: VecDeque::new(),
            detached: Vec::new(),
            held: 0,
        }
    }

    fn reply(&mut self, number: u64) -> Option<&mut Reply> {
        self.kept.iter_mut().find(|reply| reply.number == number)
    }

    /// Begin the next reply and return its number, from 1. `named` is the key
    /// the provider knows it by, and whether it is text only.
    pub(crate) fn start(&mut self, named: Option<(&str, bool)>) -> Result<u64, ProviderError> {
        if self.kept.len() == KEPT {
            // Prefer a fully settled reply. Equal candidates stay in age order.
            let (oldest, reply) = self
                .kept
                .iter()
                .enumerate()
                .filter(|(_, reply)| {
                    reply.ended
                        && reply
                            .pending()
                            .all(|call| matches!(call.answer, Owed::Backend))
                })
                .min_by_key(|(_, reply)| reply.pending().next().is_some())
                .ok_or_else(|| too_many("replies in progress"))?;
            let leaving = reply.pending().count();
            if self.detached.len().saturating_add(leaving) > KEPT.saturating_mul(CALLS) {
                return Err(too_many("backend tool calls in progress"));
            }
            if let Some(gone) = self.kept.remove(oldest) {
                let number = gone.number;
                let calls = gone
                    .calls
                    .into_iter()
                    .filter(|call| matches!(call.answer, Owed::Backend));
                self.detached.extend(calls.map(|call| (number, call)));
            }
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| too_many("replies"))?;
        self.kept.push_back(Reply {
            number: self.count,
            key: named.map(|(key, _)| key.to_owned()),
            text_only: named.is_some_and(|(_, text_only)| text_only),
            ..Reply::default()
        });
        Ok(self.count)
    }

    /// Begin the reply the provider knows as `key`. `None` for one already
    /// kept, and for no name.
    pub(crate) fn named(
        &mut self,
        key: &str,
        text_only: bool,
    ) -> Result<Option<u64>, ProviderError> {
        if key.is_empty() || self.of(key).is_some() {
            return Ok(None);
        }
        self.start(Some((key, text_only))).map(Some)
    }

    fn keyed(&self, key: &str) -> Option<&Reply> {
        let mut kept = self.kept.iter();
        kept.find(|reply| reply.key.as_deref() == Some(key))
    }

    pub(crate) fn facts(&self, number: u64) -> Option<(bool, Option<ReplyUsage>)> {
        self.kept
            .iter()
            .find(|r| r.number == number)
            .map(|r| (r.text_only, r.usage))
    }

    pub(crate) fn record_usage(&mut self, number: u64, usage: ReplyUsage) {
        if let Some(reply) = self.reply(number).filter(|r| !r.ended) {
            reply.usage.get_or_insert(usage);
        }
    }

    /// Output ownership stays with the reply even after session defaults change.
    pub(crate) fn output(&self, key: &str) -> Option<(u64, bool)> {
        self.keyed(key).map(|reply| (reply.number, reply.text_only))
    }

    /// The reply the provider knows as `key`, ended or not.
    pub(crate) fn of(&self, key: &str) -> Option<u64> {
        self.keyed(key).map(|reply| reply.number)
    }

    /// The reply the provider knows as `key`, while it has not ended.
    pub(crate) fn saying(&self, key: &str) -> Option<u64> {
        let named = self.keyed(key).filter(|reply| !reply.ended);
        named.map(|reply| reply.number)
    }

    /// The newest reply, while it has not ended.
    pub(crate) fn open(&self) -> Option<u64> {
        let newest = self.kept.back().filter(|reply| !reply.ended);
        newest.map(|reply| reply.number)
    }

    /// For streams without reply ids, announce the reply on its first event.
    pub(crate) fn current<W: LiveWire, E>(
        &mut self,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<u64, ProviderError> {
        if let Some(reply) = self.open() {
            return Ok(reply);
        }
        self.make_room(out)?;
        let reply = self.start(None)?;
        out.emit(LiveEvent::ReplyStarted { reply })?;
        Ok(reply)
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
        let Some(placed) = reply
            .and_then(|reply| self.reply(reply))
            .filter(|reply| reply.accepts_input())
        else {
            self.held = self.held.saturating_add(1);
            return None;
        };
        Some(AudioChunk {
            reply: placed.number,
            at: format.duration(placed.place(part, Some(&data))),
            format,
            data,
        })
    }

    /// Note the part `item` and `index` of `reply`'s audio, before any of
    /// it came, unless it is the newest part already. Audio placed before
    /// any part was named is this part's.
    pub(crate) fn part(&mut self, reply: u64, item: &str, index: u64) {
        if let Some(reply) = self.reply(reply) {
            reply.place(Some((item, index)), None);
        }
    }

    /// Cut `reply` once, where playback stopped. While it is still open its
    /// client calls end with it. Returns each unheard part with where in it
    /// playback stopped, including the last part while generation continues,
    /// since more of it may come.
    pub(crate) fn cut<W: LiveWire, E>(
        &mut self,
        reply: u64,
        played: Duration,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<Option<Vec<(String, u64, Duration)>>, Stop> {
        let format = self.format;
        let cut = self.reply(reply).ok_or(LiveError::UnknownReply(reply))?;
        if cut.heard.is_some() {
            return Ok(None);
        }
        let heard = played.min(format.duration(cut.bytes()));
        cut.heard = Some(heard);
        let open = !cut.ended;
        let growing = open.then(|| cut.parts.len().saturating_sub(1));
        let unheard = cut.placed().enumerate().filter_map(|(at, (start, part))| {
            let within = heard.saturating_sub(format.duration(start));
            (format.duration(part.end) > heard || growing == Some(at))
                .then(|| (part.item.clone(), part.index, within))
        });
        let unheard = unheard.collect();
        if open {
            self.retire(reply, CallClosed::Cut, out)?;
        }
        Ok(Some(unheard))
    }

    /// Cut `reply` on this side only, without requesting wire truncation.
    pub(crate) fn local_cut<W: LiveWire, E>(
        &mut self,
        reply: u64,
        played: Duration,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), Stop> {
        if self.cut(reply, played, out)?.is_some() {
            out.emit(LiveEvent::NotTruncated { reply })?;
        }
        Ok(())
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
            let heard = reply.heard?;
            let mut parts = reply.placed();
            let (start, _) = parts.find(|(_, part)| part.item == item && part.index == index)?;
            let start = format.duration(start);
            (start <= heard).then_some((reply.number, start.saturating_add(end)))
        })
    }

    /// End `reply` with `status` and `why`, or as cut (`ReplyEndReason::Cut`)
    /// if it was cut. Return the end event only on the first end.
    pub(crate) fn end<E>(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        why: ReplyEndReason,
    ) -> Option<LiveEvent<E>> {
        let current = self.reply(reply)?;
        if std::mem::replace(&mut current.ended, true) {
            return None;
        }
        let (status, why) = if current.heard.is_some() {
            (ReplyStatus::Cut, ReplyEndReason::Cut)
        } else {
            (status, why)
        };
        current.failed = matches!(status, ReplyStatus::Other(_));
        Some(LiveEvent::ReplyEnded { reply, status, why })
    }

    /// Whether `reply` currently has any tool call waiting for a result.
    pub(crate) fn has_waiting_calls(&self, reply: u64) -> bool {
        self.kept
            .iter()
            .any(|kept| kept.number == reply && kept.pending().next().is_some())
    }

    /// Whether `reply` goes on, or made a call whose result this side has not given.
    pub(crate) fn awaits(&self, reply: u64) -> bool {
        let awaits = |kept: &Reply| kept.number == reply && (!kept.ended || kept.awaits());
        self.kept.iter().any(awaits)
    }

    /// A provider interruption applies to the whole reply as received so far.
    pub(crate) fn interrupt<W: LiveWire, E>(
        &mut self,
        reply: u64,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        match self.cut(reply, Duration::MAX, out) {
            Err(Stop::Failed(error)) => Err(error),
            Ok(_) | Err(Stop::Refused(_)) => Ok(()),
        }
    }

    /// Retire calls before reporting the first provider end, unless their
    /// results are due after this reply.
    pub(crate) fn provider_end<W: LiveWire, E>(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        retire: bool,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        let why = if status == ReplyStatus::Cut {
            ReplyEndReason::Cut
        } else {
            ReplyEndReason::Provider
        };
        if let Some(ended) = self.end(reply, status, why) {
            if retire {
                self.retire(reply, CallClosed::ReplyEnded, out)?;
            }
            out.emit(ended)?;
        }
        Ok(())
    }

    /// Whether `reply` was cut and has not ended.
    pub(crate) fn is_cut(&self, reply: u64) -> bool {
        let cut = |kept: &Reply| kept.number == reply && !kept.ended && kept.heard.is_some();
        self.kept.iter().any(cut)
    }

    /// Note the call `id` of `reply`. Its announcement, if it is to be
    /// announced: an open reply made it, and no kept reply made a call of
    /// that id before. A backend call outlives a cut and the keeping of its
    /// reply.
    ///
    /// # Errors
    ///
    /// A call whose id an outstanding call of the other kind holds fails the
    /// session.
    pub(crate) fn announce<E>(
        &mut self,
        reply: u64,
        id: &str,
        caller: Caller<'_>,
        arguments: String,
    ) -> Result<Option<LiveEvent<E>>, ProviderError> {
        let clash = match (self.tracked(id), &caller) {
            (Some(Owed::Backend), Caller::Client(_))
            | (Some(Owed::Waiting(_) | Owed::Given { .. }), Caller::Backend(_)) => true,
            (Some(_), _) => return Ok(None),
            (None, _) => false,
        };
        let Some(made) = self.reply(reply).filter(|reply| reply.accepts_input()) else {
            return Ok(None);
        };
        if clash {
            return Err(ProviderError::response(
                ResponseFault::Malformed,
                "a live session with a backend and a client tool call of one id",
            ));
        }
        if made.calls.len() == CALLS {
            return Err(too_many("tool calls in one reply"));
        }
        let (name, answer) = match caller {
            Caller::Client(name) => (name.to_owned(), Owed::Waiting(name.to_owned())),
            Caller::Backend(name) => (name, Owed::Backend),
        };
        let call = id.to_owned();
        made.calls.push(Call {
            id: call.clone(),
            answer,
        });
        Ok(Some(LiveEvent::ToolCall {
            reply,
            call,
            name,
            arguments,
        }))
    }

    /// Batch limit for an unnamed reply. Only an open, uncut reply can
    /// admit a batch alongside existing calls.
    pub(crate) fn remaining_call_capacity(&self) -> usize {
        self.kept
            .back()
            .filter(|reply| reply.accepts_input())
            .map_or(CALLS, |reply| CALLS.saturating_sub(reply.calls.len()))
    }

    /// A call id stays reserved while detached or in a kept reply.
    fn tracked(&self, id: &str) -> Option<&Owed> {
        let detached = self.detached.iter().map(|(_, call)| call);
        let kept = self.kept.iter().flat_map(|reply| &reply.calls);
        let call = detached.chain(kept).find(|call| call.id == id)?;
        Some(&call.answer)
    }

    /// Whether a tracked call has the id `id`.
    pub(crate) fn made(&self, id: &str) -> bool {
        self.tracked(id).is_some()
    }

    /// Whether a backend call of the id `id` still waits for its result.
    pub(crate) fn awaits_backend(&self, id: &str) -> bool {
        matches!(self.tracked(id), Some(Owed::Backend))
    }

    fn calls_mut(&mut self) -> impl Iterator<Item = (u64, &mut Call)> {
        let detached = self.detached.iter_mut().map(|(reply, call)| (*reply, call));
        let kept = self.kept.iter_mut().flat_map(|reply| {
            let number = reply.number;
            reply.calls.iter_mut().map(move |call| (number, call))
        });
        detached.chain(kept)
    }

    fn waiting(&mut self, reply: u64, id: &str) -> Result<&mut Owed, LiveError> {
        self.calls_mut()
            .find(|(owner, call)| {
                *owner == reply
                    && call.id == id
                    && matches!(call.answer, Owed::Waiting(_) | Owed::Backend)
            })
            .map(|(_, call)| &mut call.answer)
            .ok_or_else(|| LiveError::UnknownCall(id.to_owned()))
    }

    pub(crate) fn name(&mut self, reply: u64, id: &str) -> Result<&str, LiveError> {
        match self.waiting(reply, id)? {
            Owed::Waiting(name) => Ok(name),
            _ => Err(LiveError::UnknownCall(id.to_owned())),
        }
    }

    /// Select the result route only after checking both the reply and the call id.
    pub(crate) fn backend_result(&mut self, reply: u64, id: &str) -> Result<bool, LiveError> {
        Ok(matches!(self.waiting(reply, id)?, Owed::Backend))
    }

    /// Hold the result `payload` until it is [`Self::due`], or `alone` until its machine
    /// may send anything.
    pub(crate) fn answer(
        &mut self,
        reply: u64,
        id: &str,
        payload: String,
        alone: bool,
    ) -> Result<(), LiveError> {
        *self.waiting(reply, id)? = Owed::Given { payload, alone };
        Ok(())
    }

    /// The results that go now, in the order their calls were made: those of the replies
    /// that `may_go`, and those that wait for no other. Each with its reply and call.
    /// Settle one with [`Self::queued`] only once it was sent: a failed send leaves it to
    /// the session's terminal drain.
    pub(crate) fn due(&self, may_go: impl Fn(&Reply) -> bool) -> Vec<(u64, String, String)> {
        let mut due = Vec::new();
        for reply in &self.kept {
            let all = may_go(reply);
            for call in &reply.calls {
                if let Owed::Given { payload, alone } = &call.answer
                    && (all || *alone)
                {
                    due.push((reply.number, call.id.clone(), payload.clone()));
                }
            }
        }
        due
    }

    /// Whether a result was given and not sent.
    pub(crate) fn holds(&self) -> bool {
        let mut calls = self.kept.iter().flat_map(|reply| &reply.calls);
        calls.any(|call| matches!(call.answer, Owed::Given { .. }))
    }

    /// Only the transition out of an outstanding state emits a terminal event.
    fn finish<W: LiveWire, E>(
        &mut self,
        mut select: impl FnMut(u64, &Call) -> bool,
        why: Option<&CallClosed>,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        for (reply, call) in self.calls_mut() {
            if matches!(call.answer, Owed::Done) || !select(reply, call) {
                continue;
            }
            let end = match why {
                None => CallEnd::Queued,
                Some(why) => CallEnd::Closed {
                    why: why.clone(),
                    unsent: matches!(call.answer, Owed::Given { .. }),
                },
            };
            out.emit(LiveEvent::ToolCallEnded {
                reply,
                call: call.id.clone(),
                end,
            })?;
            call.answer = Owed::Done;
        }
        self.detached
            .retain(|(_, call)| !matches!(call.answer, Owed::Done));
        Ok(())
    }

    pub(crate) fn queued<W: LiveWire, E>(
        &mut self,
        id: &str,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.finish(|_, call| call.id == id, None, out)
    }

    pub(crate) fn cancel<W: LiveWire, E>(
        &mut self,
        id: &str,
        why: CallClosed,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.finish(|_, call| call.id == id, Some(&why), out)
    }

    fn retire<W: LiveWire, E>(
        &mut self,
        reply: u64,
        why: CallClosed,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.finish(
            |number, call| number == reply && !matches!(call.answer, Owed::Backend),
            Some(&why),
            out,
        )
    }

    /// Settle calls and replies on a failed step before returning its error.
    pub(crate) fn finish_turn<W: LiveWire, E>(
        &mut self,
        turn: Result<ControlFlow<()>, ProviderError>,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        if turn.is_err() {
            self.close(CallClosed::MachineFailed, out)?;
        }
        turn
    }

    /// Settle calls and replies before reporting the link's own end.
    pub(crate) fn link_end<W: LiveWire, E>(
        &mut self,
        end: Result<Option<Close>, ProviderError>,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let why = match &end {
            Ok(close) => LiveError::from_close(close.as_ref()),
            Err(_) => LiveError::abnormal("link failed"),
        };
        self.close(CallClosed::Session(why), out)?;
        super::closed(end?, out)
    }

    pub(crate) fn local_close<W: LiveWire, E>(
        &mut self,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.close(CallClosed::LocalClose, out)?;
        out.close(None);
        Ok(())
    }

    /// The session is over: no call is waiting and no reply is open.
    pub(crate) fn close<W: LiveWire, E>(
        &mut self,
        why: CallClosed,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.finish(|_, _| true, Some(&why), out)?;
        let kept: Vec<u64> = self.kept.iter().map(|reply| reply.number).collect();
        for reply in kept {
            if let Some(ended) = self.end(reply, ReplyStatus::Cut, ReplyEndReason::Session) {
                out.emit(ended)?;
            }
        }
        Ok(())
    }

    /// Where the next reply would find no room, close the calls of an ended one, which the
    /// application did not answer: the oldest that failed, or else the oldest.
    pub(crate) fn make_room<W: LiveWire, E>(
        &mut self,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        let settled = |reply: &Reply| {
            let mut calls = reply.pending();
            reply.ended && calls.all(|call| matches!(call.answer, Owed::Backend))
        };
        if self.kept.len() < KEPT || self.kept.iter().any(settled) {
            return Ok(());
        }
        let ended = self.kept.iter().filter(|reply| reply.ended);
        match ended.min_by_key(|reply| !reply.failed) {
            Some(oldest) => self.retire(oldest.number, CallClosed::Evicted, out),
            None => Ok(()),
        }
    }

    /// Backend tools and client delegations have independent id spaces.
    pub(crate) fn waiting_clients(&self) -> impl Iterator<Item = &str> {
        self.kept
            .iter()
            .flat_map(|reply| &reply.calls)
            .filter(|call| matches!(call.answer, Owed::Waiting(_)))
            .map(|call| call.id.as_str())
    }

    /// How many chunks of audio were held back.
    pub(crate) fn held(&self) -> u64 {
        self.held
    }
}

pub(crate) fn contains_token(haystack: &str, needle: &str) -> bool {
    let is_id = |&byte: &u8| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-';
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let pos = start + rel;
        let before = bytes.get(..pos).and_then(|prefix| prefix.last());
        let after = bytes.get(pos + needle.len());
        if !before.is_some_and(is_id) && !after.is_some_and(is_id) {
            return true;
        }
        // A later match may overlap this one.
        let Some(first) = haystack.get(pos..).and_then(|s| s.chars().next()) else {
            break;
        };
        start = pos + first.len_utf8();
    }
    false
}
