//! Reply tracking for a live voice session: kept replies, audio parts, cuts,
//! and pending tool calls.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use bytes::Bytes;

use super::{AudioChunk, AudioFormat, LiveError, LiveEvent, LiveWire, ReplyStatus, SilenceLevel};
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
    /// Local tracking reached its limit.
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
    /// A backend tool round survives playback cuts and native client decisions.
    Backend,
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

    /// Whether the reply ended and only backend calls of it are outstanding.
    fn leaves_backend_only(&self) -> bool {
        let free = |call: &Call| matches!(call.answer, Owed::Done | Owed::Backend);
        self.ended() && self.calls.iter().all(free)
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
pub(crate) struct Due<'a> {
    pub(crate) call: String,
    pub(crate) output: &'a str,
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
/// ended with no call waiting, or else of the oldest that ended with only
/// backend calls outstanding. Those calls stay tracked under their reply's
/// number, up to `KEPT * CALLS` of them. Where there is no such reply, or a
/// reply makes a thirty-third call, the session fails. So does a call whose
/// id an outstanding call of the other kind holds.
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

    /// Begin the next reply and return its number, from 1.
    pub(crate) fn start(&mut self) -> Result<u64, ProviderError> {
        if self.kept.len() == KEPT {
            let settled = |reply: &Reply| reply.ended() && !reply.waits();
            let oldest = self.kept.iter().position(settled);
            let oldest = oldest.or_else(|| self.kept.iter().position(Reply::leaves_backend_only));
            let oldest = oldest.ok_or_else(|| too_many("replies in progress"))?;
            let waits = |call: &Call| !matches!(call.answer, Owed::Done);
            let leaving = self.kept.get(oldest).map(|reply| reply.calls.iter());
            let leaving = leaving.map_or(0, |calls| calls.filter(|&call| waits(call)).count());
            if self.detached.len().saturating_add(leaving) > KEPT.saturating_mul(CALLS) {
                return Err(too_many("backend tool calls in progress"));
            }
            if let Some(gone) = self.kept.remove(oldest) {
                let number = gone.number;
                let calls = gone.calls.into_iter().filter(waits);
                self.detached.extend(calls.map(|call| (number, call)));
            }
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

    /// For streams without reply ids, announce the reply on its first event.
    pub(crate) fn current<W: LiveWire, E>(
        &mut self,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<u64, ProviderError> {
        if let Some(reply) = self.open() {
            return Ok(reply);
        }
        let reply = self.start()?;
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
    /// of the audio that came if that is sooner. The machine retires affected
    /// calls separately. `Ok(None)` for one already cut. Otherwise each part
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
            Stage::Open => Stage::Cut(heard),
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

    /// A local-only cut retires calls once, without requesting wire truncation.
    pub(crate) fn local_cut<W: LiveWire, E>(
        &mut self,
        reply: u64,
        played: Duration,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), super::Stop> {
        if self.cut(reply, played)?.is_some() {
            self.cut_calls(reply, out)?;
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
    /// if it was cut. Return the end event only on the first end.
    pub(crate) fn end<E>(
        &mut self,
        reply: u64,
        status: ReplyStatus,
        why: ReplyEndReason,
    ) -> Option<LiveEvent<E>> {
        let ended = self.reply(reply)?;
        let (cut, status, why) = match ended.stage {
            Stage::Open => (None, status, why),
            Stage::Cut(heard) => (Some(heard), ReplyStatus::Cut, ReplyEndReason::Cut),
            Stage::Ended(_) => return None,
        };
        ended.stage = Stage::Ended(cut);
        Some(LiveEvent::ReplyEnded { reply, status, why })
    }

    /// Whether `reply` currently has any tool call waiting for a result.
    pub(crate) fn has_waiting_calls(&self, reply: u64) -> bool {
        self.kept
            .iter()
            .find(|kept| kept.number == reply)
            .is_some_and(Reply::waits)
    }

    /// A provider interruption applies to the whole reply as received so far.
    pub(crate) fn interrupt<W: LiveWire, E>(
        &mut self,
        reply: u64,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        let _ = self.cut(reply, Duration::MAX);
        self.cut_calls(reply, out)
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
        let cut = |kept: &Reply| kept.number == reply && matches!(kept.stage, Stage::Cut(_));
        self.kept.iter().any(cut)
    }

    /// Note the call `id` of `reply`. Its announcement, if it is to be
    /// announced: an open reply made it, and no kept reply made a call of
    /// that id before.
    pub(crate) fn call<E>(
        &mut self,
        reply: u64,
        (id, name): (&str, &str),
        arguments: String,
    ) -> Result<Option<LiveEvent<E>>, ProviderError> {
        self.announce(reply, (id, name), arguments, Owed::Waiting)
    }

    /// Note the backend call `call` of `reply`, which outlives a cut and the
    /// keeping of its reply. Announced as [`Self::call`] is.
    ///
    /// # Errors
    ///
    /// As [`Self::call`], a call whose id an outstanding call of the other
    /// kind holds fails the session.
    pub(crate) fn backend_call<E>(
        &mut self,
        reply: u64,
        call: (&str, &str),
        arguments: String,
    ) -> Result<Option<LiveEvent<E>>, ProviderError> {
        self.announce(reply, call, arguments, Owed::Backend)
    }

    fn announce<E>(
        &mut self,
        reply: u64,
        (id, name): (&str, &str),
        arguments: String,
        answer: Owed,
    ) -> Result<Option<LiveEvent<E>>, ProviderError> {
        let clash = match (self.tracked(id), &answer) {
            (Some(Owed::Backend), Owed::Waiting)
            | (Some(Owed::Waiting | Owed::Given(_)), Owed::Backend) => true,
            (Some(_), _) => return Ok(None),
            (None, _) => false,
        };
        let open = |reply: &&mut Reply| matches!(reply.stage, Stage::Open);
        let Some(made) = self.reply(reply).filter(open) else {
            return Ok(None);
        };
        if clash {
            return Err(ProviderError::Response(
                "a live session with a backend and a client tool call of one id".to_owned(),
            ));
        }
        if made.calls.len() == CALLS {
            return Err(too_many("tool calls in one reply"));
        }
        let (call, name) = (id.to_owned(), name.to_owned());
        made.calls.push(Call {
            id: call.clone(),
            name: name.clone(),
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
            .filter(|reply| matches!(reply.stage, Stage::Open))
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

    fn waiting(&mut self, reply: u64, id: &str) -> Result<&mut Call, LiveError> {
        self.calls_mut()
            .find(|(owner, call)| {
                *owner == reply
                    && call.id == id
                    && matches!(call.answer, Owed::Waiting | Owed::Backend)
            })
            .map(|(_, call)| call)
            .ok_or_else(|| LiveError::UnknownCall(id.to_owned()))
    }

    pub(crate) fn name(&mut self, reply: u64, id: &str) -> Result<&str, LiveError> {
        self.waiting(reply, id).map(|call| call.name.as_str())
    }

    /// Hold the result until the reply ends.
    pub(crate) fn answer(&mut self, reply: u64, id: &str, output: String) -> Result<(), LiveError> {
        self.waiting(reply, id)?.answer = Owed::Given(output);
        Ok(())
    }

    /// Borrow the next result until the send succeeds. A failed send must
    /// leave it visible to the session's terminal drain.
    pub(crate) fn due(&self) -> Option<Due<'_>> {
        self.kept
            .iter()
            .filter(|reply| reply.ended())
            .find_map(|reply| {
                let mut pending = reply
                    .calls
                    .iter()
                    .filter(|call| !matches!(call.answer, Owed::Done));
                let (id, output) = pending.clone().find_map(|call| match &call.answer {
                    Owed::Given(output) => Some((&call.id, output)),
                    _ => None,
                })?;
                Some(Due {
                    call: id.clone(),
                    output,
                    last: pending.nth(1).is_none(),
                })
            })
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
                    unsent: matches!(call.answer, Owed::Given(_)),
                },
            };
            out.emit(LiveEvent::ToolCallEnded {
                reply,
                call: call.id.clone(),
                end,
            })?;
            call.answer = Owed::Done;
        }
        let done = |(_, call): &(u64, Call)| matches!(call.answer, Owed::Done);
        self.detached.retain(|call| !done(call));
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

    pub(crate) fn cut_calls<W: LiveWire, E>(
        &mut self,
        reply: u64,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        if self.is_cut(reply) {
            self.retire(reply, CallClosed::Cut, out)?;
        }
        Ok(())
    }

    /// Settle outstanding calls on a failed step before returning its error.
    pub(crate) fn finish_turn<W: LiveWire, E>(
        &mut self,
        turn: Result<ControlFlow<()>, ProviderError>,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        if turn.is_err() {
            self.close_calls(CallClosed::MachineFailed, out)?;
        }
        turn
    }

    pub(crate) fn local_close<W: LiveWire, E>(
        &mut self,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.close_calls(CallClosed::LocalClose, out)?;
        out.close(None);
        Ok(())
    }

    pub(crate) fn close_calls<W: LiveWire, E>(
        &mut self,
        why: CallClosed,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        self.finish(|_, _| true, Some(&why), out)
    }

    /// Backend tools and client delegations have independent id spaces.
    pub(crate) fn waiting_clients(&self) -> impl Iterator<Item = &str> {
        self.kept
            .iter()
            .flat_map(|reply| &reply.calls)
            .filter(|call| matches!(call.answer, Owed::Waiting))
            .map(|call| call.id.as_str())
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
