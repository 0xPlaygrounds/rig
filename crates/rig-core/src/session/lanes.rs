//! The lane table: the one owner of every lane's two halves. Every lane call
//! of a machine, every frame and lane event of an edge and every hand-over
//! goes through [`Lanes`], and nothing else decides what a lane's state
//! allows. The main lane is always held; another is held from its first
//! send or the peer's `Opened` until neither half is live. A lane that is
//! not held is not open.
//!
//! The table touches no link, clock or waker. Refusals leave it unchanged.
//! A hand-over goes one step at a time: [`Lanes::offer`] names the next lane with a frame,
//! [`Lanes::take`] gives the frame once the edge is ready, and
//! [`Lanes::sent`] records that the edge took it.

#![deny(
    clippy::arithmetic_side_effects,
    clippy::wildcard_enum_match_arm,
    unused_must_use
)]

use std::collections::VecDeque;
use std::time::Duration;

use super::Limits;
use super::units::{At, Bytes, Count, Owed, tally};
use crate::error::{EndedBy, LinkError, ProviderError};
use crate::link::{Dir, End, Lane, LaneEvent, Protocol, Sent};

struct Queued<U> {
    frame: U,
    /// When the frame is dropped if still queued; `None` for a reliable one.
    until: Option<At>,
    size: Bytes,
    /// When it was queued.
    at: At,
}

/// The sending half of a held lane.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sending {
    /// The lane has no sending half at this endpoint.
    None,
    Open,
    /// This side finished it: the end is handed over once its queue is empty.
    Finishing,
    /// The peer stopped it, and the machine has not let it go yet.
    Stopped,
    Over(EndedBy),
}

/// One held lane: its sending half with the frames not yet handed to the
/// edge, and whether its receiving half is open.
struct Held<L, U> {
    lane: L,
    queue: VecDeque<Queued<U>>,
    send: Sending,
    hears: bool,
    /// When the lane came to hold a reliable frame, having held none, or last had a frame taken, whichever is later.
    moved: At,
}

/// Why the session let go of a frame it held.
#[derive(Clone, Copy)]
enum Dropped {
    Expired,
    Evicted,
    Cleared,
    Refused,
}

/// Compact lane-level counters kept inside [`Lanes`], avoiding duplicating
/// derived queue/edge fields in every session's [`Tx`](super::Tx).
#[derive(Clone, Copy, Default)]
pub(super) struct LaneStats {
    pub(super) taken: u64,
    pub(super) taken_expirable: u64,
    pub(super) reliable_main_taken: u64,
    pub(super) datagrams_taken: u64,
    pub(super) expired: u64,
    pub(super) evicted: u64,
    pub(super) cleared: u64,
    pub(super) refused: u64,
    pub(super) dropped_bytes: u64,
}

impl LaneStats {
    /// Record the frame and its bytes together, whatever the cause.
    fn record_drop(&mut self, why: Dropped, size: Bytes) {
        let count = match why {
            Dropped::Expired => &mut self.expired,
            Dropped::Evicted => &mut self.evicted,
            Dropped::Cleared => &mut self.cleared,
            Dropped::Refused => &mut self.refused,
        };
        tally(count, 1);
        tally(&mut self.dropped_bytes, size.total());
    }
}

impl<L: Lane, U> Held<L, U> {
    /// A lane as it opens, whoever opens it: the halves its direction has.
    fn new(lane: L, now: At) -> Self {
        let send = match lane.dir() {
            Dir::Down => Sending::None,
            Dir::Both | Dir::Up => Sending::Open,
        };
        Self {
            lane,
            queue: VecDeque::new(),
            send,
            hears: lane.dir() != Dir::Up,
            moved: now,
        }
    }

    /// Whether a half is still open, or waits for the machine to let it go.
    fn live(&self) -> bool {
        let sends = match self.send {
            Sending::None | Sending::Over(_) => false,
            Sending::Open | Sending::Finishing | Sending::Stopped => true,
        };
        self.hears || sends
    }

    /// Whether the lane has a reliable frame queued.
    fn holds(&self) -> bool {
        self.queue.iter().any(|queued| queued.until.is_none())
    }

    fn shed(
        &mut self,
        stats: &mut LaneStats,
        why: Dropped,
        mut gone: impl FnMut(&Queued<U>) -> bool,
    ) {
        self.queue.retain(|queued| {
            let drop_frame = gone(queued);
            if drop_frame {
                stats.record_drop(why, queued.size);
            }
            !drop_frame
        });
    }

    /// Keep the longest suffix of expirable frames that fits beside `size`.
    /// Count backwards so even a saturated byte total never needs subtraction.
    fn make_room(&mut self, size: Bytes, limits: Limits, stats: &mut LaneStats) {
        let mut frames = Count::ZERO;
        let mut bytes = Bytes::default();
        let last = self.queue.iter().rposition(|q| {
            if q.until.is_none() {
                return false;
            }
            frames = frames.plus(Count::ONE);
            bytes = bytes.plus(q.size);
            frames.get() >= limits.expirable_frames || !bytes.fits(size, limits.expirable_bytes)
        });
        if let Some(last) = last {
            let mut prefix = 0..=last;
            self.shed(stats, Dropped::Evicted, |q| {
                prefix.next().is_some() && q.until.is_some()
            });
        }
    }
}

fn name(lane: impl Lane) -> String {
    format!("{lane:?}")
}

/// Where a hand-over's scan of the lanes is: the class of frame it offers,
/// and the next lane to look at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Scan {
    expirable: bool,
    index: usize,
}

impl Scan {
    /// Before the first lane's reliable head.
    pub(crate) const START: Self = Self {
        expirable: false,
        index: 0,
    };
}

/// What the table needs to count a frame it let go of to the edge: made by
/// [`Lanes::take`] and given back to [`Lanes::sent`] once the edge took the
/// frame. One that is dropped instead counts nothing: the frame went with the link.
#[must_use = "a frame taken from its lane is counted as sent, or goes with the link"]
#[derive(Debug)]
pub(crate) struct Receipt<L> {
    lane: L,
    expirable: bool,
}

/// What a ready lane's head was.
pub(crate) enum Taken<L, U> {
    /// A frame for the edge, with what counts it.
    Frame(Owed<U>, Receipt<L>),
    /// An expirable frame whose time had come: dropped and counted.
    Expired,
    /// The lane holds no frame.
    Nothing,
}

/// The lanes a session holds, what each has queued, and the lane ends not
/// handed to the edge yet. The main lane is always held.
pub(super) struct Lanes<P: Protocol> {
    main: Held<P::Lane, P::Up>,
    /// The other held lanes, by first use.
    rest: Vec<Held<P::Lane, P::Up>>,
    /// Lane ends not handed to the edge yet, in the order they were listed: a
    /// reset and a stop at their call, a finish by [`Lanes::next_end`].
    ends: VecDeque<(P::Lane, End)>,
    pub(super) limits: Limits,
    /// The lane whose refusal at readiness waits for what the edge holds:
    /// it is asked for again at each hand-over, with or without a frame.
    pub(super) refused: Option<P::Lane>,
    /// What was taken and dropped. What is queued now is counted from the queues.
    pub(super) stats: LaneStats,
    /// The time of the step or turn in progress.
    pub(super) now: At,
}

impl<P: Protocol> Default for Lanes<P> {
    fn default() -> Self {
        Self {
            main: Held::new(P::Lane::MAIN, At::default()),
            rest: Vec::new(),
            ends: VecDeque::new(),
            limits: Limits::default(),
            refused: None,
            stats: LaneStats::default(),
            now: At::default(),
        }
    }
}

impl<P: Protocol> Lanes<P> {
    fn held(&mut self, lane: P::Lane) -> Option<(&mut Held<P::Lane, P::Up>, &mut LaneStats)> {
        let out = std::iter::once(&mut self.main)
            .chain(&mut self.rest)
            .find(|out| out.lane == lane)?;
        Some((out, &mut self.stats))
    }

    fn find(&self, lane: P::Lane) -> Option<&Held<P::Lane, P::Up>> {
        self.all().find(|out| out.lane == lane)
    }

    pub(super) fn hears(&self, lane: P::Lane) -> bool {
        self.find(lane).is_some_and(|out| out.hears)
    }

    fn all(&self) -> impl Iterator<Item = &Held<P::Lane, P::Up>> {
        std::iter::once(&self.main).chain(&self.rest)
    }

    /// A datagram left its queue to make room: dropped, and counted.
    pub(super) fn evicted(&mut self, size: usize) {
        self.stats.record_drop(Dropped::Evicted, Bytes::of(size));
    }

    /// What the edge said to a datagram of `size`.
    pub(super) fn posted(&mut self, sent: Sent, size: Bytes) {
        match sent {
            Sent::Taken => tally(&mut self.stats.datagrams_taken, 1),
            Sent::Dropped => self.stats.record_drop(Dropped::Refused, size),
        }
    }

    /// Send `frame` on `lane`, opening it only after all checks have passed.
    pub(super) fn send(
        &mut self,
        lane: P::Lane,
        frame: P::Up,
        until: Option<Duration>,
    ) -> Result<(), ProviderError> {
        let size = Bytes::of(P::size(&frame));
        let wrong_way = || LinkError::WrongWay { lane: name(lane) }.into();
        if lane.dir() == Dir::Down {
            return Err(wrong_way());
        }
        let held = self.find(lane);
        let by = match held.map(|out| out.send) {
            None | Some(Sending::Open) => None,
            Some(Sending::Finishing) => Some(EndedBy::Finished),
            Some(Sending::Stopped) => Some(EndedBy::PeerStopped),
            Some(Sending::Over(by)) => Some(by),
            Some(Sending::None) => return Err(wrong_way()),
        };
        if let Some(by) = by {
            let lane = name(lane);
            return Err(LinkError::Ended { lane, by }.into());
        }
        let (at, limits) = (self.now, self.limits);
        let opens = held.is_none();
        let full = opens && !self.room();
        if until.is_none() || full {
            let (frames, bytes) = self.reliable();
            if full
                || frames.get() >= limits.reliable_frames
                || !bytes.fits(size, limits.reliable_bytes)
            {
                return Err(LinkError::Full {
                    lane: name(lane),
                    frames: frames.get(),
                    bytes: bytes.get(),
                }
                .into());
            }
        }
        if opens {
            self.rest.push(Held::new(lane, at));
        }
        let found = self.rest.iter_mut().find(|out| out.lane == lane);
        let out = found.unwrap_or(&mut self.main);
        if until.is_some() {
            if limits.expirable_frames == 0 || size.get() > limits.expirable_bytes {
                self.stats.record_drop(Dropped::Evicted, size);
                return Ok(());
            }
            out.make_room(size, limits, &mut self.stats);
        } else if !out.holds() {
            out.moved = at;
        }
        out.queue.push_back(Queued {
            frame,
            until: until.map(At::of),
            size,
            at,
        });
        Ok(())
    }

    /// Drop the expirable frames queued on `lane`, and say how many.
    pub(super) fn clear(&mut self, lane: P::Lane) -> usize {
        let Some((out, stats)) = self.held(lane) else {
            return 0;
        };
        let before = out.queue.len();
        out.shed(stats, Dropped::Cleared, |q| q.until.is_some());
        before.saturating_sub(out.queue.len())
    }

    /// End the receiving half for a stop, the sending half for a finish or reset.
    pub(super) fn end(&mut self, lane: P::Lane, how: End) -> Result<(), ProviderError> {
        let lacks = match how {
            End::Stop(_) => Dir::Up,
            End::Finish | End::Reset(_) => Dir::Down,
        };
        if lane.dir() == lacks {
            return Err(LinkError::WrongWay { lane: name(lane) }.into());
        }
        let not_open = || LinkError::NotOpen { lane: name(lane) }.into();
        let Some((out, stats)) = self.held(lane) else {
            return Err(not_open());
        };
        match (how, out.send) {
            (End::Stop(_), _) => {
                if !out.hears {
                    return Err(not_open());
                }
                out.hears = false;
                self.ends.push_back((lane, how));
            }
            (End::Finish | End::Reset(_), Sending::None | Sending::Over(_)) => {
                return Err(not_open());
            }
            (End::Finish | End::Reset(_), Sending::Stopped) => {
                out.send = Sending::Over(EndedBy::PeerStopped);
            }
            (End::Finish, Sending::Open | Sending::Finishing) => out.send = Sending::Finishing,
            (End::Reset(_), Sending::Open | Sending::Finishing) => {
                out.shed(stats, Dropped::Cleared, |_| true);
                out.send = Sending::Over(EndedBy::Reset);
                self.ends.push_back((lane, how));
            }
        }
        self.rest.retain(Held::live);
        Ok(())
    }

    /// The edge delivered a frame (`None`) or an event of `lane`. Whether
    /// the machine is stepped with it: only what a half's state allows is.
    pub(super) fn heard(&mut self, lane: P::Lane, event: Option<LaneEvent>) -> bool {
        let (now, room) = (self.now, self.room());
        let Some((out, stats)) = self.held(lane) else {
            let opens = room && event == Some(LaneEvent::Opened) && lane.dir() != Dir::Up;
            if opens {
                self.rest.push(Held::new(lane, now));
            }
            return opens;
        };
        match event {
            None => out.hears,
            Some(LaneEvent::Opened) => false,
            Some(LaneEvent::Finished | LaneEvent::Reset(_)) => {
                let heard = std::mem::take(&mut out.hears);
                self.rest.retain(Held::live);
                heard
            }
            Some(LaneEvent::Stopped(_)) => {
                match out.send {
                    Sending::Open | Sending::Finishing => {}
                    Sending::None | Sending::Stopped | Sending::Over(_) => return false,
                }
                out.send = Sending::Stopped;
                out.shed(stats, Dropped::Cleared, |_| true);
                true
            }
        }
    }

    /// The next lane to offer the edge, from `from` on: reliable lane heads
    /// first, then expirable ones, each lane on its own. With it, where the
    /// scan goes on if the edge is not ready for that lane.
    pub(super) fn offer(&self, from: Scan) -> Option<(P::Lane, Scan)> {
        let heads = |expirable: bool, index: usize| {
            let mut heads = self.all().enumerate().skip(index);
            heads.find_map(|(index, out)| {
                let head = out.queue.front()?;
                let index = index.saturating_add(1);
                let next = Scan { expirable, index };
                (head.until.is_some() == expirable).then_some((out.lane, next))
            })
        };
        match from.expirable {
            false => heads(false, from.index).or_else(|| heads(true, 0)),
            true => heads(true, from.index),
        }
    }

    /// The edge is ready for `lane` at `now`: its head leaves the queue.
    /// Readiness, or the step before, may have taken the frame past its
    /// time, so expiry is decided here, at the time of the admission.
    pub(super) fn take(&mut self, lane: P::Lane, now: At) -> Taken<P::Lane, P::Up> {
        let head = self.held(lane).and_then(|(out, _)| out.queue.pop_front());
        let Some(queued) = head else {
            return Taken::Nothing;
        };
        if queued.until.is_some_and(|until| until <= now) {
            self.stats.record_drop(Dropped::Expired, queued.size);
            return Taken::Expired;
        }
        let expirable = queued.until.is_some();
        Taken::Frame(Owed::new(queued.frame), Receipt { lane, expirable })
    }

    /// The edge took the frame `receipt` is for, at `now`: the stuck bound
    /// of its lane runs from the time the edge had the frame.
    pub(super) fn sent(&mut self, receipt: Receipt<P::Lane>, now: At) {
        let Receipt { lane, expirable } = receipt;
        if let Some((out, _)) = self.held(lane) {
            out.moved = now;
        }
        tally(&mut self.stats.taken, 1);
        tally(&mut self.stats.taken_expirable, u64::from(expirable));
        if lane == P::Lane::MAIN && !expirable {
            tally(&mut self.stats.reliable_main_taken, 1);
        }
    }

    /// The next lane end that is due: a reset and a stop from their call,
    /// a finish once its lane's queue is empty.
    pub(super) fn next_end(&mut self) -> Option<(P::Lane, End)> {
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            if out.send == Sending::Finishing && out.queue.is_empty() {
                out.send = Sending::Over(EndedBy::Finished);
                self.ends.push_back((out.lane, End::Finish));
            }
        }
        self.rest.retain(Held::live);
        // The few ends there are leave in the order they became due.
        self.ends.pop_front()
    }

    /// Whether any lane holds a frame.
    pub(super) fn holds(&self) -> bool {
        self.all().any(|out| !out.queue.is_empty())
    }

    /// Whether a frame or a lane end waits for the edge.
    pub(super) fn waits(&self) -> bool {
        let waits = |out: &Held<_, _>| !out.queue.is_empty() || out.send == Sending::Finishing;
        self.all().any(waits) || !self.ends.is_empty()
    }

    /// Count both classes and measure the oldest reliable head in one pass.
    pub(super) fn backlog(&self) -> (usize, usize, Option<Duration>) {
        let (mut reliable, mut expirable) = (Count::ZERO, Count::ZERO);
        let mut oldest = None;
        for out in self.all() {
            let mut first = None;
            for frame in &out.queue {
                if frame.until.is_some() {
                    expirable = expirable.plus(Count::ONE);
                } else {
                    reliable = reliable.plus(Count::ONE);
                    first.get_or_insert(frame.at);
                }
            }
            oldest = oldest.max(first.map(|at| self.now.since(at)));
        }
        (reliable.get(), expirable.get(), oldest)
    }

    /// Drop the expirable frames whose time has come, or all of them when the
    /// link is closing; otherwise fail if a lane that holds reliable frames
    /// had none of its frames taken for too long.
    pub(super) fn keep(&mut self, now: At, closing: bool) -> Result<(), ProviderError> {
        self.now = now;
        let why = if closing {
            Dropped::Cleared
        } else {
            Dropped::Expired
        };
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            out.shed(&mut self.stats, why, |q| {
                q.until.is_some_and(|until| closing || until <= now)
            });
        }
        let Some(stuck) = self.limits.stuck.filter(|_| !closing) else {
            return Ok(());
        };
        for out in self.all() {
            let idle = now.since(out.moved);
            if out.holds() && idle >= stuck {
                let lane = name(out.lane);
                return Err(LinkError::Stuck { lane, idle }.into());
            }
        }
        Ok(())
    }

    /// When the session must look at its queues again: the next expiry, or
    /// the stuck bound, which a close replaces with its own.
    pub(super) fn wake_at(&self, closing: bool) -> Option<At> {
        let queued = self.all().flat_map(|out| &out.queue);
        let expiry = queued.filter_map(|queued| queued.until).min();
        let moved = self.all().filter(|out| out.holds()).map(|out| out.moved);
        let stuck = self.limits.stuck.filter(|_| !closing).zip(moved.min());
        // A bound past what a `Duration` holds arms no timer.
        let stuck = stuck.and_then(|(stuck, moved)| moved.after(stuck));
        [expiry, stuck].into_iter().flatten().min()
    }

    /// The lanes held, the main lane among them.
    pub(super) fn count(&self) -> usize {
        self.rest.len().saturating_add(1)
    }

    /// Whether the session is under the lane limit. A lane end not handed
    /// over yet counts, so the ends that wait are bounded: a lane has at
    /// most two, and a new lane needs room counting them.
    fn room(&self) -> bool {
        self.count().saturating_add(self.ends.len()) < self.limits.lanes.max(1)
    }

    pub(super) fn queued(&self, lane: P::Lane) -> usize {
        self.find(lane).map_or(0, |out| out.queue.len())
    }

    /// The next reliable main frame's position. Expirable frames may disappear
    /// before hand-over and other lanes may pass the main lane.
    pub(super) fn next_reliable_main(&self) -> Option<u64> {
        let ahead = self.main.queue.iter().filter(|q| q.until.is_none()).count();
        self.stats
            .reliable_main_taken
            .checked_add(u64::try_from(ahead).ok()?)?
            .checked_add(1)
    }

    /// What counts against the shared reliable frame and byte limits.
    fn reliable(&self) -> (Count, Bytes) {
        let queued = self.all().flat_map(|lane| &lane.queue);
        queued
            .filter(|item| item.until.is_none())
            .fold((Count::ZERO, Bytes::default()), |(frames, bytes), item| {
                (frames.plus(Count::ONE), bytes.plus(item.size))
            })
    }

    pub(super) fn holds_reliable(&self) -> bool {
        self.all().any(Held::holds)
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
