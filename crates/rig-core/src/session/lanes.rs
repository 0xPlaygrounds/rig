//! The lane table: the one owner of every lane's two halves. Every lane call
//! of a machine, every frame and lane event of an edge and every hand-over
//! goes through [`Lanes`], and nothing else decides what a lane's state
//! allows. The main lane is always held; another is held from its first
//! send or the peer's `Opened` until neither half is live. A lane that is
//! not held is not open.
//!
//! The table touches no link, clock or waker. A call that can be refused is
//! asked of `&self` first and committed after, and a hand-over is asked for
//! one step at a time: [`Lanes::offer`] names the next lane with a frame,
//! [`Lanes::take`] gives the frame once the edge is ready, and
//! [`Lanes::sent`] records that the edge took it.

#![deny(
    clippy::arithmetic_side_effects,
    clippy::wildcard_enum_match_arm,
    unused_must_use
)]

use std::collections::VecDeque;
use std::time::Duration;

use super::units::{At, Bytes, Count, Owed, tally};
use super::{Limits, LinkStats};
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
    expirable: Count,
    expirable_bytes: Bytes,
    send: Sending,
    hears: bool,
    /// When the lane came to hold a reliable frame, having held none, or last had a frame taken, whichever is later.
    moved: At,
}

/// What a shed took out of a lane's queue: its frames, and of them the
/// reliable ones with their exact bytes. `bytes` is the total to report,
/// and stops at `u64::MAX`.
#[derive(Default)]
struct Shed {
    frames: Count,
    bytes: u64,
    reliable: Count,
    reliable_bytes: Bytes,
}

/// Why the session let go of a frame it held.
#[derive(Clone, Copy)]
enum Dropped {
    Expired,
    Evicted,
    Cleared,
    Refused,
}

impl LinkStats {
    /// Count `frames` dropped frames of `bytes` in all: the one place a
    /// drop is counted, so no cause has a frame without its bytes.
    fn record_drop(&mut self, why: Dropped, frames: Count, bytes: u64) {
        let count = match why {
            Dropped::Expired => &mut self.expired,
            Dropped::Evicted => &mut self.evicted,
            Dropped::Cleared => &mut self.cleared,
            Dropped::Refused => &mut self.refused,
        };
        tally(count, frames.get() as u64);
        tally(&mut self.dropped_bytes, bytes);
    }
}

impl Shed {
    /// Count `frames` more frames of `bytes` in all.
    fn add(&mut self, frames: Count, bytes: u64) {
        self.frames = self.frames.plus(frames);
        tally(&mut self.bytes, bytes);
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
            expirable: Count::ZERO,
            expirable_bytes: Bytes::ZERO,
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
        self.queue.len() > self.expirable.get()
    }

    /// Drop the queued frames `gone` selects.
    fn shed(&mut self, mut gone: impl FnMut(&Queued<U>) -> bool) -> Shed {
        let mut shed = Shed::default();
        // Each class is summed apart: either sum is at most what its own cap admitted.
        let (mut expirable, mut expirable_bytes) = (Count::ZERO, Bytes::ZERO);
        self.queue.retain(|queued| {
            let goes = gone(queued);
            if goes {
                shed.add(Count::ONE, queued.size.total());
                match queued.until {
                    None => {
                        shed.reliable = shed.reliable.plus(Count::ONE);
                        shed.reliable_bytes = shed.reliable_bytes.plus(queued.size);
                    }
                    Some(_) => {
                        expirable = expirable.plus(Count::ONE);
                        expirable_bytes = expirable_bytes.plus(queued.size);
                    }
                }
            }
            !goes
        });
        self.expirable = self.expirable.less(expirable);
        self.expirable_bytes = self.expirable_bytes.less(expirable_bytes);
        shed
    }
}

fn name(lane: impl Lane) -> String {
    format!("{lane:?}")
}

/// A send the table said it would take: [`Lanes::admits`] makes one, and
/// [`Lanes::commit`] carries it out.
pub(super) struct Admit<L> {
    lane: L,
    size: Bytes,
    /// Whether the send opens its lane.
    opens: bool,
}

/// What an end the table allows does to its lane.
enum Ends {
    /// The receiving half ends, and the edge is told.
    Stop,
    /// The sending half finishes after its queue.
    Finish,
    /// A finish that is already under way.
    Again,
    /// The sending half is aborted, and the edge is told.
    Reset,
    /// The machine lets go of a lane the peer stopped: the edge has nothing to end.
    LetGo,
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
    ends: Vec<(P::Lane, End)>,
    pub(super) limits: Limits,
    /// Its `pending_reliable` is the count the reliable limit and a close read.
    pub(super) stats: LinkStats,
    reliable_bytes: usize,
    /// The time of the step or turn in progress.
    pub(super) now: At,
}

impl<P: Protocol> Default for Lanes<P> {
    fn default() -> Self {
        Self {
            main: Held::new(P::Lane::MAIN, At::default()),
            rest: Vec::new(),
            ends: Vec::new(),
            limits: Limits::default(),
            stats: LinkStats::default(),
            reliable_bytes: 0,
            now: At::default(),
        }
    }
}

impl<P: Protocol> Lanes<P> {
    fn held(&mut self, lane: P::Lane) -> Option<&mut Held<P::Lane, P::Up>> {
        match lane == P::Lane::MAIN {
            true => Some(&mut self.main),
            false => self.rest.iter_mut().find(|out| out.lane == lane),
        }
    }

    fn find(&self, lane: P::Lane) -> Option<&Held<P::Lane, P::Up>> {
        self.all().find(|out| out.lane == lane)
    }

    fn all(&self) -> impl Iterator<Item = &Held<P::Lane, P::Up>> {
        std::iter::once(&self.main).chain(&self.rest)
    }

    /// Count what a shed dropped, and take its reliable frames out of the totals.
    fn dropped(&mut self, shed: Shed, why: Dropped) {
        self.stats.record_drop(why, shed.frames, shed.bytes);
        let reliable = &mut self.stats.pending_reliable;
        *reliable = reliable.saturating_sub(shed.reliable.get());
        self.reliable_bytes = self
            .reliable_bytes
            .saturating_sub(shed.reliable_bytes.get());
    }

    /// A datagram left its queue to make room: dropped, and counted.
    pub(super) fn evicted(&mut self, size: usize) {
        let bytes = Bytes::of(size).total();
        self.stats.record_drop(Dropped::Evicted, Count::ONE, bytes);
    }

    /// What the edge said to a datagram of `size`.
    pub(super) fn posted(&mut self, sent: Sent, size: Bytes) {
        match sent {
            Sent::Taken => tally(&mut self.stats.datagrams_taken, 1),
            Sent::Dropped => {
                self.stats
                    .record_drop(Dropped::Refused, Count::ONE, size.total());
            }
        }
    }

    /// Whether a send of `size` bytes on `lane` may be queued, reliable or
    /// not. Everything that can refuse the send is asked here, of a table
    /// that does not change: no lane is opened and nothing is queued.
    pub(super) fn admits(
        &self,
        lane: P::Lane,
        size: Bytes,
        reliable: bool,
    ) -> Result<Admit<P::Lane>, ProviderError> {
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
        let (frames, bytes) = (self.stats.pending_reliable, self.reliable_bytes);
        let room = Bytes::of(bytes).fits(size, self.limits.reliable_bytes);
        let opens = held.is_none();
        if (opens && !self.room()) || (reliable && (frames >= self.limits.reliable_frames || !room))
        {
            let lane = name(lane);
            return Err(LinkError::Full {
                lane,
                frames,
                bytes,
            }
            .into());
        }
        Ok(Admit { lane, size, opens })
    }

    /// Carry out a send the table admitted: its lane opens on first use, and
    /// `frame` is queued unless it is an expirable one that can never fit.
    pub(super) fn commit(&mut self, admit: Admit<P::Lane>, frame: P::Up, until: Option<At>) {
        let Admit { lane, size, opens } = admit;
        let (at, limits) = (self.now, self.limits);
        if opens {
            self.rest.push(Held::new(lane, at));
        }
        let found = self.rest.iter_mut().find(|out| out.lane == lane);
        let out = found.unwrap_or(&mut self.main);
        // An expirable frame larger than its lane's byte cap can never fit.
        let fits = limits.expirable_frames > 0 && size.get() <= limits.expirable_bytes;
        let mut evicted = Shed::default();
        match until {
            None => {
                if !out.holds() {
                    out.moved = at;
                }
            }
            Some(_) => {
                // Room is made from the lane's oldest expirable frames.
                while fits
                    && !out.expirable.is_zero()
                    && (out.expirable.get() >= limits.expirable_frames
                        || !out.expirable_bytes.fits(size, limits.expirable_bytes))
                {
                    let mut first = true;
                    let shed = out.shed(|q| q.until.is_some() && std::mem::take(&mut first));
                    evicted.add(shed.frames, shed.bytes);
                }
                if !fits {
                    evicted.add(Count::ONE, size.total());
                } else {
                    out.expirable = out.expirable.plus(Count::ONE);
                    out.expirable_bytes = out.expirable_bytes.plus(size);
                }
            }
        }
        if until.is_none() || fits {
            out.queue.push_back(Queued {
                frame,
                until,
                size,
                at,
            });
        }
        if until.is_none() {
            self.stats.pending_reliable = self.stats.pending_reliable.saturating_add(1);
            self.reliable_bytes = self.reliable_bytes.saturating_add(size.get());
        }
        self.dropped(evicted, Dropped::Evicted);
    }

    /// Send `frame` on `lane`, which opens on first use.
    pub(super) fn send(
        &mut self,
        lane: P::Lane,
        frame: P::Up,
        until: Option<Duration>,
    ) -> Result<(), ProviderError> {
        let size = Bytes::of(P::size(&frame));
        let admit = self.admits(lane, size, until.is_none())?;
        self.commit(admit, frame, until.map(At::of));
        Ok(())
    }

    /// Drop the expirable frames queued on `lane`, and say how many.
    pub(super) fn clear(&mut self, lane: P::Lane) -> usize {
        let shed = self.held(lane).map(|out| out.shed(|q| q.until.is_some()));
        let shed = shed.unwrap_or_default();
        let frames = shed.frames.get();
        self.dropped(shed, Dropped::Cleared);
        frames
    }

    /// Whether `how` may end a half of `lane`, and what it would do. The
    /// table does not change.
    fn ends(&self, lane: P::Lane, how: End) -> Result<Ends, ProviderError> {
        let lacks = match how {
            End::Stop(_) => Dir::Up,
            End::Finish | End::Reset(_) => Dir::Down,
        };
        if lane.dir() == lacks {
            return Err(LinkError::WrongWay { lane: name(lane) }.into());
        }
        let not_open = || LinkError::NotOpen { lane: name(lane) }.into();
        let Some(out) = self.find(lane) else {
            return Err(not_open());
        };
        let ends = match how {
            End::Stop(_) => out.hears.then_some(Ends::Stop),
            End::Finish => match out.send {
                Sending::Open => Some(Ends::Finish),
                Sending::Finishing => Some(Ends::Again),
                Sending::Stopped => Some(Ends::LetGo),
                Sending::None | Sending::Over(_) => None,
            },
            End::Reset(_) => match out.send {
                Sending::Open | Sending::Finishing => Some(Ends::Reset),
                Sending::Stopped => Some(Ends::LetGo),
                Sending::None | Sending::Over(_) => None,
            },
        };
        ends.ok_or_else(not_open)
    }

    /// End a half of `lane`: its sending half for a finish or a reset, its
    /// receiving half for a stop. A call the half's state does not allow is
    /// an error and changes nothing.
    pub(super) fn end(&mut self, lane: P::Lane, how: End) -> Result<(), ProviderError> {
        let ends = self.ends(lane, how)?;
        let (mut shed, mut due) = (Shed::default(), None);
        if let Some(out) = self.held(lane) {
            match ends {
                Ends::Stop => {
                    out.hears = false;
                    due = Some(how);
                }
                Ends::Finish => out.send = Sending::Finishing,
                Ends::Again => {}
                Ends::Reset => {
                    shed = out.shed(|_| true);
                    out.send = Sending::Over(EndedBy::Reset);
                    due = Some(how);
                }
                Ends::LetGo => out.send = Sending::Over(EndedBy::PeerStopped),
            }
        }
        self.dropped(shed, Dropped::Cleared);
        self.ends.extend(due.map(|how| (lane, how)));
        self.rest.retain(Held::live);
        Ok(())
    }

    /// The edge delivered a frame (`None`) or an event of `lane`. Whether
    /// the machine is stepped with it: only what a half's state allows is.
    pub(super) fn heard(&mut self, lane: P::Lane, event: Option<LaneEvent>) -> bool {
        let (now, room) = (self.now, self.room());
        let Some(out) = self.held(lane) else {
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
                let shed = out.shed(|_| true);
                self.dropped(shed, Dropped::Cleared);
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
        let Some(out) = self.held(lane) else {
            return Taken::Nothing;
        };
        let Some(queued) = out.queue.pop_front() else {
            return Taken::Nothing;
        };
        match queued.until {
            Some(until) => {
                out.expirable = out.expirable.less(Count::ONE);
                out.expirable_bytes = out.expirable_bytes.less(queued.size);
                if until <= now {
                    let bytes = queued.size.total();
                    self.stats.record_drop(Dropped::Expired, Count::ONE, bytes);
                    return Taken::Expired;
                }
            }
            None => {
                self.stats.pending_reliable = self.stats.pending_reliable.saturating_sub(1);
                self.reliable_bytes = self.reliable_bytes.saturating_sub(queued.size.get());
            }
        }
        let expirable = queued.until.is_some();
        Taken::Frame(Owed::new(queued.frame), Receipt { lane, expirable })
    }

    /// The edge took the frame `receipt` is for, at `now`: the stuck bound
    /// of its lane runs from the time the edge had the frame.
    pub(super) fn sent(&mut self, receipt: Receipt<P::Lane>, now: At) {
        let Receipt { lane, expirable } = receipt;
        if let Some(out) = self.held(lane) {
            out.moved = now;
        }
        tally(&mut self.stats.taken, 1);
        tally(&mut self.stats.taken_expirable, u64::from(expirable));
    }

    /// The next lane end that is due: a reset and a stop from their call,
    /// a finish once its lane's queue is empty.
    pub(super) fn next_end(&mut self) -> Option<(P::Lane, End)> {
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            if out.send == Sending::Finishing && out.queue.is_empty() {
                out.send = Sending::Over(EndedBy::Finished);
                self.ends.push((out.lane, End::Finish));
            }
        }
        self.rest.retain(Held::live);
        // The few ends there are leave in the order they became due.
        match self.ends.is_empty() {
            true => None,
            false => Some(self.ends.remove(0)),
        }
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

    /// The queue time of the oldest reliable frame.
    pub(super) fn oldest(&self) -> Option<At> {
        let first = |out: &Held<_, P::Up>| {
            let first = out.queue.iter().find(|queued| queued.until.is_none())?;
            Some(first.at)
        };
        self.all().filter_map(first).min()
    }

    /// Drop the expirable frames whose time has come, or all of them when the
    /// link is closing; otherwise fail if a lane that holds reliable frames
    /// had none of its frames taken for too long.
    pub(super) fn keep(&mut self, now: At, closing: bool) -> Result<(), ProviderError> {
        self.now = now;
        let mut gone = Shed::default();
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            if !out.expirable.is_zero() {
                let shed = out.shed(|q| q.until.is_some_and(|until| closing || until <= now));
                gone.add(shed.frames, shed.bytes);
            }
        }
        match closing {
            true => self.dropped(gone, Dropped::Cleared),
            false => self.dropped(gone, Dropped::Expired),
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
        let expirable = self.all().filter(|out| !out.expirable.is_zero());
        let expiry = expirable
            .flat_map(|out| out.queue.iter().filter_map(|q| q.until))
            .min();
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

    pub(super) fn expirable(&self) -> usize {
        let all = self.all().map(|out| out.expirable);
        all.fold(Count::ZERO, Count::plus).get()
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
