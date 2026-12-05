//! The lane table: the one owner of every lane's two halves. Every lane call
//! of a machine, every frame and lane event of an edge and every hand-over
//! goes through [`Lanes`], and nothing else decides what a lane's state
//! allows. A lane is held from its first send or the peer's `Opened` until
//! neither half is live; a lane that is not held is not open.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::Context;
use std::time::Duration;

use super::{Clock, Limits, LinkStats};
use crate::error::{EndedBy, LinkError, ProviderError};
use crate::link::{Dir, End, Lane, LaneEvent, Link, Protocol};

struct Queued<U> {
    frame: U,
    /// When the frame is dropped if still queued; `None` for a reliable one.
    until: Option<Duration>,
    size: usize,
    /// When it was queued.
    at: Duration,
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
    expirable: usize,
    expirable_bytes: usize,
    send: Sending,
    hears: bool,
    /// When the lane first held a reliable frame or last had a frame taken, whichever is later.
    moved: Duration,
}

/// What a shed took out of a lane's queue: its frames, and of them the
/// reliable ones with their exact bytes. `bytes` is the total to report,
/// and stops at `u64::MAX`.
#[derive(Default)]
struct Shed {
    frames: usize,
    bytes: u64,
    reliable: usize,
    reliable_bytes: usize,
}

impl Shed {
    /// Count `frames` more frames of `bytes` in all.
    fn add(&mut self, frames: usize, bytes: u64) {
        self.frames += frames;
        self.bytes = self.bytes.saturating_add(bytes);
    }
}

impl<L: Lane, U> Held<L, U> {
    /// A lane as it opens, whoever opens it: the halves its direction has.
    fn new(lane: L, now: Duration) -> Self {
        let send = match lane.dir() {
            Dir::Down => Sending::None,
            _ => Sending::Open,
        };
        Self {
            lane,
            queue: VecDeque::new(),
            expirable: 0,
            expirable_bytes: 0,
            send,
            hears: lane.dir() != Dir::Up,
            moved: now,
        }
    }

    /// Whether a half is still open, or waits for the machine to let it go.
    fn live(&self) -> bool {
        self.hears || !matches!(self.send, Sending::None | Sending::Over(_))
    }

    /// Whether the lane has a reliable frame queued.
    fn holds(&self) -> bool {
        self.queue.len() > self.expirable
    }

    /// Drop the queued frames `gone` selects.
    fn shed(&mut self, mut gone: impl FnMut(&Queued<U>) -> bool) -> Shed {
        let mut shed = Shed::default();
        // Each class is summed apart: either sum is at most what its own cap admitted.
        let mut expirable_bytes = 0;
        self.queue.retain(|queued| {
            let goes = gone(queued);
            if goes {
                shed.add(1, queued.size as u64);
                match queued.until {
                    None => {
                        shed.reliable += 1;
                        shed.reliable_bytes += queued.size;
                    }
                    Some(_) => expirable_bytes += queued.size,
                }
            }
            !goes
        });
        self.expirable -= shed.frames - shed.reliable;
        self.expirable_bytes -= expirable_bytes;
        shed
    }
}

fn name(lane: impl Lane) -> String {
    format!("{lane:?}")
}

type LinkOf<'a, P> =
    Pin<&'a mut dyn Link<<P as Protocol>::Down, <P as Protocol>::Up, <P as Protocol>::Lane>>;

/// The lanes a session holds, what each has queued, and the lane ends not
/// handed to the edge yet. The main lane is always held.
pub(super) struct Lanes<P: Protocol> {
    main: Held<P::Lane, P::Up>,
    /// The other held lanes, by first use.
    rest: Vec<Held<P::Lane, P::Up>>,
    /// Lane ends due at the next hand-over, in the order they became due.
    ends: Vec<(P::Lane, End)>,
    pub(super) limits: Limits,
    pub(super) stats: LinkStats,
    pub(super) reliable: usize,
    reliable_bytes: usize,
    /// The time of the step or turn in progress.
    pub(super) now: Duration,
}

impl<P: Protocol> Default for Lanes<P> {
    fn default() -> Self {
        Self {
            main: Held::new(P::Lane::MAIN, Duration::ZERO),
            rest: Vec::new(),
            ends: Vec::new(),
            limits: Limits::default(),
            stats: LinkStats::default(),
            reliable: 0,
            reliable_bytes: 0,
            now: Duration::ZERO,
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

    fn all(&self) -> impl Iterator<Item = &Held<P::Lane, P::Up>> {
        std::iter::once(&self.main).chain(&self.rest)
    }

    /// Count what a shed dropped, as `count` selects.
    fn dropped(&mut self, shed: Shed, count: fn(&mut LinkStats) -> &mut u64) {
        *count(&mut self.stats) += shed.frames as u64;
        self.stats.dropped_bytes = self.stats.dropped_bytes.saturating_add(shed.bytes);
        self.reliable -= shed.reliable;
        self.reliable_bytes -= shed.reliable_bytes;
    }

    /// Count `size` more dropped bytes.
    pub(super) fn dropped_bytes(&mut self, size: usize) {
        self.stats.dropped_bytes = self.stats.dropped_bytes.saturating_add(size as u64);
    }

    /// Queue `frame` on `lane`, which opens on first use.
    pub(super) fn send(
        &mut self,
        lane: P::Lane,
        frame: P::Up,
        until: Option<Duration>,
    ) -> Result<(), ProviderError> {
        if lane.dir() == Dir::Down {
            return Err(LinkError::WrongWay { lane: name(lane) }.into());
        }
        let (size, at, limits) = (P::size(&frame), self.now, self.limits);
        let (reliable, reliable_bytes) = (self.reliable, self.reliable_bytes);
        // Everything that can refuse the call comes before the lane's entry is made.
        let by = match self.held(lane).map(|out| out.send) {
            None | Some(Sending::Open) => None,
            Some(Sending::Finishing) => Some(EndedBy::Finished),
            Some(Sending::Stopped) => Some(EndedBy::PeerStopped),
            Some(Sending::Over(by)) => Some(by),
            Some(Sending::None) => return Err(LinkError::WrongWay { lane: name(lane) }.into()),
        };
        if let Some(by) = by {
            let lane = name(lane);
            return Err(LinkError::Ended { lane, by }.into());
        }
        if until.is_none()
            && (reliable >= limits.reliable_frames
                || size > limits.reliable_bytes.saturating_sub(reliable_bytes))
        {
            let (lane, frames, bytes) = (name(lane), reliable, reliable_bytes);
            return Err(LinkError::Full {
                lane,
                frames,
                bytes,
            }
            .into());
        }
        if self.held(lane).is_none() {
            self.rest.push(Held::new(lane, at));
        }
        let found = self.rest.iter_mut().find(|out| out.lane == lane);
        let out = found.unwrap_or(&mut self.main);
        // An expirable frame larger than its lane's byte cap can never fit.
        let fits = limits.expirable_frames > 0 && size <= limits.expirable_bytes;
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
                    && out.expirable > 0
                    && (out.expirable >= limits.expirable_frames
                        || size > limits.expirable_bytes.saturating_sub(out.expirable_bytes))
                {
                    let mut first = true;
                    let shed = out.shed(|q| q.until.is_some() && std::mem::take(&mut first));
                    evicted.add(shed.frames, shed.bytes);
                }
                if !fits {
                    evicted.add(1, size as u64);
                } else {
                    out.expirable += 1;
                    out.expirable_bytes += size;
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
            self.reliable += 1;
            self.reliable_bytes += size;
        }
        self.dropped(evicted, |stats| &mut stats.evicted);
        Ok(())
    }

    /// Drop the expirable frames queued on `lane`, and say how many.
    pub(super) fn clear(&mut self, lane: P::Lane) -> usize {
        let shed = self.held(lane).map(|out| out.shed(|q| q.until.is_some()));
        let shed = shed.unwrap_or_default();
        let frames = shed.frames;
        self.dropped(shed, |stats| &mut stats.cleared);
        frames
    }

    /// End a half of `lane`: its sending half for a finish or a reset, its
    /// receiving half for a stop. A call the half's state does not allow is
    /// an error and changes nothing.
    pub(super) fn end(&mut self, lane: P::Lane, how: End) -> Result<(), ProviderError> {
        let lacks = match how {
            End::Stop(_) => Dir::Up,
            _ => Dir::Down,
        };
        if lane.dir() == lacks {
            return Err(LinkError::WrongWay { lane: name(lane) }.into());
        }
        let not_open = || LinkError::NotOpen { lane: name(lane) }.into();
        let Some(out) = self.held(lane) else {
            return Err(not_open());
        };
        let (mut shed, mut due) = (Shed::default(), None);
        match (how, out.send) {
            (End::Stop(_), _) if out.hears => {
                out.hears = false;
                due = Some(how);
            }
            (End::Finish, Sending::Open) => out.send = Sending::Finishing,
            (End::Finish, Sending::Finishing) => {}
            (End::Reset(_), Sending::Open | Sending::Finishing) => {
                shed = out.shed(|_| true);
                out.send = Sending::Over(EndedBy::Reset);
                due = Some(how);
            }
            // The machine lets go of a lane the peer stopped: the edge has nothing to end.
            (End::Finish | End::Reset(_), Sending::Stopped) => {
                out.send = Sending::Over(EndedBy::PeerStopped);
            }
            _ => return Err(not_open()),
        }
        self.dropped(shed, |stats| &mut stats.cleared);
        self.ends.extend(due.map(|how| (lane, how)));
        self.rest.retain(Held::live);
        Ok(())
    }

    /// The edge delivered a frame (`None`) or an event of `lane`. Whether
    /// the machine is stepped with it: only what a half's state allows is.
    pub(super) fn heard(&mut self, lane: P::Lane, event: Option<LaneEvent>) -> bool {
        let now = self.now;
        let Some(out) = self.held(lane) else {
            let opens = event == Some(LaneEvent::Opened) && lane.dir() != Dir::Up;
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
                if !matches!(out.send, Sending::Open | Sending::Finishing) {
                    return false;
                }
                out.send = Sending::Stopped;
                let shed = out.shed(|_| true);
                self.dropped(shed, |stats| &mut stats.cleared);
                true
            }
        }
    }

    /// Hand the edge the frames it can take now, up to `budget`: reliable
    /// lane heads first, then expirable ones, each lane offered on its own.
    /// The clock is read at each admission.
    pub(super) fn hand_frames(
        &mut self,
        mut link: LinkOf<'_, P>,
        cx: &mut Context<'_>,
        clock: &impl Clock,
        budget: &mut usize,
    ) -> Result<(), ProviderError> {
        'hand: while *budget > 0 {
            for reliable in [true, false] {
                for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
                    if out
                        .queue
                        .front()
                        .is_none_or(|q| q.until.is_none() != reliable)
                        || link.as_mut().poll_ready(cx, out.lane)?.is_pending()
                    {
                        continue;
                    }
                    let Some(queued) = out.queue.pop_front() else {
                        continue;
                    };
                    // Readiness, or the step before, may have taken the frame past its time.
                    let now = clock.now();
                    match queued.until {
                        Some(until) => {
                            out.expirable -= 1;
                            out.expirable_bytes -= queued.size;
                            if until <= now {
                                self.stats.expired += 1;
                                self.stats.dropped_bytes =
                                    self.stats.dropped_bytes.saturating_add(queued.size as u64);
                                continue 'hand;
                            }
                        }
                        None => {
                            self.reliable -= 1;
                            self.reliable_bytes -= queued.size;
                        }
                    }
                    link.as_mut().start_send(out.lane, queued.frame)?;
                    out.moved = now;
                    self.stats.taken += 1;
                    self.stats.taken_expirable += u64::from(queued.until.is_some());
                    *budget -= 1;
                    continue 'hand;
                }
            }
            break;
        }
        // No readiness was polled for what the spent budget left queued.
        if *budget == 0 && self.all().any(|out| !out.queue.is_empty()) {
            cx.waker().wake_by_ref();
        }
        Ok(())
    }

    /// Hand the edge the lane ends that are due: a reset and a stop from
    /// their call, a finish once its lane's queue is empty.
    pub(super) fn hand_ends(&mut self, mut link: LinkOf<'_, P>) -> Result<(), ProviderError> {
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            if out.send == Sending::Finishing && out.queue.is_empty() {
                out.send = Sending::Over(EndedBy::Finished);
                self.ends.push((out.lane, End::Finish));
            }
        }
        self.rest.retain(Held::live);
        for (lane, how) in self.ends.drain(..) {
            link.as_mut().end(lane, how)?;
        }
        Ok(())
    }

    /// Whether a frame or a lane end waits for the edge.
    pub(super) fn waits(&self) -> bool {
        let waits = |out: &Held<_, _>| !out.queue.is_empty() || out.send == Sending::Finishing;
        self.all().any(waits) || !self.ends.is_empty()
    }

    /// The queue time of the oldest reliable frame.
    pub(super) fn oldest(&self) -> Option<Duration> {
        let first = |out: &Held<_, P::Up>| {
            let first = out.queue.iter().find(|queued| queued.until.is_none())?;
            Some(first.at)
        };
        self.all().filter_map(first).min()
    }

    /// Drop the expirable frames past their time, or all of them when the
    /// link is closing; otherwise fail if a lane that holds reliable frames
    /// had none of its frames taken for too long.
    pub(super) fn keep(&mut self, now: Duration, closing: bool) -> Result<(), ProviderError> {
        self.now = now;
        let mut gone = Shed::default();
        for out in std::iter::once(&mut self.main).chain(&mut self.rest) {
            if out.expirable > 0 {
                let shed = out.shed(|q| q.until.is_some_and(|until| closing || until <= now));
                gone.add(shed.frames, shed.bytes);
            }
        }
        match closing {
            true => self.dropped(gone, |stats| &mut stats.cleared),
            false => self.dropped(gone, |stats| &mut stats.expired),
        }
        let Some(stuck) = self.limits.stuck.filter(|_| !closing) else {
            return Ok(());
        };
        for out in self.all() {
            let idle = now.saturating_sub(out.moved);
            if out.holds() && idle >= stuck {
                let lane = name(out.lane);
                return Err(LinkError::Stuck { lane, idle }.into());
            }
        }
        Ok(())
    }

    /// When the session must look at its queues again: the next expiry, or
    /// the stuck bound, which a close replaces with its own.
    pub(super) fn wake_at(&self, closing: bool) -> Option<Duration> {
        let expirable = self.all().filter(|out| out.expirable > 0);
        let expiry = expirable
            .flat_map(|out| out.queue.iter().filter_map(|q| q.until))
            .min();
        let moved = self.all().filter(|out| out.holds()).map(|out| out.moved);
        let stuck = self.limits.stuck.filter(|_| !closing).zip(moved.min());
        // A bound past what a `Duration` holds arms no timer.
        let stuck = stuck.and_then(|(stuck, moved)| moved.checked_add(stuck));
        [expiry, stuck].into_iter().flatten().min()
    }

    /// The lanes held, the frames queued on `lane`, and the expirable ones queued on all.
    pub(super) fn count(&self) -> usize {
        1 + self.rest.len()
    }

    pub(super) fn queued(&self, lane: P::Lane) -> usize {
        let out = self.all().find(|out| out.lane == lane);
        out.map_or(0, |out| out.queue.len())
    }

    pub(super) fn expirable(&self) -> usize {
        self.all().map(|out| out.expirable).sum()
    }
}

#[cfg(test)]
mod tests;
