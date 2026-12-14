//! The lane lifecycle as a model: the state table of a lane's two halves,
//! written as one pure function over each lane's queue of frame kinds and
//! the session's limits, with a machine that reports what it was told and a
//! generator of operation sequences. A session on any edge must agree with
//! the model on what its machine saw, what each call but `clear` returned
//! and how many lanes it holds.
//!
//! ```
//! use rig_core::kit::model::{Model, Op, Went};
//! use rig_core::link::Sole;
//!
//! let mut model = Model::<Sole>::default();
//! model.apply(Op::Finish(Sole));
//! model.apply(Op::Finish(Sole));
//! assert_eq!(model.calls, [Went::Ok, Went::NotOpen]);
//! ```

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use crate::error::{EndedBy, LinkError, ProviderError};
use crate::link::{Dir, End, Lane, LaneEvent, Protocol};
use crate::session::{Input, Limits, Machine, Tx};

/// The code the probe machine resets with.
pub const RESET: u64 = 7;
/// The code it stops with.
pub const STOP: u64 = 9;

/// How far ahead the probe's expirable frames expire.
const HOUR: Duration = Duration::from_secs(3600);

/// One operation on a session's lanes: a call of its machine, or what its
/// edge delivers or does.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op<L> {
    /// The machine calls `send`.
    Send(L),
    /// A send the session may drop: `send_until`, to a time the run never reaches.
    SendUntil(L),
    /// The machine calls `clear`.
    Clear(L),
    /// The machine calls `finish`.
    Finish(L),
    /// The machine calls `reset`, with [`RESET`].
    Reset(L),
    /// The machine calls `stop`, with [`STOP`].
    Stop(L),
    /// The edge delivers a frame of the lane.
    Frame(L),
    /// The edge delivers an event of the lane.
    Event(L, LaneEvent),
    /// The edge stops taking the lane's frames.
    Block(L),
    /// The edge takes them again.
    Unblock(L),
}

/// How a lane call went.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Went {
    /// The call returned `Ok`.
    Ok,
    /// [`LinkError::WrongWay`].
    WrongWay,
    /// [`LinkError::NotOpen`].
    NotOpen,
    /// [`LinkError::Ended`], with what ended the lane.
    Ended(EndedBy),
    /// [`LinkError::Full`].
    Full,
    /// Any other error.
    Failed,
}

impl Went {
    /// What a lane call returned.
    pub fn of(result: &Result<(), ProviderError>) -> Self {
        match result {
            Ok(()) => Self::Ok,
            Err(ProviderError::Link(LinkError::WrongWay { .. })) => Self::WrongWay,
            Err(ProviderError::Link(LinkError::NotOpen { .. })) => Self::NotOpen,
            Err(ProviderError::Link(LinkError::Ended { by, .. })) => Self::Ended(*by),
            Err(ProviderError::Link(LinkError::Full { .. })) => Self::Full,
            Err(_) => Self::Failed,
        }
    }
}

/// The sending half of a held lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sending {
    None,
    Open,
    Finishing,
    Stopped,
    Over(EndedBy),
}

#[derive(Clone, PartialEq, Debug)]
struct Held<L> {
    lane: L,
    send: Sending,
    hears: bool,
    /// The frames not handed over yet, oldest first: whether each is expirable.
    queue: VecDeque<bool>,
}

/// The limits the table reads, and the size of every frame the probe sends.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Caps {
    reliable_frames: usize,
    reliable_bytes: usize,
    expirable_frames: usize,
    expirable_bytes: usize,
    lanes: usize,
    size: usize,
}

impl<L: Lane> Held<L> {
    fn new(lane: L) -> Self {
        let send = match lane.dir() {
            Dir::Down => Sending::None,
            _ => Sending::Open,
        };
        let hears = lane.dir() != Dir::Up;
        Self {
            lane,
            send,
            hears,
            queue: VecDeque::new(),
        }
    }

    fn count(&self, expirable: bool) -> usize {
        self.queue.iter().filter(|kind| **kind == expirable).count()
    }

    /// Drop every queued frame, and say how many.
    fn shed(&mut self) -> u64 {
        std::mem::take(&mut self.queue).len() as u64
    }
}

/// The lane table, and everything it let out: what each call but `clear` returned, what
/// the machine was stepped with, and what the edge was handed.
#[derive(Clone, PartialEq, Debug)]
pub struct Model<L> {
    held: Vec<Held<L>>,
    blocked: Vec<L>,
    caps: Caps,
    /// The lane ends not handed over yet. `ends` is a log, and no count.
    waiting: usize,
    /// What each call but `clear` returned, in call order.
    pub calls: Vec<Went>,
    /// The frames (`None`) and lane events the machine was stepped with.
    pub seen: Vec<(L, Option<LaneEvent>)>,
    /// The lane ends handed to the edge, in order.
    pub ends: Vec<(L, End)>,
    /// The lane of each frame handed to the edge, in order.
    pub taken: Vec<L>,
    /// Queued frames dropped by a reset, a peer's stop or a clear.
    pub cleared: u64,
    /// Expirable frames dropped to make room, or too large to queue.
    pub evicted: u64,
}

impl<L: Lane> Default for Model<L> {
    fn default() -> Self {
        Self::with_limits(&Limits::default(), 0)
    }
}

impl<L: Lane> Model<L> {
    /// The table under `limits`, for a probe whose every frame has `size` by [`Protocol::size`].
    ///
    /// It is the lane table and no more, so it agrees with a session only on a run
    /// that keeps four things out of play: `limits.stuck` is `None`,
    /// `limits.events` is 1 or more and the owner takes the events after every
    /// operation, `limits.budget` is more than the frames queued at once, and
    /// the clock stays within the hour the probe gives each `SendUntil`.
    pub fn with_limits(limits: &Limits, size: usize) -> Self {
        let caps = Caps {
            reliable_frames: limits.reliable_frames,
            reliable_bytes: limits.reliable_bytes,
            expirable_frames: limits.expirable_frames,
            expirable_bytes: limits.expirable_bytes,
            lanes: limits.lanes.max(1),
            size,
        };
        Self {
            held: vec![Held::new(L::MAIN)],
            blocked: Vec::new(),
            caps,
            waiting: 0,
            calls: Vec::new(),
            seen: Vec::new(),
            ends: Vec::new(),
            taken: Vec::new(),
            cleared: 0,
            evicted: 0,
        }
    }

    /// How many lanes are held: the main lane, and every lane with a live half.
    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// The frames queued on all lanes: the expirable ones, or the reliable ones.
    pub fn queued(&self, expirable: bool) -> usize {
        self.held.iter().map(|held| held.count(expirable)).sum()
    }

    /// Apply `op`, then hand over what the edge can take.
    pub fn apply(&mut self, op: Op<L>) {
        match op {
            Op::Send(lane) => {
                let went = self.send(lane, false);
                self.calls.push(went);
            }
            Op::SendUntil(lane) => {
                let went = self.send(lane, true);
                self.calls.push(went);
            }
            Op::Clear(lane) => {
                if let Some(held) = self.find(lane) {
                    let before = held.queue.len();
                    held.queue.retain(|expirable| !expirable);
                    let cleared = (before - held.queue.len()) as u64;
                    self.cleared = self.cleared.saturating_add(cleared);
                }
            }
            Op::Finish(lane) => self.end(lane, End::Finish),
            Op::Reset(lane) => self.end(lane, End::Reset(RESET)),
            Op::Stop(lane) => self.end(lane, End::Stop(STOP)),
            Op::Frame(lane) => self.heard(lane, None),
            Op::Event(lane, event) => self.heard(lane, Some(event)),
            Op::Block(lane) => self.blocked.push(lane),
            Op::Unblock(lane) => self.blocked.retain(|blocked| *blocked != lane),
        }
        // The first unblocked lane with a reliable frame at its head; if none, with an expirable one.
        loop {
            let blocked = &self.blocked;
            let ready = |expirable: bool| {
                let free = self
                    .held
                    .iter()
                    .filter(|held| !blocked.contains(&held.lane));
                let mut heads = free.filter(|held| held.queue.front() == Some(&expirable));
                heads.next().map(|held| held.lane)
            };
            let Some(lane) = ready(false).or_else(|| ready(true)) else {
                break;
            };
            self.find(lane).and_then(|held| held.queue.pop_front());
            self.taken.push(lane);
        }
        for held in &mut self.held {
            if held.send == Sending::Finishing && held.queue.is_empty() {
                held.send = Sending::Over(EndedBy::Finished);
                self.ends.push((held.lane, End::Finish));
            }
        }
        let live =
            |held: &Held<L>| held.hears || !matches!(held.send, Sending::None | Sending::Over(_));
        self.held.retain(|held| held.lane == L::MAIN || live(held));
        self.waiting = 0;
    }

    /// Whether the table is under the lane limit: an end not handed over yet counts.
    fn room(&self) -> bool {
        self.held.len() + self.waiting < self.caps.lanes
    }

    fn find(&mut self, lane: L) -> Option<&mut Held<L>> {
        self.held.iter_mut().find(|held| held.lane == lane)
    }

    fn send(&mut self, lane: L, expirable: bool) -> Went {
        if lane.dir() == Dir::Down {
            return Went::WrongWay;
        }
        match self.find(lane).map(|held| held.send) {
            None | Some(Sending::Open) => {}
            Some(Sending::Finishing) => return Went::Ended(EndedBy::Finished),
            Some(Sending::Stopped) => return Went::Ended(EndedBy::PeerStopped),
            Some(Sending::Over(by)) => return Went::Ended(by),
            Some(Sending::None) => return Went::WrongWay,
        }
        let (caps, reliable) = (self.caps, self.queued(false));
        if self.find(lane).is_none() && !self.room() {
            return Went::Full;
        }
        // One more frame is over the byte limit when `frames` of them already fill it.
        let over = |frames: usize, most: usize, bytes: usize| {
            frames >= most || (caps.size > 0 && frames >= bytes / caps.size)
        };
        if !expirable && over(reliable, caps.reliable_frames, caps.reliable_bytes) {
            return Went::Full;
        }
        // Only a call that succeeds makes the entry.
        if self.find(lane).is_none() {
            self.held.push(Held::new(lane));
        }
        let Some(held) = self.find(lane) else {
            return Went::Failed;
        };
        if !expirable {
            held.queue.push_back(false);
            return Went::Ok;
        }
        let mut evicted = 0;
        if caps.expirable_frames == 0 || caps.size > caps.expirable_bytes {
            evicted += 1;
        } else {
            // Room is made from the lane's oldest expirable frames.
            while held.count(true) > 0
                && over(
                    held.count(true),
                    caps.expirable_frames,
                    caps.expirable_bytes,
                )
            {
                let oldest = held.queue.iter().position(|expirable| *expirable);
                oldest.and_then(|at| held.queue.remove(at));
                evicted += 1;
            }
            held.queue.push_back(true);
        }
        self.evicted = self.evicted.saturating_add(evicted);
        Went::Ok
    }

    fn end(&mut self, lane: L, how: End) {
        let went = self.ended(lane, how);
        self.calls.push(went);
    }

    fn ended(&mut self, lane: L, how: End) -> Went {
        let lacks = match how {
            End::Stop(_) => Dir::Up,
            _ => Dir::Down,
        };
        if lane.dir() == lacks {
            return Went::WrongWay;
        }
        let Some(held) = self.held.iter_mut().find(|held| held.lane == lane) else {
            return Went::NotOpen;
        };
        match (how, held.send) {
            (End::Stop(_), _) if held.hears => {
                held.hears = false;
                self.waiting += 1;
                self.ends.push((lane, how));
            }
            (End::Finish, Sending::Open) => held.send = Sending::Finishing,
            (End::Finish, Sending::Finishing) => {}
            (End::Reset(_), Sending::Open | Sending::Finishing) => {
                self.cleared = self.cleared.saturating_add(held.shed());
                held.send = Sending::Over(EndedBy::Reset);
                self.waiting += 1;
                self.ends.push((lane, how));
            }
            (End::Finish | End::Reset(_), Sending::Stopped) => {
                held.send = Sending::Over(EndedBy::PeerStopped);
            }
            _ => return Went::NotOpen,
        }
        Went::Ok
    }

    fn heard(&mut self, lane: L, event: Option<LaneEvent>) {
        let room = self.room();
        let stepped = match (self.held.iter_mut().find(|held| held.lane == lane), event) {
            (None, Some(LaneEvent::Opened)) if room && lane.dir() != Dir::Up => {
                self.held.push(Held::new(lane));
                true
            }
            (None, _) | (Some(_), Some(LaneEvent::Opened)) => false,
            (Some(held), None) => held.hears,
            (Some(held), Some(LaneEvent::Finished | LaneEvent::Reset(_))) => {
                std::mem::take(&mut held.hears)
            }
            (Some(held), Some(LaneEvent::Stopped(_))) => {
                let open = matches!(held.send, Sending::Open | Sending::Finishing);
                if open {
                    self.cleared = self.cleared.saturating_add(held.shed());
                    held.send = Sending::Stopped;
                }
                open
            }
        };
        if stepped {
            self.seen.push((lane, event));
        }
    }
}

/// What the probe machine tells its owner.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Saw<L> {
    /// How the call it was commanded to make went.
    Call(Went),
    /// It was stepped with a frame of the lane.
    Frame(L),
    /// It was stepped with an event of the lane.
    Lane(L, LaneEvent),
}

/// A machine that makes the lane call it is commanded to, reports how the
/// call went, a `clear` apart, and reports every frame and lane event it is
/// stepped with. It never fails its step.
pub struct Probe<P>(PhantomData<fn(P)>);

impl<P> Default for Probe<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<P: Protocol> Machine for Probe<P>
where
    P::Up: Default,
{
    type Link = P;
    type Command = Op<P::Lane>;
    type Event = Saw<P::Lane>;

    fn step(
        &mut self,
        now: Duration,
        input: Input<Op<P::Lane>, P>,
        out: &mut Tx<P, Saw<P::Lane>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Command(op) => {
                let went = match op {
                    Op::Send(lane) => out.send(lane, P::Up::default()),
                    Op::SendUntil(lane) => {
                        out.send_until(lane, P::Up::default(), now.saturating_add(HOUR))
                    }
                    Op::Clear(lane) => {
                        out.clear(lane);
                        return Ok(ControlFlow::Continue(()));
                    }
                    Op::Finish(lane) => out.finish(lane),
                    Op::Reset(lane) => out.reset(lane, RESET),
                    Op::Stop(lane) => out.stop(lane, STOP),
                    _ => return Ok(ControlFlow::Continue(())),
                };
                out.emit(Saw::Call(Went::of(&went)))?;
            }
            Input::Frame(lane, _) => out.emit(Saw::Frame(lane))?,
            Input::Lane(lane, event) => out.emit(Saw::Lane(lane, event))?,
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

/// `len` operations on `lanes`, chosen by `seed`, none when `lanes` is
/// empty: each is any call or any peer event on any of the lanes, whatever
/// its direction and whoever opened it, legal or not. `pressure` adds what builds and sheds a queue: lanes the edge
/// stops taking frames from, sends that may be dropped, and `clear`.
pub fn sequence<L: Lane>(seed: u64, lanes: &[L], len: usize, pressure: bool) -> Vec<Op<L>> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as usize % below.max(1)
    };
    let mut ops = Vec::new();
    while ops.len() < len {
        let Some(lane) = lanes.get(next(lanes.len())).copied() else {
            break;
        };
        let kinds = if pressure { 17 } else { 12 };
        ops.push(match next(kinds) {
            0..=2 => Op::Send(lane),
            3 => Op::Finish(lane),
            4 => Op::Reset(lane),
            5 => Op::Stop(lane),
            6 => Op::Frame(lane),
            7 | 8 => Op::Event(lane, LaneEvent::Opened),
            9 => Op::Event(lane, LaneEvent::Finished),
            10 => Op::Event(lane, LaneEvent::Reset(3)),
            11 => Op::Event(lane, LaneEvent::Stopped(4)),
            12 => Op::Block(lane),
            13 => Op::Unblock(lane),
            14 | 15 => Op::SendUntil(lane),
            _ => Op::Clear(lane),
        });
    }
    ops
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
