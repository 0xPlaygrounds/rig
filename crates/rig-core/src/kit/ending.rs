//! A session's ending as a model, for this crate's own tests: the ending
//! table of `CONTRACT.md` a second time, as one pure state over what a
//! session was asked and what its edge did, with a machine that does what
//! it is told and a generator of sequences. A session on the kit's links
//! must agree with the model after every operation on what each call
//! returned, what its machine was stepped with, what its edge was handed
//! and what a close of it returns.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use super::Manual;
use crate::error::{LinkError, ProviderError};
use crate::link::{Close, Lane, Protocol};
use crate::session::{Input, Limits, Machine, Turn, Tx};

/// How far ahead the probe's expirable frames expire: no run gets there.
const HOUR: Duration = Duration::from_secs(3600);

/// The link a session runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// A plain reply: frames only, nothing to send on and nothing to shut down.
    Plain,
    /// One stream each way, every lane folded onto it.
    Folded,
    /// A link with real lanes.
    Lanes,
}

/// How a step of the probe returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Flow {
    /// `Ok(Continue)`.
    #[default]
    Continue,
    /// `Ok(Break)`.
    Break,
    /// An error.
    Fail,
}

/// What the probe does in one step, in this order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Do {
    /// Frames it sends with `send`.
    pub reliable: u8,
    /// Frames it sends with `send_until`, to a time the run never reaches.
    pub expirable: u8,
    /// Whether they go on the second lane. Only a link with real lanes has one.
    pub side: bool,
    /// Whether it finishes the main lane.
    pub finish: bool,
    /// The `Tx::close` it calls, with the code of its status.
    pub close: Option<Option<u64>>,
    /// How far the step moves the clock before it returns.
    pub slow: Duration,
    /// How it returns.
    pub flow: Flow,
}

/// One session to run: its link, its limits and what its machine does when
/// the link speaks first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Setup {
    /// The link.
    pub kind: Kind,
    /// How the dial went: `None` while it is still pending.
    pub opens: Option<bool>,
    /// Whether the session was given the link already open, with no dial. `opens` is then `Some(true)`.
    pub accepted: bool,
    /// [`Limits::stuck`].
    pub stuck: Option<Duration>,
    /// Whether the edge refuses a close status.
    pub refuses: bool,
    /// What the machine does when stepped with `Opened`.
    pub opened: Do,
    /// What it does when stepped with `Closed` or `Failed`.
    pub ended: Do,
}

impl Setup {
    /// A link of `kind` that is open, under the default limits, whose machine only goes on.
    pub fn open(kind: Kind) -> Self {
        Self {
            kind,
            opens: Some(true),
            accepted: false,
            stuck: Limits::default().stuck,
            refuses: false,
            opened: Do::default(),
            ended: Do::default(),
        }
    }
}

/// One operation: a call of the session's owner, or what its edge, its
/// peer or its clock does.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    /// One `poll_turn`.
    Turn,
    /// `command`, with what the machine does in that step.
    Command(Do),
    /// `abort`.
    Abort,
    /// The peer sends a frame: the machine does this when stepped with it.
    Deliver(Do),
    /// The peer closes the link, with this status code.
    Closes(Option<u64>),
    /// The next read fails, once what was delivered is read.
    Cut,
    /// The edge stops taking frames of the main lane, or of the second.
    Block(bool),
    /// It takes them again.
    Unblock(bool),
    /// The edge's sending side fails.
    Breaks,
    /// Whether the edge's shutdown settles, from now.
    Settles(bool),
    /// Whether the edge's flush returns, from now.
    Flushes(bool),
    /// A dial that was pending completes: it opened, or it failed.
    Opens(bool),
    /// The clock moves on.
    Advance(Duration),
}

/// How a call of the session went.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Went {
    /// A turn, or a close, is pending.
    Pending,
    /// `Ok(Continue)`.
    Continue,
    /// `Ok(Break)`.
    Break,
    /// `Session::close` returned the machine.
    Closed,
    /// [`LinkError::CloseTimedOut`].
    TimedOut,
    /// [`LinkError::Stuck`].
    Stuck,
    /// [`LinkError::Unsupported`].
    Unsupported,
    /// Any other error: of a step, a dial, a read or the edge.
    Failed,
}

impl Went {
    /// What a turn or a command returned.
    pub fn turn(turn: &Turn) -> Self {
        match turn {
            Ok(ControlFlow::Continue(())) => Self::Continue,
            Ok(ControlFlow::Break(())) => Self::Break,
            Err(error) => Self::error(error),
        }
    }

    /// The error a call returned.
    pub fn error(error: &ProviderError) -> Self {
        match error {
            ProviderError::Link(LinkError::CloseTimedOut(_)) => Self::TimedOut,
            ProviderError::Link(LinkError::Stuck { .. }) => Self::Stuck,
            ProviderError::Link(LinkError::Unsupported { .. }) => Self::Unsupported,
            _ => Self::Failed,
        }
    }
}

/// What the probe was stepped with.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Saw {
    /// `Opened`.
    Opened,
    /// A command.
    Command,
    /// A frame.
    Frame,
    /// `Closed`, with the code of its status.
    Closed(Option<u64>),
    /// `Failed`.
    Failed,
}

/// The states of a session's link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link {
    Opening,
    Open,
    Settled,
    Unopened,
    Dropped,
}

/// A folded link's sink.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sink {
    Open,
    /// Its close was polled, or its status went. `finished`: for a finished
    /// main lane, which the flush drives; a close drives its own.
    Shutting {
        finished: bool,
    },
    Closed,
}

/// One lane's unsent frames, oldest first: whether each is expirable.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
struct Sends {
    queue: VecDeque<bool>,
    /// When it first held a reliable frame or last had a frame taken.
    moved: Duration,
    blocked: bool,
}

/// The ending table, and everything it let out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Model {
    setup: Setup,
    link: Link,
    over: bool,
    close: Option<Option<u64>>,
    began: Option<Duration>,
    now: Duration,
    lanes: [Sends; 2],
    /// The main lane's finish: asked for, and handed to the edge.
    finish: (bool, bool),
    /// What the peer sent that was not read yet: a frame, or its close with a status.
    inbound: VecDeque<Result<Do, Option<u64>>>,
    cut: bool,
    broken: bool,
    settles: bool,
    flushes: bool,
    /// A folded link's sink, whether it holds a frame its flush has not
    /// returned for, whether its status went, and whether its incoming stream ended.
    sink: Sink,
    unflushed: bool,
    sent: bool,
    drained: bool,
    /// What the machine was stepped with, in order.
    pub seen: Vec<Saw>,
    /// Each frame the edge took, in order: whether on the second lane, and whether expirable.
    pub taken: Vec<(bool, bool)>,
    /// The lane ends a link with real lanes was handed.
    pub ends: usize,
    /// What the edge was closed with, and the code of the status.
    pub closed: Option<Option<u64>>,
}

impl Model {
    /// The table before the first call.
    pub fn new(setup: Setup) -> Self {
        Self {
            setup,
            link: Link::Opening,
            over: false,
            close: None,
            began: None,
            now: Duration::ZERO,
            lanes: Default::default(),
            finish: (false, false),
            inbound: VecDeque::new(),
            cut: false,
            broken: false,
            settles: true,
            flushes: true,
            sink: Sink::Open,
            unflushed: false,
            sent: false,
            drained: false,
            seen: Vec::new(),
            taken: Vec::new(),
            ends: 0,
            closed: None,
        }
    }

    /// Whether the session still holds its link, opening or open.
    pub fn alive(&self) -> bool {
        matches!(self.link, Link::Opening | Link::Open)
    }

    /// Whether the link's close settled in order.
    pub fn settled(&self) -> bool {
        self.link == Link::Settled
    }

    /// The first close status asked for.
    pub fn status(&self) -> Option<u64> {
        self.close.flatten()
    }

    /// The frames queued on both lanes: the expirable ones, or the reliable ones.
    pub fn queued(&self, expirable: bool) -> usize {
        let count = |lane: &Sends| lane.queue.iter().filter(|kind| **kind == expirable).count();
        self.lanes.iter().map(count).sum()
    }

    /// Whether a close began and its bound has passed.
    pub fn spent(&self) -> bool {
        let bound = self.began.zip(self.setup.stuck);
        bound.is_some_and(|(began, stuck)| self.now.saturating_sub(began) >= stuck)
    }

    /// Apply `op`. `Some` with what the call returned when the owner made it.
    pub fn apply(&mut self, op: Op) -> Option<Went> {
        match op {
            Op::Turn => return Some(self.turn()),
            Op::Command(plan) => {
                if self.ended() {
                    return Some(Went::Break);
                }
                let flow = self.step(Saw::Command, plan);
                return Some(self.end(false, flow));
            }
            Op::Abort => self.abort(),
            Op::Deliver(plan) => self.inbound.push_back(Ok(plan)),
            Op::Closes(status) => self.inbound.push_back(Err(status)),
            Op::Cut => self.cut = true,
            Op::Block(side) => self.lane(side).blocked = true,
            Op::Unblock(side) => self.lane(side).blocked = false,
            Op::Breaks => self.broken = true,
            Op::Settles(settles) => self.settles = settles,
            Op::Flushes(flushes) => self.flushes = flushes,
            Op::Opens(opens) => self.setup.opens = self.setup.opens.or(Some(opens)),
            Op::Advance(by) => self.now += by,
        }
        None
    }

    /// One poll of `Session::close`. Dropping a close that is pending is [`Op::Abort`].
    pub fn close(&mut self) -> Went {
        self.close.get_or_insert(None);
        self.ending(true).unwrap_or(Went::Pending)
    }

    fn lane(&mut self, side: bool) -> &mut Sends {
        let [main, second] = &mut self.lanes;
        match side && self.setup.kind == Kind::Lanes {
            true => second,
            false => main,
        }
    }

    fn ended(&self) -> bool {
        self.over || !self.alive()
    }

    /// A lane frame or a finish waits for the edge.
    fn waits(&self) -> bool {
        self.lanes.iter().any(|lane| !lane.queue.is_empty()) || self.finish == (true, false)
    }

    fn abort(&mut self) {
        self.link = match self.link {
            // A link that was given open is one before its first turn too.
            Link::Opening if !self.setup.accepted => Link::Unopened,
            Link::Opening | Link::Open => Link::Dropped,
            gone => gone,
        };
    }

    /// The machine's step: what it queues and asks for, and how it returned.
    fn step(&mut self, saw: Saw, plan: Do) -> Went {
        self.seen.push(saw);
        let (at, kind) = (self.now, self.setup.kind);
        let (sends, side) = (kind != Kind::Plain, plan.side && kind == Kind::Lanes);
        let asked = self.finish.0;
        let lane = self.lane(side);
        // The probe sends nothing on a lane it finished, and nothing on a plain reply.
        if sends && (side || !asked) {
            for expirable in [false, true] {
                let frames = match expirable {
                    true => plan.expirable,
                    false => plan.reliable,
                };
                for _ in 0..frames {
                    if !expirable && !lane.queue.contains(&false) {
                        lane.moved = at;
                    }
                    lane.queue.push_back(expirable);
                }
            }
        }
        self.finish.0 |= sends && plan.finish;
        if let Some(close) = plan.close {
            self.close.get_or_insert(close);
        }
        self.now += plan.slow;
        match plan.flow {
            Flow::Continue => Went::Continue,
            Flow::Break => Went::Break,
            Flow::Fail => Went::Failed,
        }
    }

    /// What a step's call returns, and what it leaves of the session.
    fn end(&mut self, last: bool, flow: Went) -> Went {
        self.over = last || flow != Went::Continue;
        if flow == Went::Failed {
            self.abort();
        }
        flow
    }

    fn turn(&mut self) -> Went {
        if self.ended() {
            return Went::Break;
        }
        let full = self.link == Link::Open && self.setup.kind != Kind::Plain;
        if (full || self.waits() || self.close.is_some())
            && let Some(ended) = self.ending(false)
        {
            return ended;
        }
        let (saw, plan) = match (self.link, self.setup.opens) {
            (Link::Opening, Some(true)) => {
                self.link = Link::Open;
                (Saw::Opened, self.setup.opened)
            }
            (Link::Opening, Some(false)) => (Saw::Failed, self.setup.ended),
            // Once a step asked for a close the link is not read.
            (Link::Open, _) if self.close.is_none() => match self.inbound.pop_front() {
                Some(Ok(plan)) => (Saw::Frame, plan),
                Some(Err(status)) => {
                    self.drained = true;
                    let status = status.filter(|_| self.setup.kind != Kind::Plain);
                    (Saw::Closed(status), self.setup.ended)
                }
                None if std::mem::take(&mut self.cut) => (Saw::Failed, self.setup.ended),
                None => return Went::Pending,
            },
            _ => return Went::Pending,
        };
        // A link that failed is dropped before the machine hears of it.
        if saw == Saw::Failed {
            self.abort();
        }
        let last = matches!(saw, Saw::Closed(_) | Saw::Failed);
        let mut flow = self.step(saw, plan);
        if flow != Went::Failed
            && !last
            && (self.waits() || self.close.is_some())
            && let Some(ended) = self.ending(false)
        {
            flow = ended;
        }
        self.end(last, flow)
    }

    /// One hand-over. `Some` once the link is gone: [`Went::Break`] for a
    /// close that settled, as the turn that settles it returns; `owner`
    /// turns that into [`Went::Closed`].
    fn ending(&mut self, owner: bool) -> Option<Went> {
        let ended = self.drive(owner)?;
        match ended {
            Went::Break if self.alive() => self.link = Link::Settled,
            _ => self.abort(),
        }
        Some(match ended {
            Went::Break if owner => Went::Closed,
            ended => ended,
        })
    }

    fn drive(&mut self, owner: bool) -> Option<Went> {
        let (now, closing, kind) = (self.now, self.close.is_some(), self.setup.kind);
        let owed = self.queued(false) > 0 || self.status().is_some();
        match self.link {
            Link::Settled => return Some(Went::Break),
            Link::Unopened if !owed => return Some(Went::Break),
            Link::Unopened | Link::Dropped => return Some(Went::Unsupported),
            Link::Opening | Link::Open => {}
        }
        // The bound first, then expiry or the stuck bound.
        if closing {
            self.began.get_or_insert(now);
            if self.spent() {
                return Some(Went::TimedOut);
            }
            for lane in &mut self.lanes {
                lane.queue.retain(|expirable| !expirable);
            }
        } else if let Some(stuck) = self.setup.stuck {
            let holds = |lane: &Sends| lane.queue.contains(&false);
            let idle = |lane: &Sends| now.saturating_sub(lane.moved) >= stuck;
            if self.lanes.iter().any(|lane| holds(lane) && idle(lane)) {
                return Some(Went::Stuck);
            }
        }
        if owner && self.link == Link::Opening {
            match self.setup.opens {
                Some(true) => self.link = Link::Open,
                Some(false) => return Some(Went::Failed),
                None => {}
            }
        }
        let (fold, mut flushed) = (kind == Kind::Folded, true);
        if self.link == Link::Open && kind != Kind::Plain {
            // A folded link whose sink is shutting, or closed, takes no frame;
            // one whose sink closed asks nothing more of it.
            let queued = self.lanes.iter().any(|lane| !lane.queue.is_empty());
            match self.sink {
                Sink::Shutting { .. } | Sink::Closed if queued => return Some(Went::Unsupported),
                Sink::Open if self.broken => return Some(Went::Failed),
                _ => {}
            }
            // Reliable heads first, then expirable ones, the main lane before the second.
            loop {
                // A folded link takes one frame at a time: the last one must have been flushed.
                let room = !(fold && self.unflushed && !self.flushes);
                let ready = |expirable: bool| {
                    let head =
                        |lane: &Sends| !lane.blocked && lane.queue.front() == Some(&expirable);
                    self.lanes.iter().position(head).filter(|_| room)
                };
                let Some(at) = ready(false).or_else(|| ready(true)) else {
                    break;
                };
                let lane = self.lanes.get_mut(at)?;
                let expirable = lane.queue.pop_front()?;
                lane.moved = now;
                self.taken.push((at == 1, expirable));
                self.unflushed = true;
            }
            let [main, _] = &self.lanes;
            if self.finish == (true, false) && main.queue.is_empty() {
                self.finish.1 = true;
                self.ends += usize::from(kind == Kind::Lanes);
            }
            // The flush. A folded link's also closes its sink for a finished main lane.
            let closes = match self.sink {
                Sink::Open if !self.flushes => {
                    flushed = false;
                    false
                }
                Sink::Open => {
                    self.unflushed = false;
                    fold && self.finish.1
                }
                Sink::Shutting { finished } => finished,
                Sink::Closed => false,
            };
            // The flush polls that close and does not wait for it.
            if closes && let Err(failed) = self.shut(true) {
                return Some(failed);
            }
        }
        if !closing || self.link == Link::Opening {
            return None;
        }
        let status = self.status();
        let refused = status.is_some() && self.setup.refuses;
        match kind {
            Kind::Plain if status.is_some() => Some(Went::Unsupported),
            Kind::Plain => Some(Went::Break),
            // The shutdown is asked for once the edge took everything and flushed it.
            _ if self.waits() || !flushed => None,
            Kind::Lanes if refused => Some(Went::Unsupported),
            Kind::Lanes => self.settles.then(|| {
                self.closed = Some(status);
                Went::Break
            }),
            Kind::Folded => self.fold(status),
        }
    }

    /// Poll the close of a folded link's sink, which is shutting from here
    /// on. `Ok` with whether it closed; `Err` with how a sink that failed ends the link.
    fn shut(&mut self, finished: bool) -> Result<bool, Went> {
        self.sink = Sink::Shutting { finished };
        if self.broken {
            return Err(Went::Failed);
        }
        if self.settles {
            self.sink = Sink::Closed;
            self.closed.get_or_insert(None);
        }
        Ok(self.settles)
    }

    /// A folded link's close: the status and the sink's close, then the peer's end.
    fn fold(&mut self, status: Option<u64>) -> Option<Went> {
        if status.is_some() && !self.sent {
            // A sink that is closed, or closing, takes no status.
            if self.sink != Sink::Open || self.finish.1 {
                return Some(Went::Unsupported);
            }
            let [main, _] = &self.lanes;
            if main.blocked {
                return None;
            }
            if self.setup.refuses {
                return Some(Went::Unsupported);
            }
            (self.closed, self.sent) = (Some(status), true);
            self.sink = Sink::Shutting { finished: false };
        }
        if self.sink != Sink::Closed {
            let finished = self.sink == Sink::Shutting { finished: true };
            match self.shut(finished) {
                Ok(true) => {}
                Ok(false) => return None,
                Err(failed) => return Some(failed),
            }
        }
        // What the peer still sends is discarded, up to its close.
        while !self.drained {
            match self.inbound.pop_front() {
                Some(next) => self.drained = next.is_err(),
                None if std::mem::take(&mut self.cut) => return Some(Went::Failed),
                None => return None,
            }
        }
        Some(Went::Break)
    }
}

/// A machine that does what it is told: the [`Do`] of a command or of a
/// frame, and its [`Setup`]'s when the link opens, closes or fails. It
/// emits what it was stepped with.
pub struct Probe<P: Protocol> {
    setup: Setup,
    clock: Manual,
    /// A frame to send, reliable or expirable, and the second lane.
    frame: fn(bool) -> Option<P::Up>,
    side: P::Lane,
    finished: bool,
    /// The reliable frames it queued.
    pub reliable: usize,
    /// The first close it asked for, with the code of its status.
    pub close: Option<Option<u64>>,
}

impl<P: Protocol> Probe<P> {
    /// The probe of `setup`, which moves `clock` in a slow step, sends the
    /// frames `frame` makes (`None`: it sends nothing and finishes
    /// nothing) and has `side` for its second lane.
    pub fn new(
        setup: Setup,
        clock: Manual,
        frame: fn(bool) -> Option<P::Up>,
        side: P::Lane,
    ) -> Self {
        Self {
            setup,
            clock,
            frame,
            side,
            finished: false,
            reliable: 0,
            close: None,
        }
    }
}

impl<P: Protocol<Down = Do>> Machine for Probe<P> {
    type Link = P;
    type Command = Do;
    type Event = Saw;

    fn step(&mut self, now: Duration, input: Input<Do, P>, out: &mut Tx<P, Saw>) -> Turn {
        let (saw, plan) = match input {
            Input::Opened(_) => (Saw::Opened, self.setup.opened),
            Input::Command(plan) => (Saw::Command, plan),
            Input::Frame(_, plan) => (Saw::Frame, plan),
            Input::Closed(close) => (Saw::Closed(close.map(|close| close.code)), self.setup.ended),
            Input::Failed(_) => (Saw::Failed, self.setup.ended),
            _ => return Ok(ControlFlow::Continue(())),
        };
        out.emit(saw)?;
        let side = plan.side && self.setup.kind == Kind::Lanes;
        let lane = match side {
            true => self.side,
            false => P::Lane::MAIN,
        };
        if side || !self.finished {
            for _ in 0..plan.reliable {
                if let Some(frame) = (self.frame)(false) {
                    out.send(lane, frame)?;
                    self.reliable += 1;
                }
            }
            for _ in 0..plan.expirable {
                if let Some(frame) = (self.frame)(true) {
                    out.send_until(lane, frame, now + HOUR)?;
                }
            }
        }
        if plan.finish && !self.finished && (self.frame)(false).is_some() {
            out.finish(P::Lane::MAIN)?;
            self.finished = true;
        }
        if let Some(close) = plan.close {
            out.close(close.map(|code| Close::new(code, "")));
            self.close.get_or_insert(close);
        }
        self.clock.advance(plan.slow);
        match plan.flow {
            Flow::Continue => Ok(ControlFlow::Continue(())),
            Flow::Break => Ok(ControlFlow::Break(())),
            Flow::Fail => Err(ProviderError::Truncated),
        }
    }
}

/// A session to run, the operations on it, and what happens while its
/// close is pending, all chosen by `seed`: every way a step returns, each
/// with frames, a finish and a close with and without a status; an edge
/// that blocks, fails, refuses a status and settles late; a dial that
/// opens, fails, stays pending or was never needed; an edge whose flush
/// is pending; a peer that closes and a read that fails; and a clock that
/// passes the bound or does not.
pub fn sequence(seed: u64, len: usize) -> (Setup, Vec<Op>, Vec<Op>) {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = |below: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) % below.max(1)
    };
    let kind = match seed % 3 {
        0 => Kind::Plain,
        1 => Kind::Folded,
        _ => Kind::Lanes,
    };
    let stuck = match next(4) {
        0 => Some(Duration::ZERO),
        1 => Some(Duration::from_millis(10)),
        2 => Limits::default().stuck,
        _ => None,
    };
    // The unit the clock moves by: the bound, where there is one to pass.
    let unit = stuck
        .filter(|stuck| !stuck.is_zero())
        .unwrap_or(Duration::from_secs(1));
    let plan = |next: &mut dyn FnMut(u64) -> u64, flows: u64| Do {
        reliable: (next(3) == 0).into(),
        expirable: (next(4) == 0).into(),
        side: kind == Kind::Lanes && next(3) == 0,
        finish: next(8) == 0,
        close: match next(8) {
            0 => Some(None),
            1 => Some(Some(1000 + next(2))),
            _ => None,
        },
        slow: match next(8) {
            0 => unit,
            _ => Duration::ZERO,
        },
        flow: match next(flows) {
            0 => Flow::Fail,
            1..=3 => Flow::Break,
            _ => Flow::Continue,
        },
    };
    let setup = Setup {
        kind,
        opens: match next(5) {
            0 => Some(false),
            1 => None,
            _ => Some(true),
        },
        accepted: false,
        stuck,
        refuses: next(4) == 0,
        opened: plan(&mut next, 16),
        ended: plan(&mut next, 3),
    };
    // A link that opens is, one time in three, given to the session already open.
    let accepted = setup.opens == Some(true) && next(3) == 0;
    let setup = Setup { accepted, ..setup };
    let op = |next: &mut dyn FnMut(u64) -> u64, owner: bool| match next(44) {
        0..=9 if owner => Op::Turn,
        10..=15 if owner => Op::Command(plan(next, 10)),
        16 if owner => Op::Abort,
        0..=21 => Op::Deliver(plan(next, 10)),
        22 | 23 => Op::Closes((next(2) == 0).then_some(4000)),
        24 => Op::Cut,
        25..=27 => Op::Block(next(2) == 0),
        28..=30 => Op::Unblock(next(2) == 0),
        31 if next(3) == 0 => Op::Breaks,
        31 | 32 => Op::Settles(false),
        33 | 34 => Op::Settles(true),
        35 | 36 => Op::Opens(next(3) > 0),
        37 => Op::Advance(unit / 4),
        38 => Op::Advance(unit / 2),
        39 => Op::Advance(unit),
        40 | 41 => Op::Flushes(false),
        _ => Op::Flushes(true),
    };
    let ops = (0..len).map(|_| op(&mut next, true)).collect();
    let tail = (0..len / 2).map(|_| op(&mut next, false)).collect();
    (setup, ops, tail)
}

#[cfg(test)]
mod tests;
