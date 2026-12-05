//! The session's decisions, as one pure function. [`Core::advance`] is
//! given the time and what the edge answered, and returns the one thing to
//! do next, by value: an [`Act`]. It polls nothing, reads no clock and holds
//! no waker. The driver in the parent module performs each act and hands
//! its answer back with the continuation the act carried, so an answer can
//! only reach the decision that asked for it, and nothing is remembered
//! between calls but the session's own state.
//!
//! An act borrows the handle it is done on from the [`Phase`] that holds
//! it. The dial is moved out in its act and comes back only while it is
//! pending, so a completed dial has no place to be polled from, and only a
//! running session's phase lends a reader, so a link whose end was stepped
//! is not read again.

use std::ops::ControlFlow;
use std::task::Poll;

use super::close::{Fate, Flushed, Gone, How, Settled, Within, verdict};
use super::lanes::{Receipt, Scan, Taken};
use super::units::{At, Bytes, Count, Owed};
use super::{DownOf, Input, LaneOf, Machine, Turn, Tx, UpOf};
use crate::driver::LinkMeta;
use crate::error::ProviderError;
use crate::link::{Close, End, Protocol, Recv, Sent};

/// The handles a session's states carry. The core never looks inside one.
pub(crate) trait Edge {
    /// A dial that has not completed.
    type Dial;
    /// A plain reply: frames to read, nothing to send on and nothing to shut down.
    type Plain;
    /// A full link.
    type Full;
    /// A timer that was armed.
    type Sleep;

    /// Whether the link was open when `dial` was made.
    fn accepted(dial: &Self::Dial) -> bool;
}

/// What a dial opened.
pub(crate) enum Open<E: Edge> {
    Plain(E::Plain),
    Full(E::Full),
}

/// A link the session holds.
pub(crate) enum Wire<E: Edge> {
    Opening(E::Dial),
    Plain(E::Plain),
    Full(E::Full),
}

/// The state of a session's link. Each state holds what exists in it and no more.
pub(crate) enum Phase<E: Edge> {
    /// Turns step the machine and hand over.
    Running(Wire<E>),
    /// A turn or a command ended the session. The link is kept for a close.
    Over(Wire<E>),
    /// The link is gone.
    Gone(Gone),
}

/// The one timer, with the time it was made for.
pub(crate) type Timer<E> = Option<(At, <E as Edge>::Sleep)>;

/// What a phase's link is, without its handle.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Opening,
    Plain,
    Full,
    Gone,
}

impl<E: Edge> Phase<E> {
    fn kind(&self) -> Kind {
        match self {
            Self::Running(wire) | Self::Over(wire) => match wire {
                Wire::Opening(_) => Kind::Opening,
                Wire::Plain(_) => Kind::Plain,
                Wire::Full(_) => Kind::Full,
            },
            Self::Gone(_) => Kind::Gone,
        }
    }

    /// What letting go of the link now leaves: one that had opened, or was
    /// given open, is dropped unsettled, and one that is gone stays as it ended.
    fn left(&self) -> Gone {
        match self {
            Self::Running(wire) | Self::Over(wire) => match wire {
                Wire::Opening(dial) if !E::accepted(dial) => Gone::Unopened,
                Wire::Opening(_) | Wire::Plain(_) | Wire::Full(_) => Gone::Dropped,
            },
            Self::Gone(gone) => *gone,
        }
    }

    /// The full link, to act on, or the phase back.
    fn full(&mut self) -> Result<&mut E::Full, &mut Self> {
        match self {
            Self::Running(Wire::Full(link)) | Self::Over(Wire::Full(link)) => Ok(link),
            other @ (Self::Running(Wire::Opening(_) | Wire::Plain(_))
            | Self::Over(Wire::Opening(_) | Wire::Plain(_))
            | Self::Gone(_)) => Err(other),
        }
    }

    /// What a running session reads from, or the phase back.
    fn reader(&mut self) -> Result<Reader<'_, E>, &mut Self> {
        match self {
            Self::Running(Wire::Plain(frames)) => Ok(Reader::Plain(frames)),
            Self::Running(Wire::Full(link)) => Ok(Reader::Full(link)),
            other @ (Self::Running(Wire::Opening(_)) | Self::Over(_) | Self::Gone(_)) => Err(other),
        }
    }
}

/// What the tick rule remembers of one deadline, and that deadline. It is
/// dropped whole when the deadline seen is another.
#[derive(Clone, Copy, Default)]
pub(crate) struct Ticks(Option<(At, Mark)>);

#[derive(Clone, Copy, PartialEq)]
enum Mark {
    /// The last turn stepped a frame with it already past.
    Late,
    Ticked,
}

/// The machine's deadline as one turn saw it: the one not ticked yet, and
/// whether it was already past.
#[derive(Clone, Copy)]
pub(crate) struct Due {
    due: Option<At>,
    past: Option<At>,
}

/// What one poll may still do: lane frames to hand over, and inputs to read.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    budget: Count,
    reads: Count,
}

/// Which hand-over this is: a turn's before it reads, a turn's after a
/// step that returned this, or a close's.
#[derive(Clone, Copy)]
enum Why {
    Before,
    After(ControlFlow<()>),
    Owner,
}

/// A hand-over in progress: what its poll may still do, which one it is,
/// and the permit for its next act.
pub(crate) struct Hand {
    run: Run,
    why: Why,
    within: Within,
}

/// Whether the session a dial was taken from was running.
#[derive(Clone, Copy)]
enum Stage {
    Running,
    Over,
}

/// What a dial is polled for.
enum Asked {
    Turn(Run, Due),
    Close(Hand),
}

/// What a wait is for.
#[derive(Clone, Copy)]
enum For {
    Turn(Due),
    Close,
}

/// The continuations: each is made here only, and carried by the one act it belongs to.
pub(crate) struct Dialing(Stage, Asked);
pub(crate) struct Reading(Run, Due);
pub(crate) struct Offering<L>(Hand, L, Scan);
pub(crate) struct Handing<L>(Hand, Receipt<L>);
pub(crate) struct Posting(Hand, Bytes);
pub(crate) struct Ending(Hand);
pub(crate) struct Flushing(Hand);
pub(crate) struct Shutting(Hand, Flushed);
pub(crate) struct Arming(Run, At, For);
pub(crate) struct Sleeping(Run, At, For);
pub(crate) struct Stepped(Run, ControlFlow<()>);
pub(crate) struct Woken(Option<Hand>);

/// What a read is done on.
pub(crate) enum Reader<'a, E: Edge> {
    Plain(&'a mut E::Plain),
    Full(&'a mut E::Full),
}

/// The one thing to do next. Each act but the last two is answered with the [`Resume`] of its token.
pub(crate) enum Act<'a, M: Machine, E: Edge> {
    /// Poll the dial, and give it back if it is still pending.
    Dial(E::Dial, Dialing),
    /// Poll the link for its next input.
    Read(Reader<'a, E>, Reading),
    /// Ask whether the edge can take a frame of the lane.
    Ready(&'a mut E::Full, LaneOf<M>, Offering<LaneOf<M>>),
    /// Hand the edge the frame it is ready for.
    Send(
        &'a mut E::Full,
        LaneOf<M>,
        Owed<UpOf<M>>,
        Handing<LaneOf<M>>,
    ),
    /// Hand the edge a datagram.
    Datagram(&'a mut E::Full, UpOf<M>, Posting),
    /// End a half of a lane.
    End(&'a mut E::Full, LaneOf<M>, End, Ending),
    /// Flush, without waiting.
    Flush(&'a mut E::Full, Flushing),
    /// Shut the link down in order, with the status.
    Shut(&'a mut E::Full, Option<&'a Close>, Shutting),
    /// Make a timer for the time.
    Arm(At, Arming),
    /// Poll the timer.
    Sleep(&'a mut E::Sleep, Sleeping),
    /// The machine was stepped: come back with the time it is now.
    Now(Stepped),
    /// Wake this task: work is left that no readiness was asked for.
    Wake(Woken),
    /// What the turn returns.
    Return(Poll<Turn>),
    /// The link ended, or a close is pending. A turn given this as `Ok` is `Break`.
    Closed(Poll<Result<Settled, ProviderError>>),
}

/// What a poll of the dial gave.
pub(crate) enum Dialed<E: Edge> {
    /// Nothing yet: the dial, to keep.
    Pending(E::Dial),
    Opened(Open<E>, LinkMeta),
    Failed(ProviderError),
}

type Polled<T> = Poll<Result<T, ProviderError>>;

/// What happened: a call of the owner, or the edge's answer to an act.
pub(crate) enum Resume<M: Machine, E: Edge> {
    /// A poll of a turn begins.
    Turn,
    /// A poll of a close begins.
    Close,
    Dialed(Dialing, Dialed<E>),
    Read(Reading, Polled<Recv<DownOf<M>, LaneOf<M>>>),
    Ready(Offering<LaneOf<M>>, Polled<()>),
    Sent(Handing<LaneOf<M>>, Result<(), ProviderError>),
    Posted(Posting, Result<Sent, ProviderError>),
    Ended(Ending, Result<(), ProviderError>),
    Flushed(Flushing, Polled<()>),
    Shut(Shutting, Polled<()>),
    /// The timer that was made.
    Armed(Arming, E::Sleep),
    Slept(Sleeping, Poll<()>),
    Now(Stepped),
    Woken(Woken),
}

/// A session's state, borrowed for one decision.
pub(crate) struct Core<'a, M: Machine, E: Edge> {
    pub(crate) machine: &'a mut M,
    pub(crate) tx: &'a mut Tx<M::Link, M::Event>,
    pub(crate) phase: &'a mut Phase<E>,
    pub(crate) timer: &'a mut Timer<E>,
    pub(crate) ticks: &'a mut Ticks,
}

const BREAK: Turn = Ok(ControlFlow::Break(()));

impl<'a, M: Machine, E: Edge> Core<'a, M, E> {
    /// Decide the next act from what happened, at `now`.
    pub(crate) fn advance(mut self, now: At, resume: Resume<M, E>) -> Act<'a, M, E> {
        match resume {
            // An ended session hands nothing over and checks no bound.
            Resume::Turn => match self.phase {
                Phase::Running(_) => {
                    let run = self.run();
                    self.top(now, run)
                }
                Phase::Over(_) | Phase::Gone(_) => Act::Return(Poll::Ready(BREAK)),
            },
            Resume::Close => {
                self.tx.close.ask(None);
                let run = self.run();
                self.hand_over(now, run, Why::Owner)
            }
            Resume::Dialed(Dialing(stage, asked), dialed) => match (asked, dialed) {
                (Asked::Turn(run, due), Dialed::Pending(dial)) => {
                    self.hold(stage, Wire::Opening(dial));
                    self.idle(run, due)
                }
                (Asked::Turn(run, due), Dialed::Opened(open, meta)) => {
                    self.opened(stage, open);
                    self.given(now, run, due, Input::Opened(meta))
                }
                // A dial that failed is not held again: the link never opened.
                (Asked::Turn(run, due), Dialed::Failed(error)) => {
                    self.given(now, run, due, Input::Failed(error))
                }
                (Asked::Close(hand), Dialed::Pending(dial)) => {
                    self.hold(stage, Wire::Opening(dial));
                    match self.renew(now, hand) {
                        Ok((core, hand)) => core.frames(now, hand, Scan::START),
                        Err(ended) => ended,
                    }
                }
                (Asked::Close(hand), Dialed::Opened(open, _)) => {
                    self.opened(stage, open);
                    match self.renew(now, hand) {
                        Ok((core, hand)) => core.frames(now, hand, Scan::START),
                        Err(ended) => ended,
                    }
                }
                (Asked::Close(_), Dialed::Failed(error)) => self.ended(Err(error)),
            },
            Resume::Read(Reading(run, due), read) => match read {
                Poll::Pending => self.idle(run, due),
                Poll::Ready(Ok(Recv::Frame(lane, frame))) => {
                    self.given(now, run, due, Input::Frame(lane, frame))
                }
                Poll::Ready(Ok(Recv::Datagram(frame))) => {
                    self.given(now, run, due, Input::Datagram(frame))
                }
                Poll::Ready(Ok(Recv::Lane(lane, event))) => {
                    self.given(now, run, due, Input::Lane(lane, event))
                }
                Poll::Ready(Ok(Recv::Closed(close))) => {
                    self.given(now, run, due, Input::Closed(close))
                }
                Poll::Ready(Err(error)) => self.given(now, run, due, Input::Failed(error)),
            },
            Resume::Ready(Offering(hand, lane, next), ready) => match ready {
                Poll::Pending => match self.renew(now, hand) {
                    Ok((core, hand)) => core.frames(now, hand, next),
                    Err(ended) => ended,
                },
                Poll::Ready(Err(error)) => self.ended(Err(error)),
                // The bound is asked before the frame leaves its lane.
                Poll::Ready(Ok(())) => match self.renew(now, hand) {
                    Ok((core, hand)) => core.admit(now, hand, lane, next),
                    Err(ended) => ended,
                },
            },
            Resume::Sent(Handing(hand, receipt), sent) => match sent {
                Ok(()) => {
                    self.tx.lanes.sent(receipt, now);
                    let Hand { run, why, within } = hand;
                    let budget = run.budget.less(Count::ONE);
                    let run = Run { budget, ..run };
                    match self.renew(now, Hand { run, why, within }) {
                        Ok((core, hand)) => core.frames(now, hand, Scan::START),
                        Err(ended) => ended,
                    }
                }
                // An error is not a hand-over: the frame goes with the link.
                Err(error) => self.ended(Err(error)),
            },
            Resume::Posted(Posting(hand, size), posted) => match posted {
                Ok(sent) => {
                    self.tx.lanes.posted(sent, size);
                    match self.renew(now, hand) {
                        Ok((core, hand)) => core.datagrams(now, hand),
                        Err(ended) => ended,
                    }
                }
                Err(error) => self.ended(Err(error)),
            },
            Resume::Ended(Ending(hand), ended) => match ended {
                Ok(()) => match self.renew(now, hand) {
                    Ok((core, hand)) => core.ends(now, hand),
                    Err(ended) => ended,
                },
                Err(error) => self.ended(Err(error)),
            },
            // Pushed without waiting: only a close waits for a flush.
            Resume::Flushed(Flushing(hand), flushed) => match Flushed::of(flushed) {
                Ok(flushed) => match self.renew(now, hand) {
                    Ok((core, hand)) => core.shut(now, hand, flushed),
                    Err(ended) => ended,
                },
                Err(error) => self.ended(Err(error)),
            },
            Resume::Shut(Shutting(hand, flushed), shut) => match shut {
                Poll::Pending => self.rest(now, hand),
                Poll::Ready(shut) => self.ended(verdict(How::Shut(flushed, shut))),
            },
            Resume::Armed(Arming(run, at, on), sleep) => {
                let (_, sleep) = self.timer.insert((at, sleep));
                Act::Sleep(sleep, Sleeping(run, at, on))
            }
            Resume::Slept(Sleeping(run, at, on), slept) => match slept {
                Poll::Pending => match on {
                    For::Turn(_) => Act::Return(Poll::Pending),
                    For::Close => Act::Closed(Poll::Pending),
                },
                Poll::Ready(()) => {
                    let armed = self.timer.take().map(|(armed, _)| armed);
                    match on {
                        // A timer that was made for another time, or fired before
                        // the clock read its time, gives no tick.
                        For::Turn(due) => {
                            match armed == Some(at) && due.due == Some(at) && now >= at {
                                true => self.given(now, run, due, Input::Tick),
                                false => self.top(now, run),
                            }
                        }
                        For::Close => {
                            let run = self.run();
                            self.hand_over(now, run, Why::Owner)
                        }
                    }
                }
            },
            Resume::Now(Stepped(run, flow)) => self.hand_over(now, run, Why::After(flow)),
            Resume::Woken(Woken(Some(hand))) => match self.renew(now, hand) {
                Ok((core, hand)) => core.datagrams(now, hand),
                Err(ended) => ended,
            },
            Resume::Woken(Woken(None)) => Act::Return(Poll::Pending),
        }
    }

    /// Step the machine with `command` now. A command hands nothing over.
    pub(crate) fn command(mut self, now: At, command: M::Command) -> Turn {
        match self.phase {
            Phase::Running(_) => {}
            Phase::Over(_) | Phase::Gone(_) => return BREAK,
        }
        let flow = self.stepped(now, Input::Command(command));
        self.settle(&flow, false);
        flow
    }

    /// Let go of the link: nothing more is read or sent, and a status that
    /// was asked for goes with it.
    pub(crate) fn abort(&mut self) {
        *self.phase = Phase::Gone(self.phase.left());
        *self.timer = None;
        self.tx.close.end(Fate::Abandoned);
    }

    /// What one poll may do. A budget of 0 is taken as 1.
    fn run(&self) -> Run {
        let budget = Count::of(self.tx.lanes.limits.budget.max(1));
        Run {
            budget,
            reads: budget,
        }
    }

    /// The close's bound at the time of the event in hand: every act of a
    /// hand-over is built with the permit this gives.
    fn renew(self, now: At, hand: Hand) -> Result<(Self, Hand), Act<'a, M, E>> {
        let Hand {
            run,
            why,
            within: _,
        } = hand;
        match self.tx.close.check(now, self.tx.lanes.limits.stuck) {
            Ok(within) => Ok((self, Hand { run, why, within })),
            Err(spent) => Err(self.ended(Err(spent.into()))),
        }
    }

    /// The top of a turn: a hand-over when anything waits, then an input.
    fn top(self, now: At, run: Run) -> Act<'a, M, E> {
        // A full link is flushed every turn: the edge may hold a frame its lane could not take.
        match self.phase.kind() == Kind::Full || self.tx.pending() {
            true => self.hand_over(now, run, Why::Before),
            false => self.input(now, run),
        }
    }

    /// One hand-over, in the ending table's order: how a link that is gone
    /// ended; the close's bound; expiry and the stuck bound; for a close's
    /// own, the dial; then frames, datagrams, lane ends, a flush and the shutdown.
    fn hand_over(self, now: At, run: Run, why: Why) -> Act<'a, M, E> {
        if let Phase::Gone(gone) = *self.phase {
            // Nothing can take what a link that is gone was owed.
            let owed = self.tx.lanes.stats.pending_reliable > 0 || self.tx.close.owes_status();
            return self.ended(verdict(How::Gone { gone, owed }));
        }
        // A close past its bound is over before anything more is handed over, opened or shut down.
        let within = match self.tx.close.check(now, self.tx.lanes.limits.stuck) {
            Ok(within) => within,
            Err(spent) => return self.ended(Err(spent.into())),
        };
        if let Err(stuck) = self.tx.lanes.keep(now, self.tx.close.asked()) {
            return self.ended(Err(stuck));
        }
        let hand = Hand { run, why, within };
        match why {
            // A close opens a link that is still opening, without stepping the machine.
            Why::Owner => match self.dial() {
                Ok((dial, stage)) => Act::Dial(dial, Dialing(stage, Asked::Close(hand))),
                Err(core) => core.frames(now, hand, Scan::START),
            },
            Why::Before | Why::After(_) => self.frames(now, hand, Scan::START),
        }
    }

    /// The frames of a hand-over: reliable heads first, then expirable
    /// ones, each lane offered on its own, up to the poll's budget. Only a
    /// full link is handed anything.
    fn frames(self, now: At, hand: Hand, scan: Scan) -> Act<'a, M, E> {
        if self.phase.kind() != Kind::Full {
            return self.shut(now, hand, None);
        }
        let spent = hand.run.budget.is_zero();
        let offer = self.tx.lanes.offer(scan).filter(|_| !spent);
        match offer {
            Some((lane, next)) => match self.full() {
                Ok((link, _)) => Act::Ready(link, lane, Offering(hand, lane, next)),
                Err(core) => core.shut(now, hand, None),
            },
            // No readiness was asked for what the spent budget left queued.
            None if spent && self.tx.lanes.holds() => Act::Wake(Woken(Some(hand))),
            None => self.datagrams(now, hand),
        }
    }

    /// The edge is ready for `lane`: its head leaves the queue for the edge,
    /// unless it is past its time at this admission.
    fn admit(self, now: At, hand: Hand, lane: LaneOf<M>, next: Scan) -> Act<'a, M, E> {
        match self.tx.lanes.take(lane, now) {
            Taken::Frame(frame, receipt) => match self.full() {
                Ok((link, _)) => Act::Send(link, lane, frame, Handing(hand, receipt)),
                Err(core) => {
                    frame.abandoned();
                    core.shut(now, hand, None)
                }
            },
            Taken::Expired => self.frames(now, hand, Scan::START),
            Taken::Nothing => self.frames(now, hand, next),
        }
    }

    /// The datagrams of a hand-over, oldest first.
    fn datagrams(self, now: At, hand: Hand) -> Act<'a, M, E> {
        if self.phase.kind() != Kind::Full {
            return self.shut(now, hand, None);
        }
        let Some(frame) = self.tx.datagrams.pop_front() else {
            return self.ends(now, hand);
        };
        let size = Bytes::of(<M::Link as Protocol>::size(&frame));
        match self.full() {
            Ok((link, _)) => Act::Datagram(link, frame, Posting(hand, size)),
            Err(core) => core.shut(now, hand, None),
        }
    }

    /// The lane ends of a hand-over, then its flush.
    fn ends(self, now: At, hand: Hand) -> Act<'a, M, E> {
        let end = match self.phase.kind() {
            Kind::Full => self.tx.lanes.next_end(),
            Kind::Opening | Kind::Plain | Kind::Gone => None,
        };
        match self.full() {
            Ok((link, _)) => match end {
                Some((lane, how)) => Act::End(link, lane, how, Ending(hand)),
                None => Act::Flush(link, Flushing(hand)),
            },
            Err(core) => core.shut(now, hand, None),
        }
    }

    /// The end of a hand-over: with a close asked for, nothing left queued
    /// and the flush returned, the edge's shutdown with the status. A plain
    /// reply settles here, or refuses what it cannot carry.
    fn shut(self, now: At, hand: Hand, flushed: Option<Flushed>) -> Act<'a, M, E> {
        if !self.tx.close.asked() {
            return self.rest(now, hand);
        }
        match self.phase.kind() {
            Kind::Full => {
                // The shutdown is asked for once the edge took everything and flushed it.
                let Some(flushed) = flushed.filter(|_| !self.tx.lanes.waits()) else {
                    return self.rest(now, hand);
                };
                match self.full() {
                    Ok((link, tx)) => Act::Shut(link, tx.close.status(), Shutting(hand, flushed)),
                    Err(core) => core.rest(now, hand),
                }
            }
            Kind::Plain => {
                let (status, waits) = (self.tx.close.owes_status(), self.tx.lanes.waits());
                self.ended(verdict(How::Plain { status, waits }))
            }
            Kind::Opening | Kind::Gone => self.rest(now, hand),
        }
    }

    /// A hand-over that did not end the link: what its turn or its close does next.
    fn rest(mut self, now: At, hand: Hand) -> Act<'a, M, E> {
        let Hand {
            run,
            why,
            within: _,
        } = hand;
        match why {
            Why::Before => self.input(now, run),
            Why::After(flow) => {
                let flow = Ok(flow);
                self.settle(&flow, false);
                Act::Return(Poll::Ready(flow))
            }
            // A bound that has no time arms no timer: each poll still checks it.
            Why::Owner => match self.tx.close.bound(self.tx.lanes.limits.stuck) {
                None => Act::Closed(Poll::Pending),
                Some(at) => self.wait(run, at, For::Close),
            },
        }
    }

    /// The one owner of how a link ends: `Ok` with the permit of a close
    /// that succeeded, as [`verdict`] says.
    /// An error drops the link; one that is gone keeps how it ended.
    fn ended(mut self, ended: Result<Settled, ProviderError>) -> Act<'a, M, E> {
        match &ended {
            Ok(_) => {
                match self.phase {
                    Phase::Running(_) | Phase::Over(_) => *self.phase = Phase::Gone(Gone::Settled),
                    Phase::Gone(_) => {}
                }
                *self.timer = None;
                self.tx.close.end(Fate::Taken);
            }
            Err(_) => self.abort(),
        }
        Act::Closed(Poll::Ready(ended))
    }

    /// The input of a turn: a tick that a frame left past, the dial, or the
    /// link's next. A close reads the link no more, and nor does a session
    /// whose owner has left too many events untaken: the dial is polled all the same.
    fn input(mut self, now: At, run: Run) -> Act<'a, M, E> {
        let due = self.deadline();
        let mark = self.ticks.0.map(|(_, mark)| mark);
        let due = due.filter(|_| mark != Some(Mark::Ticked));
        let past = due.filter(|at| *at < now);
        let due = Due { due, past };
        let kind = self.phase.kind();
        if kind == Kind::Gone {
            return Act::Return(Poll::Ready(BREAK));
        }
        if past.is_some() && mark == Some(Mark::Late) {
            return self.given(now, run, due, Input::Tick);
        }
        // What still comes after a close was asked for is the edge's while it settles.
        let reading = !self.tx.close.asked() && self.tx.events.len() < self.tx.lanes.limits.events;
        match kind {
            Kind::Opening => match self.dial() {
                Ok((dial, stage)) => Act::Dial(dial, Dialing(stage, Asked::Turn(run, due))),
                Err(core) => core.idle(run, due),
            },
            Kind::Plain | Kind::Full if reading => match self.reader() {
                Ok(reader) => Act::Read(reader, Reading(run, due)),
                Err(core) => core.idle(run, due),
            },
            Kind::Plain | Kind::Full | Kind::Gone => self.idle(run, due),
        }
    }

    /// The link is pending: one timer, for the earliest of the machine's
    /// deadline, the next expiry and the bounds. The time is worked out
    /// from the session's state on every call.
    fn idle(self, run: Run, due: Due) -> Act<'a, M, E> {
        let stuck = self.tx.lanes.limits.stuck;
        let queues = self.tx.lanes.wake_at(self.tx.close.asked());
        let wake = [due.due, queues, self.tx.close.bound(stuck)];
        match wake.into_iter().flatten().min() {
            Some(at) => self.wait(run, at, For::Turn(due)),
            None => {
                *self.timer = None;
                Act::Return(Poll::Pending)
            }
        }
    }

    /// Wait until `at` on the one timer: one made for a later time is
    /// replaced, and one made for an earlier time is waited out first.
    fn wait(self, run: Run, at: At, on: For) -> Act<'a, M, E> {
        self.timer.take_if(|(armed, _)| *armed > at);
        match self.timer {
            Some((_, sleep)) => Act::Sleep(sleep, Sleeping(run, at, on)),
            None => Act::Arm(at, Arming(run, at, on)),
        }
    }

    /// An input is in hand. The lane table says whether a frame or a lane
    /// event is the machine's to see; one that is not costs a read.
    fn given(
        mut self,
        now: At,
        run: Run,
        due: Due,
        input: Input<M::Command, M::Link>,
    ) -> Act<'a, M, E> {
        let (frame, tick, last, failed, heard) = match &input {
            Input::Frame(lane, _) => {
                let heard = self.tx.lanes.heard(*lane, None);
                (true, false, false, false, heard)
            }
            Input::Lane(lane, event) => {
                let heard = self.tx.lanes.heard(*lane, Some(*event));
                (false, false, false, false, heard)
            }
            Input::Tick => (false, true, false, false, true),
            Input::Closed(_) => (false, false, true, false, true),
            Input::Failed(_) => (false, false, true, true, true),
            Input::Opened(_) | Input::Command(_) | Input::Datagram(_) => {
                (false, false, false, false, true)
            }
        };
        if !heard {
            let reads = run.reads.less(Count::ONE);
            return match reads.is_zero() {
                true => Act::Wake(Woken(None)),
                false => self.top(now, Run { reads, ..run }),
            };
        }
        let late = due.past.filter(|_| frame).map(|at| (at, Mark::Late));
        let kept = late.or(self.ticks.0.filter(|(_, mark)| *mark == Mark::Ticked));
        self.ticks.0 = (due.due.filter(|_| tick).map(|at| (at, Mark::Ticked))).or(kept);
        // A link that failed is dropped before its machine hears of it.
        if failed {
            self.abort();
        }
        let flow = self.stepped(now, input);
        // The step took time: the time is asked again before its frames are handed over.
        let hands = !last && self.tx.pending();
        let flow = match flow {
            Ok(flow) if hands => return Act::Now(Stepped(run, flow)),
            Ok(flow) => Ok(flow),
            Err(error) => Err(error),
        };
        self.settle(&flow, last);
        Act::Return(Poll::Ready(flow))
    }

    fn stepped(&mut self, now: At, input: Input<M::Command, M::Link>) -> Turn {
        self.tx.lanes.now = now;
        let flow = self.machine.step(now.get(), input, self.tx);
        self.deadline();
        flow
    }

    /// The machine's deadline. One that is not the one remembered has
    /// moved: what was remembered goes, so a deadline set there again is new.
    fn deadline(&mut self) -> Option<At> {
        let due = self.machine.deadline().map(At::of);
        self.ticks.0.take_if(|(at, _)| due != Some(*at));
        due
    }

    /// What a step's result leaves of the session. `last`: its input was the link's end.
    fn settle(&mut self, flow: &Turn, last: bool) {
        match flow {
            Ok(ControlFlow::Continue(())) if !last => {}
            Ok(ControlFlow::Continue(()) | ControlFlow::Break(())) => self.over(),
            Err(_) => self.abort(),
        }
    }

    /// The session ended: no turn steps it or hands over for it again. Its link is kept.
    fn over(&mut self) {
        let was = std::mem::replace(self.phase, Phase::Gone(Gone::Dropped));
        *self.phase = match was {
            Phase::Running(wire) | Phase::Over(wire) => Phase::Over(wire),
            Phase::Gone(gone) => Phase::Gone(gone),
        };
    }

    fn hold(&mut self, stage: Stage, wire: Wire<E>) {
        *self.phase = match stage {
            Stage::Running => Phase::Running(wire),
            Stage::Over => Phase::Over(wire),
        };
    }

    fn opened(&mut self, stage: Stage, open: Open<E>) {
        let wire = match open {
            Open::Plain(frames) => Wire::Plain(frames),
            Open::Full(link) => Wire::Full(link),
        };
        self.hold(stage, wire);
    }

    /// The dial, moved out to be polled, or the core back when the link is
    /// not opening. Until the dial is given back the link is as letting go
    /// of it would leave it.
    fn dial(self) -> Result<(E::Dial, Stage), Self> {
        let left = self.phase.left();
        match std::mem::replace(self.phase, Phase::Gone(left)) {
            Phase::Running(Wire::Opening(dial)) => Ok((dial, Stage::Running)),
            Phase::Over(Wire::Opening(dial)) => Ok((dial, Stage::Over)),
            other @ (Phase::Running(Wire::Plain(_) | Wire::Full(_))
            | Phase::Over(Wire::Plain(_) | Wire::Full(_))
            | Phase::Gone(_)) => {
                *self.phase = other;
                Err(self)
            }
        }
    }

    /// The full link, to act on, and the queues to read, or the core back.
    #[allow(clippy::type_complexity)]
    fn full(self) -> Result<(&'a mut E::Full, &'a Tx<M::Link, M::Event>), Self> {
        let Self {
            machine,
            tx,
            phase,
            timer,
            ticks,
        } = self;
        match phase.full() {
            Ok(link) => Ok((link, tx)),
            Err(phase) => Err(Self {
                machine,
                tx,
                phase,
                timer,
                ticks,
            }),
        }
    }

    /// What a running session reads from, or the core back.
    fn reader(self) -> Result<Reader<'a, E>, Self> {
        let Self {
            machine,
            tx,
            phase,
            timer,
            ticks,
        } = self;
        match phase.reader() {
            Ok(reader) => Ok(reader),
            Err(phase) => Err(Self {
                machine,
                tx,
                phase,
                timer,
                ticks,
            }),
        }
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
