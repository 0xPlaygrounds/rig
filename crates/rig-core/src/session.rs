//! Sessions: the one shape every model call runs on. A [`Machine`] is the
//! state of a session: stepped with one [`Input`] and the time, it writes
//! its events into a [`Tx`], and does no I/O, reads no clock and takes no
//! lock. A [`Session`] is the only I/O: it polls the link a transport opens
//! and a [`Clock`]'s timer, and steps the machine with what came. A plain
//! HTTP call is the session whose request went with the dial, so its
//! machine takes no command and sends no frame. The rules that span calls
//! (loss, order, the lane lifecycle, close and drop, the turn) are in the
//! crate's `CONTRACT.md`.
//!
//! ```
//! use rig_core::session::Tx;
//!
//! let mut out = Tx::<rig_core::link::Downlink<()>, &str>::default();
//! assert!(out.emit("first").is_ok());
//! assert_eq!(out.take(), Some("first"));
//! ```

#![deny(
    clippy::arithmetic_side_effects,
    clippy::wildcard_enum_match_arm,
    unused_must_use
)]

use std::collections::VecDeque;
use std::future::Future;
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use crate::driver::{Exchange, Frames, LinkMeta, Opened, Opening, Transport};
use crate::error::{LinkError, ProviderError};
use crate::link::{Boxed, Close, Datagrams, End, LaneEvent, Protocol};

mod close;
mod core;
mod lanes;
mod units;
use self::close::{Closing, Settled};
use self::core::{Act, Core, Dialed, Edge, Open, Phase, Reader, Resume, Ticks, Timer, Wire};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use lanes::Lanes;
use units::At;

// What the tests of this module name through `super::*`.
#[cfg(test)]
use crate::link::{Link, Sent};

#[cfg(test)]
use lanes::{Scan, Taken};

/// How a step or a turn went: `Break` ends the session, as an error does.
pub type Turn = Result<ControlFlow<()>, ProviderError>;

/// The frame the machine `M` sends.
pub type UpOf<M> = <<M as Machine>::Link as Protocol>::Up;
/// The frame it reads.
pub type DownOf<M> = <<M as Machine>::Link as Protocol>::Down;
/// The lanes it names.
pub type LaneOf<M> = <<M as Machine>::Link as Protocol>::Lane;
/// Its link's mode.
pub type ModeOf<M> = <<M as Machine>::Link as Protocol>::Mode;
/// What dials its link.
pub type DialOf<M> = <<M as Machine>::Link as Protocol>::Dial;

/// What a machine is stepped with. An unhandled input is a compile error.
pub enum Input<C, P: Protocol> {
    /// The link opened, with what its edge learned. Always first.
    Opened(LinkMeta),
    /// The owner asked for something.
    Command(C),
    /// A frame on a lane, in that lane's order.
    Frame(P::Lane, P::Down),
    /// A datagram: no order, others may be lost, duplicates are not excluded.
    Datagram(P::Down),
    /// Something happened to a lane, apart from its frames.
    Lane(P::Lane, LaneEvent),
    /// The whole link ended in order; `None` when the transport has no close status. Nothing follows.
    Closed(Option<Close>),
    /// The whole link failed, opening or after. Nothing follows.
    Failed(ProviderError),
    /// The machine's [`deadline`](Machine::deadline) passed.
    Tick,
}

/// The caps of one session. Counts are frames; byte caps use [`Protocol::size`].
/// Outside rig-core one is made by changing the default:
///
/// ```
/// use rig_core::session::Limits;
///
/// let mut limits = Limits::default();
/// limits.stuck = None;
/// assert_eq!(limits.budget, 64);
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Unsent reliable frames, whole session. Over it, `send` fails with [`LinkError::Full`].
    pub reliable_frames: usize,
    /// The same cap in bytes of unsent reliable frames.
    pub reliable_bytes: usize,
    /// Unsent expirable frames, per lane. Over it, the lane's oldest expirable frame is dropped.
    pub expirable_frames: usize,
    /// The same cap in bytes, per lane. A frame larger than it is dropped at once.
    pub expirable_bytes: usize,
    /// Datagrams queued between a step and the next hand-over. Over it, the oldest is dropped.
    pub datagrams: usize,
    /// Events not taken at which the session stops reading its link. The
    /// owner takes events between turns: a turn that waits at this cap is
    /// not woken by taking one.
    pub events: usize,
    /// How long a lane that holds reliable frames may go without the edge
    /// taking a frame from it, counted from when the lane first held such a
    /// frame or last had one taken, whichever is later. Past it the session
    /// fails with [`LinkError::Stuck`]. No other lane, no datagram and no
    /// readiness refreshes it, and it runs while the link is still opening.
    /// The same length bounds a close, from when the close is first driven,
    /// as [`LinkError::CloseTimedOut`]; during a close only that bound
    /// applies. `None`: neither bound; say so on purpose. It is checked
    /// when the session is polled, and says nothing about a peer that is
    /// merely silent.
    pub stuck: Option<Duration>,
    /// Lane frames handed to the edge in one poll. When it is spent and
    /// frames remain, the session wakes itself and returns. Datagrams and
    /// lane ends are not counted: [`Self::datagrams`] and the lanes in use
    /// bound them. The same number, counted on its own, bounds the inputs
    /// one poll reads from the link: at most one of them is stepped, and
    /// one the lane table drops counts like any other. When the reads are
    /// spent on dropped inputs, the session wakes itself and returns
    /// pending. 0 is taken as 1.
    pub budget: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            reliable_frames: 1024,
            reliable_bytes: 4 << 20,
            expirable_frames: 256,
            expirable_bytes: 1 << 20,
            datagrams: 256,
            events: 1024,
            stuck: Some(Duration::from_secs(10)),
            budget: 64,
        }
    }
}

/// What the session did so far. "Taken" is counted once the edge accepted
/// the hand-over, and means committed to the edge. Nothing here says
/// "delivered", and an abort is not counted. Byte counts are
/// [`Protocol::size`], not bytes on the wire.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkStats {
    /// Lane frames the edge took.
    pub taken: u64,
    /// How many of them were expirable.
    pub taken_expirable: u64,
    /// Datagrams the edge took.
    pub datagrams_taken: u64,
    /// Expirable frames the session dropped before hand-over because the
    /// clock passed their `until`.
    pub expired: u64,
    /// Expirable frames and datagrams the session dropped to make room.
    pub evicted: u64,
    /// Frames the session dropped by `clear`, `reset`, a peer's stop, or close.
    pub cleared: u64,
    /// Datagrams the edge refused.
    pub refused: u64,
    /// Bytes of everything counted in the four fields above, by
    /// [`Protocol::size`]. It stops at `u64::MAX`.
    pub dropped_bytes: u64,
    /// Reliable frames queued now, all lanes.
    pub pending_reliable: usize,
    /// Expirable frames queued now, all lanes.
    pub pending_expirable: usize,
    /// How long the oldest queued reliable frame had been queued at the last
    /// turn or command. It is not read from a clock when asked for, and it
    /// is not the no-progress time [`Limits::stuck`] bounds.
    pub oldest_wait: Option<Duration>,
    /// Lanes the session holds state for. Returns to its floor when lanes end.
    pub lanes: usize,
}

/// What a step writes: its events for the owner, in order, and what it
/// sends, per lane.
pub struct Tx<P: Protocol, E> {
    pub(crate) events: VecDeque<E>,
    lanes: Lanes<P>,
    datagrams: VecDeque<P::Up>,
    close: Closing,
}

impl<P: Protocol, E> Default for Tx<P, E> {
    fn default() -> Self {
        Self {
            events: VecDeque::new(),
            lanes: Lanes::default(),
            datagrams: VecDeque::new(),
            close: Closing::No,
        }
    }
}

impl<P: Protocol, E> Tx<P, E> {
    /// Tell the owner.
    pub fn emit(&mut self, event: E) -> Result<(), ProviderError> {
        self.events.push_back(event);
        Ok(())
    }

    /// The oldest event not taken yet.
    pub fn take(&mut self) -> Option<E> {
        self.events.pop_front()
    }

    /// Send `frame` on `lane`, after everything already queued on that lane.
    /// Never dropped. Opens the lane on first use: its sending half, and
    /// the receiving half of a two-way lane.
    ///
    /// A frame that refers to earlier frames goes on their lane. Two lanes
    /// have no order between them on any edge, so a "commit" sent on another
    /// lane than the audio it commits can pass that audio.
    ///
    /// A lane's name is used once. The session forgets a lane when neither
    /// half of it is open, and cannot refuse a later send under the same
    /// name: it would open a second lane of that name. It forgets the lane
    /// before the step that is given the event ending its last half, so a
    /// send under that name in that same step already opens the second
    /// lane. A protocol with lanes made at run time numbers them, and both
    /// ends agree who names which: a two-way lane that both sides open
    /// under one name at once is held as one lane, and the peer's `Opened`
    /// for it is not stepped. On a folded link only the main lane can be
    /// ended, so a protocol for one names a fixed set of lanes.
    ///
    /// # Errors
    ///
    /// [`LinkError::WrongWay`] (a lane only the peer sends on),
    /// [`LinkError::Ended`] with the cause (the session holds the lane and
    /// its sending half is finished, reset, or stopped by the peer),
    /// [`LinkError::Full`] (the reliable limit is spent). Nothing is queued
    /// and no lane is opened on an error: every check comes before the
    /// lane's entry is made. One passed on with `?` ends the session; one
    /// the machine handles does not.
    pub fn send(&mut self, lane: P::Lane, frame: P::Up) -> Result<(), ProviderError> {
        self.lanes.send(lane, frame, None)
    }

    /// As [`Self::send`], but the frame is dropped, and counted, if the edge
    /// has not taken it by `until` (time since the session began), or when
    /// its lane is over its expirable limit (oldest first). Order within the
    /// lane is kept among the frames that survive, reliable and expirable
    /// alike. The frame is dropped once the clock reads `until` or later,
    /// and the clock is read afresh at each hand-over, while the link is
    /// still opening too. Expiry is checked up to the hand-over only: a
    /// frame the edge took is never recalled. An expirable frame larger
    /// than [`Limits::expirable_bytes`] is dropped and counted at once: the
    /// call is still `Ok` and has still opened the lane. A frame the peer
    /// cannot do without is sent with `send`.
    pub fn send_until(
        &mut self,
        lane: P::Lane,
        frame: P::Up,
        until: Duration,
    ) -> Result<(), ProviderError> {
        self.lanes.send(lane, frame, Some(until))
    }

    /// Drop the expirable frames queued on `lane` that the edge has not
    /// taken. Reliable frames stay, in order, and the lane stays open.
    /// Returns how many were dropped.
    pub fn clear(&mut self, lane: P::Lane) -> usize {
        self.lanes.clear(lane)
    }

    /// Finish the sending half of `lane` after its queued frames: orderly.
    /// The end is handed to the edge once the lane's queue is empty, and a
    /// second finish before that changes nothing. After it a second finish
    /// is [`LinkError::NotOpen`], as any second end is. Which of the two a
    /// repeated finish gets depends on when the edge took the lane's
    /// frames: finish a lane once, or ignore the result of a repeat. On a
    /// lane the peer stopped, this and [`Self::reset`] let the lane go and
    /// hand nothing to the edge. A folded link can finish only its main lane: another
    /// lane's end fails the session with [`LinkError::Unsupported`] at the
    /// next hand-over.
    ///
    /// # Errors
    ///
    /// [`LinkError::WrongWay`] (a lane only the peer sends on),
    /// [`LinkError::NotOpen`] (the sending half is not open: this side
    /// never sent on the lane and the peer did not open it, or the half is
    /// already over). Nothing changes on an error.
    pub fn finish(&mut self, lane: P::Lane) -> Result<(), ProviderError> {
        self.lanes.end(lane, End::Finish)
    }

    /// Abort the sending half of `lane` now: its queued frames are dropped,
    /// reliable ones too, and the peer sees `Reset(code)`. It may follow a
    /// finish whose end has not left. A folded link has no reset, of the
    /// main lane either: the session fails with [`LinkError::Unsupported`]
    /// at the next hand-over, and its socket is dropped.
    ///
    /// # Errors
    ///
    /// As [`Self::finish`].
    pub fn reset(&mut self, lane: P::Lane, code: u64) -> Result<(), ProviderError> {
        self.lanes.end(lane, End::Reset(code))
    }

    /// Ask the peer to stop sending on `lane`, and end its receiving half.
    /// From this call the machine gets no more frames of the lane and no
    /// `Finished` or `Reset` for it, whatever the edge still delivers: the
    /// stop is the end of its incoming side, and no event is made up to say
    /// so. This side's own sending on the lane goes on, and a peer's
    /// `Stopped` for it still comes. A folded link cannot stop a lane: the
    /// session fails with [`LinkError::Unsupported`] at the next hand-over.
    ///
    /// # Errors
    ///
    /// [`LinkError::WrongWay`] (a lane only this side sends on),
    /// [`LinkError::NotOpen`] (the receiving half is not open: the peer's
    /// `Opened` has not come and this side did not open the lane, or the
    /// half is already over). Nothing changes on an error.
    pub fn stop(&mut self, lane: P::Lane, code: u64) -> Result<(), ProviderError> {
        self.lanes.end(lane, End::Stop(code))
    }

    /// End the whole link in order: queued reliable frames go, expirable
    /// ones are dropped, every lane is finished, then the link is closed
    /// with `close`. From this step on the link is not read: the machine
    /// is stepped with no more of its frames or lane events, and what the
    /// peer still sends is the edge's to discard while its shutdown
    /// settles. The turn that settles it is `Break`. The first call decides
    /// the status: a later call changes nothing. The close is driven at
    /// each hand-over of a turn, under the rules of [`Session`]'s ending
    /// table: from the one after this step when it has one, from the next
    /// turn's for a command's step. A session that ended before it settled
    /// leaves it to [`Session::close`].
    ///
    /// Two things follow from not reading. A peer's `Stopped` cannot clear
    /// a lane that is blocked and a peer's `Closed` or `Reset` is not seen,
    /// so the close ends only by settling, by an error of the edge, or as
    /// [`LinkError::CloseTimedOut`]. And the machine is never stepped with
    /// [`Input::Closed`] for a close it began.
    pub fn close(&mut self, close: Option<Close>) {
        self.close.ask(close);
    }

    /// Whether anything waits for the edge.
    fn pending(&self) -> bool {
        self.lanes.waits() || !self.datagrams.is_empty() || self.close.asked()
    }
}

impl<P: Protocol<Mode = Datagrams>, E> Tx<P, E> {
    /// Send `frame` with no order and no retransmission. It never waits. It
    /// may be dropped by the session (queue full), refused by the edge (no
    /// room, too large), or lost after the edge took it. The first two are
    /// counted; the third cannot be. None of the three fails the session;
    /// an edge that returns an error instead of a refusal does.
    ///
    /// Only a protocol in the [`Datagrams`] mode has the call:
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use rig_core::link::{Datagrams, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Turn, Tx};
    /// struct Wire;
    /// impl Protocol for Wire {
    ///     type Dial = ();
    ///     type Up = ();
    ///     type Down = ();
    ///     type Lane = Sole;
    ///     type Mode = Datagrams;
    /// }
    /// struct Talk;
    /// impl Machine for Talk {
    ///     type Link = Wire;
    ///     type Command = ();
    ///     type Event = ();
    ///     fn step(&mut self, _now: Duration, _input: Input<(), Wire>, out: &mut Tx<Wire, ()>) -> Turn {
    ///         out.datagram(());
    ///         Ok(std::ops::ControlFlow::Continue(()))
    ///     }
    /// }
    /// ```
    ///
    /// ```compile_fail,E0599
    /// # use std::time::Duration;
    /// # use rig_core::link::{Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Turn, Tx};
    /// struct Wire;
    /// impl Protocol for Wire {
    ///     type Dial = ();
    ///     type Up = ();
    ///     type Down = ();
    ///     type Lane = Sole;
    ///     type Mode = Ordered;
    /// }
    /// struct Talk;
    /// impl Machine for Talk {
    ///     type Link = Wire;
    ///     type Command = ();
    ///     type Event = ();
    ///     fn step(&mut self, _now: Duration, _input: Input<(), Wire>, out: &mut Tx<Wire, ()>) -> Turn {
    ///         out.datagram(());
    ///         Ok(std::ops::ControlFlow::Continue(()))
    ///     }
    /// }
    /// ```
    pub fn datagram(&mut self, frame: P::Up) {
        self.datagrams.push_back(frame);
        while self.datagrams.len() > self.lanes.limits.datagrams {
            let Some(oldest) = self.datagrams.pop_front() else {
                break;
            };
            self.lanes.evicted(P::size(&oldest));
        }
    }
}

/// The state of one session, stepped with or without a link. A machine and
/// its session do no I/O, read no clock and take no lock, so the same
/// inputs at the same times give the same outputs. What a machine has to
/// say for a log it emits or keeps, and its owner logs it; what it needs
/// that is random is seeded before its first step.
pub trait Machine {
    /// The wire this machine speaks.
    type Link: Protocol;
    /// What the owner asks of the session.
    type Command;
    /// What it tells the owner.
    type Event;

    /// Take one input at `now`, the time since the session began. No I/O, no
    /// clock, no lock. Nothing is read after `Break` or an error.
    fn step(
        &mut self,
        now: Duration,
        input: Input<Self::Command, Self::Link>,
        out: &mut Tx<Self::Link, Self::Event>,
    ) -> Turn;

    /// When the machine wants an [`Input::Tick`] if no other input comes
    /// first, as time since the session began. It gets one tick until it moves.
    fn deadline(&self) -> Option<Duration> {
        None
    }
}

/// Where a session reads the time, as time since the session began. A
/// test's clock moves only when the test moves it.
pub trait Clock {
    /// The time since the session began.
    fn now(&self) -> Duration;

    /// A timer that completes once [`Self::now`] reaches `at`.
    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static;
}

/// The wall clock, counted from this instant.
impl Clock for web_time::Instant {
    fn now(&self) -> Duration {
        self.elapsed()
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        crate::wasm_compat::sleep(at.saturating_sub(self.now()))
    }
}

/// One session: a machine, the link it reads and writes, and the frames it
/// has not handed to the edge yet. It is the only place a frame is read or
/// sent, or a timer armed.
///
/// How a session ends is one table, kept by the session's private core, and the
/// crate's `CONTRACT.md` has it in full. A session is over after a turn or
/// a command that returned `Break` or an error, and after a step given the
/// link's `Closed` or `Failed`: every later turn is `Break`, a later
/// command is not stepped, and neither hands anything over or checks a
/// bound. Its link is in one of these states:
///
/// | Link | How it got there | A later [`close`](Self::close) |
/// |---|---|---|
/// | opening, open | the dial; the link's `Opened` | drives the close: `Ok` once it settled |
/// | close begun | [`Tx::close`], or `close` itself | the same close, under the bound that began at its first hand-over |
/// | ended by the peer | the link's `Closed` was stepped and that step returned `Ok`; the link is kept | drives the close: `Ok` once it settled |
/// | settled in order | the close's shutdown settled; that turn was `Break` | `Ok` |
/// | never opened | the dial failed, or the link was let go of while opening | `Ok` with nothing owed; [`LinkError::Unsupported`] with a reliable frame queued or a close status asked for |
/// | dropped | opened, or given open ([`from_opened`](Self::from_opened)), then: a read error, an error of the edge, a failed step, [`LinkError::Stuck`], [`LinkError::CloseTimedOut`], a status the link refused, [`abort`](Self::abort) | [`LinkError::Unsupported`] |
///
/// A hand-over is what a turn does before it reads and again after a step
/// that returned `Ok` on an input other than `Closed` or `Failed`, and what
/// every poll of `close` does. In this order: the close's bound (it begins
/// at the first hand-over with a close asked for, and once
/// [`Limits::stuck`] has passed since, the result is
/// [`LinkError::CloseTimedOut`] and nothing more is handed over or shut
/// down); expiry and the stuck bound; frames, lane ends and a flush; then,
/// with a close asked for, nothing left queued and that flush returned,
/// the edge's shutdown with the status. The close's bound is asked again
/// with the time of each of those steps: before each frame, lane end and
/// datagram, before the flush and before the shutdown. A command hands
/// nothing over.
pub struct Session<M: Machine> {
    pub(crate) machine: M,
    pub(crate) tx: Tx<M::Link, M::Event>,
    phase: Phase<Real<M>>,
    /// Made when the link is pending under a deadline: one that moved later costs no new timer.
    timer: Timer<Real<M>>,
    ticks: Ticks,
}

/// The handles of a real session: what a transport opens, and a clock's timer.
struct Real<M>(PhantomData<fn(M)>);

impl<M: Machine> Edge for Real<M> {
    type Dial = Opening<DownOf<M>, UpOf<M>, LaneOf<M>, ModeOf<M>>;
    type Plain = Frames<DownOf<M>, UpOf<M>, LaneOf<M>>;
    type Full = Boxed<DownOf<M>, UpOf<M>, LaneOf<M>>;
    type Sleep = WasmBoxedFuture<'static, ()>;

    fn accepted(dial: &Self::Dial) -> bool {
        dial.accepted
    }
}

/// What a drive of the core came to.
enum Done {
    Turn(Poll<Turn>),
    Closed(Poll<Result<Settled, ProviderError>>),
}

impl<M: Machine> Session<M> {
    /// Over the link `opening` opens. Nothing is sent until the first turn.
    /// Time runs from the first turn, while the link is still opening too.
    pub fn new(machine: M, opening: Opening<DownOf<M>, UpOf<M>, LaneOf<M>, ModeOf<M>>) -> Self {
        Self {
            machine,
            tx: Tx::default(),
            phase: Phase::Running(Wire::Opening(opening)),
            timer: None,
            ticks: Ticks::default(),
        }
    }

    /// Over a link that is already open: an accepted socket, an accepted
    /// stream, a memory link.
    ///
    /// A machine whose protocol needs datagrams takes only a link that has them:
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use rig_core::driver::Opened;
    /// # use rig_core::link::{Datagrams, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Session, Turn, Tx};
    /// # struct Wire;
    /// # impl Protocol for Wire {
    /// #     type Dial = (); type Up = (); type Down = (); type Lane = Sole; type Mode = Ordered;
    /// # }
    /// # struct Talk;
    /// # impl Machine for Talk {
    /// #     type Link = Wire; type Command = (); type Event = ();
    /// #     fn step(&mut self, _: Duration, _: Input<(), Wire>, _: &mut Tx<Wire, ()>) -> Turn {
    /// #         Ok(std::ops::ControlFlow::Continue(()))
    /// #     }
    /// # }
    /// let ordered: Opened<(), (), Sole> =
    ///     Opened::duplex(futures::sink::drain().sink_map_err(|never| match never {}), futures::stream::pending());
    /// # use futures::SinkExt;
    /// let _ = Session::from_opened(Talk, ordered);
    /// ```
    ///
    /// ```compile_fail,E0308
    /// # use std::time::Duration;
    /// # use rig_core::driver::Opened;
    /// # use rig_core::link::{Datagrams, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Session, Turn, Tx};
    /// # struct Wire;
    /// # impl Protocol for Wire {
    /// #     type Dial = (); type Up = (); type Down = (); type Lane = Sole; type Mode = Datagrams;
    /// # }
    /// # struct Talk;
    /// # impl Machine for Talk {
    /// #     type Link = Wire; type Command = (); type Event = ();
    /// #     fn step(&mut self, _: Duration, _: Input<(), Wire>, _: &mut Tx<Wire, ()>) -> Turn {
    /// #         Ok(std::ops::ControlFlow::Continue(()))
    /// #     }
    /// # }
    /// let ordered: Opened<(), (), Sole> =
    ///     Opened::duplex(futures::sink::drain().sink_map_err(|never| match never {}), futures::stream::pending());
    /// # use futures::SinkExt;
    /// let _ = Session::from_opened(Talk, ordered);
    /// ```
    pub fn from_opened(
        machine: M,
        opened: Opened<DownOf<M>, UpOf<M>, LaneOf<M>, ModeOf<M>>,
    ) -> Self {
        Self::new(machine, Opening::ready(opened))
    }

    /// Over the link `edge` opens for `dial`. The edge must serve the
    /// machine's protocol, in its mode:
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use futures::SinkExt;
    /// # use rig_core::driver::{Exchange, Opened, Opening, Transport};
    /// # use rig_core::link::{Lane, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Session, Turn, Tx};
    /// # use rig_core::wasm_compat::WasmCompatSend;
    /// /// A socket: it serves every protocol that needs no datagrams.
    /// #[derive(Clone)]
    /// struct Socket;
    /// impl<P: Protocol<Mode = Ordered>> Transport<P> for Socket {
    ///     fn send(&self, _dial: P::Dial, _exchange: Exchange) -> Opening<P::Down, P::Up, P::Lane> {
    ///         let up = futures::sink::drain().sink_map_err(|never| match never {});
    ///         Opening::ready(Opened::duplex(up, futures::stream::pending()))
    ///     }
    /// }
    /// # struct Wire;
    /// # impl Protocol for Wire {
    /// #     type Dial = (); type Up = (); type Down = (); type Lane = Sole; type Mode = Ordered;
    /// # }
    /// # struct Talk;
    /// # impl Machine for Talk {
    /// #     type Link = Wire; type Command = (); type Event = ();
    /// #     fn step(&mut self, _: Duration, _: Input<(), Wire>, _: &mut Tx<Wire, ()>) -> Turn {
    /// #         Ok(std::ops::ControlFlow::Continue(()))
    /// #     }
    /// # }
    /// let _ = Session::open(Talk, &Socket, ());
    /// ```
    ///
    /// ```compile_fail,E0277
    /// # use std::time::Duration;
    /// # use futures::SinkExt;
    /// # use rig_core::driver::{Exchange, Opened, Opening, Transport};
    /// # use rig_core::link::{Datagrams, Lane, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Session, Turn, Tx};
    /// #[derive(Clone)]
    /// struct Socket;
    /// impl<P: Protocol<Mode = Ordered>> Transport<P> for Socket {
    ///     fn send(&self, _dial: P::Dial, _exchange: Exchange) -> Opening<P::Down, P::Up, P::Lane> {
    ///         let up = futures::sink::drain().sink_map_err(|never| match never {});
    ///         Opening::ready(Opened::duplex(up, futures::stream::pending()))
    ///     }
    /// }
    /// # struct Wire;
    /// # impl Protocol for Wire {
    /// #     type Dial = (); type Up = (); type Down = (); type Lane = Sole; type Mode = Datagrams;
    /// # }
    /// # struct Talk;
    /// # impl Machine for Talk {
    /// #     type Link = Wire; type Command = (); type Event = ();
    /// #     fn step(&mut self, _: Duration, _: Input<(), Wire>, _: &mut Tx<Wire, ()>) -> Turn {
    /// #         Ok(std::ops::ControlFlow::Continue(()))
    /// #     }
    /// # }
    /// let _ = Session::open(Talk, &Socket, ());
    /// ```
    pub fn open<T: Transport<M::Link>>(machine: M, edge: &T, dial: DialOf<M>) -> Self {
        Self::new(machine, edge.send(dial, Exchange::duplex()))
    }

    /// Replace the default limits. Before the first turn.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.tx.lanes.limits = limits;
        self
    }

    /// The session's state, lent to its core for one decision.
    fn core(&mut self) -> Core<'_, M, Real<M>> {
        Core {
            machine: &mut self.machine,
            tx: &mut self.tx,
            phase: &mut self.phase,
            timer: &mut self.timer,
            ticks: &mut self.ticks,
        }
    }

    /// Perform what the core says until it has a result. Every act is one
    /// call of the edge, of the clock's timer or of the waker, answered at
    /// once; the clock is read before each decision.
    fn drive(
        &mut self,
        cx: &mut Context<'_>,
        clock: &impl Clock,
        mut resume: Resume<M, Real<M>>,
    ) -> Done {
        loop {
            let now = At::of(clock.now());
            resume = match self.core().advance(now, resume) {
                Act::Return(turn) => return Done::Turn(turn),
                Act::Closed(closed) => return Done::Closed(closed),
                Act::Dial(mut dial, then) => {
                    let dialed = match Pin::new(&mut dial).poll(cx) {
                        Poll::Pending => Dialed::Pending(dial),
                        Poll::Ready(Err(error)) => Dialed::Failed(error),
                        Poll::Ready(Ok(Opened { frames, meta, .. })) => {
                            let open = match frames {
                                Frames::Link(link) => Open::Full(link),
                                plain @ (Frames::Once(_) | Frames::Stream(_)) => Open::Plain(plain),
                            };
                            Dialed::Opened(open, meta)
                        }
                    };
                    Resume::Dialed(then, dialed)
                }
                Act::Read(Reader::Plain(frames), then) => Resume::Read(then, frames.poll_recv(cx)),
                Act::Read(Reader::Full(link), then) => {
                    Resume::Read(then, link.link().poll_recv(cx))
                }
                Act::Ready(link, lane, then) => {
                    Resume::Ready(then, link.link().poll_ready(cx, lane))
                }
                Act::Send(link, lane, frame, then) => {
                    Resume::Sent(then, link.link().start_send(lane, frame.taken()))
                }
                Act::Datagram(link, frame, then) => Resume::Posted(then, link.datagram(frame)),
                Act::End(link, lane, how, then) => Resume::Ended(then, link.link().end(lane, how)),
                Act::Flush(link, then) => Resume::Flushed(then, link.link().poll_flush(cx)),
                Act::Shut(link, status, then) => {
                    Resume::Shut(then, link.link().poll_close(cx, status))
                }
                Act::Arm(at, then) => {
                    let sleep: WasmBoxedFuture<'static, ()> = Box::pin(clock.wait_until(at.get()));
                    Resume::Armed(then, sleep)
                }
                Act::Sleep(sleep, then) => Resume::Slept(then, sleep.as_mut().poll(cx)),
                Act::Now(then) => Resume::Now(then),
                Act::Wake(then) => {
                    cx.waker().wake_by_ref();
                    Resume::Woken(then)
                }
            };
        }
    }

    /// Run one turn: drop what expired, hand the edge the frames it can
    /// take, flush, then step the machine with one input, the link's next,
    /// or with [`Input::Tick`] when the link is pending and the timer `clock`
    /// set for the machine's deadline fired. One poll steps the machine at
    /// most once and hands over at most [`Limits::budget`] lane frames,
    /// before and after the step together. An input in hand comes before a
    /// due tick, but the tick follows a frame that leaves a deadline already
    /// past where it was. `Break`, the step's error, a stuck send and the
    /// link's end or failure each end the session: every later turn is
    /// `Break`, hands nothing over and checks no bound. After a step that
    /// returned `Ok` on any other input, `Break` too, the turn hands over
    /// what the step queued, inside this poll's budget, as the ending table
    /// of [`Session`] says: a close the step asked for is under its bound
    /// from there, and the turn in which it settles is `Break`. A step
    /// given the link's end or failure hands nothing over. What an ended
    /// session still holds is sent by [`Self::close`] where the link is
    /// kept, and abandoned with the link otherwise. An error, of a step, of
    /// the edge or of a read, drops the link at once; otherwise
    /// [`Self::abort`] does, after the last events. While [`Limits::events`] events wait,
    /// the link is not read, and taking one does not wake a pending turn:
    /// the owner takes events between turns. Nor is it read once a step
    /// called [`Tx::close`]. A frame or a lane event that
    /// its lane's state does not let through (a lane that is not open, a
    /// half that is over) is dropped, and the next input is read in the
    /// same poll, up to [`Limits::budget`] inputs read in one poll: after
    /// that many, all dropped, the turn wakes itself and is pending.
    pub fn poll_turn(&mut self, cx: &mut Context<'_>, clock: &impl Clock) -> Poll<Turn> {
        match self.drive(cx, clock, Resume::Turn) {
            Done::Turn(turn) => turn,
            // The turn in which the link ends is `Break`.
            Done::Closed(ended) => ended.map_ok(|_settled| ControlFlow::Break(())),
        }
    }

    /// [`Self::poll_turn`] as a future. Dropping it loses nothing.
    pub fn turn(&mut self, clock: &impl Clock) -> impl Future<Output = Turn> {
        std::future::poll_fn(move |cx| self.poll_turn(cx, clock))
    }

    /// Step the machine with `command` now. It never waits on a send: what
    /// the step queued leaves at the next turn. A command stepped before
    /// the link opened queues like any other: its frames can expire, and a
    /// reliable one can fail the session as stuck, before the dial completes.
    /// A command hands nothing over, so one whose step ends the session has
    /// no next turn: what that step queued is sent by [`Self::close`], or
    /// abandoned with the link. A step that fails drops the link. On a
    /// session that ended the machine is not stepped, and the result is `Break`.
    pub fn command(&mut self, now: Duration, command: M::Command) -> Turn {
        self.core().command(At::of(now), command)
    }

    /// Abort: nothing more is read or sent. Dropping the session does the
    /// same. A link that had opened, or was given open, is dropped
    /// unsettled, and a later [`Self::close`] says so; one that is already
    /// gone stays as it ended.
    pub fn abort(&mut self) {
        self.core().abort();
    }

    /// The oldest event the machine emitted that was not taken yet.
    pub fn event(&mut self) -> Option<M::Event> {
        self.tx.take()
    }

    /// What the session did so far, and what it holds.
    pub fn stats(&self) -> LinkStats {
        let lanes = &self.tx.lanes;
        LinkStats {
            pending_reliable: lanes.reliable,
            pending_expirable: lanes.expirable(),
            oldest_wait: lanes.oldest().map(|at| lanes.now.since(at)),
            lanes: lanes.count(),
            ..lanes.stats
        }
    }

    /// Frames queued on `lane` that the edge has not taken.
    pub fn pending(&self, lane: LaneOf<M>) -> usize {
        self.tx.lanes.queued(lane)
    }

    /// The machine, to read.
    pub fn machine(&self) -> &M {
        &self.machine
    }

    /// End in order and give the machine back. Success means: every queued
    /// reliable frame was taken and flushed, every lane finished, and the
    /// edge's orderly shutdown settled. It does not mean the peer's
    /// application read anything. A link that is still opening is waited
    /// for first, and the machine is not stepped with its opening. Bounded
    /// by [`Limits::stuck`] on `clock`, from the first poll, or from the
    /// hand-over that began a close the machine had asked for: past it the
    /// link is dropped and the result is [`LinkError::CloseTimedOut`]. The
    /// bound is checked first in every poll: a shutdown that would settle
    /// after it is not accepted. Dropping the future drops the link too.
    ///
    /// On a session that ended it closes the link the session kept, with
    /// what it still holds and the status the machine asked for. The one
    /// other success is a link that never opened with nothing owed. A link
    /// that never opened with a reliable frame queued or a close status
    /// asked for, and a link that opened and was dropped without settling
    /// (an error, an [`abort`](Self::abort)), fail with
    /// [`LinkError::Unsupported`]. A plain reply has no shutdown: its close
    /// settles at once, and a status asked for it is
    /// [`LinkError::Unsupported`]. The table on [`Session`] has every case.
    ///
    /// A drop, an [`abort`](Self::abort) and a failed step start no new
    /// orderly end. What a `finish` had already handed to the edge stays
    /// sent: the peer may have read that lane as finished. A close that
    /// timed out, failed or was dropped part-way cannot take back what the
    /// edge already sent: the peer may hold a close status or a finished
    /// lane and read the end as orderly.
    ///
    /// A closed session is gone:
    ///
    /// ```compile_fail,E0382
    /// # use std::time::Duration;
    /// # use rig_core::driver::Opening;
    /// # use rig_core::link::{Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, Session, Turn, Tx};
    /// struct Wire;
    /// impl Protocol for Wire {
    ///     type Dial = ();
    ///     type Up = ();
    ///     type Down = ();
    ///     type Lane = Sole;
    ///     type Mode = Ordered;
    /// }
    /// struct Talk;
    /// impl Machine for Talk {
    ///     type Link = Wire;
    ///     type Command = ();
    ///     type Event = ();
    ///     fn step(&mut self, _now: Duration, _input: Input<(), Wire>, out: &mut Tx<Wire, ()>) -> Turn {
    ///         let _ = out;
    ///         Ok(std::ops::ControlFlow::Continue(()))
    ///     }
    /// }
    /// let clock = web_time::Instant::now();
    /// let mut session = Session::new(Talk, Opening::failed(rig_core::ProviderError::Truncated));
    /// let closing = session.close(&clock);
    /// let _ = session.command(Duration::ZERO, ());
    /// ```
    pub async fn close(mut self, clock: &impl Clock) -> Result<M, ProviderError> {
        let settled = std::future::poll_fn(|cx| match self.drive(cx, clock, Resume::Close) {
            Done::Closed(closed) => closed,
            // A close's poll is given a close's answer: the core returns a turn's
            // result only to a turn. `Why` is a value, so the act's type does not say it.
            Done::Turn(_) => {
                self.abort();
                Poll::Ready(Err(LinkError::unsupported(
                    "a close that was answered as a turn",
                )
                .into()))
            }
        })
        .await?;
        Ok(self.give(settled))
    }

    /// The machine of a session whose link ended in order.
    fn give(self, _settled: Settled) -> M {
        self.machine
    }

    /// Abort and give the machine back.
    pub fn into_machine(self) -> M {
        self.machine
    }
}

#[cfg(test)]
impl<P: Protocol> Lanes<P> {
    /// The frames of a hand-over as one call on a link, for the lane
    /// table's own test: the steps the core asks its driver for, in its
    /// order. The clock is read at each admission.
    fn hand_frames(
        &mut self,
        mut link: Pin<&mut dyn Link<P::Down, P::Up, P::Lane>>,
        cx: &mut Context<'_>,
        clock: &impl Clock,
        budget: &mut usize,
    ) -> Result<(), ProviderError> {
        let mut scan = Scan::START;
        while *budget > 0 {
            let Some((lane, next)) = self.offer(scan) else {
                break;
            };
            scan = next;
            if link.as_mut().poll_ready(cx, lane)?.is_pending() {
                continue;
            }
            if let Taken::Frame(frame, receipt) = self.take(lane, At::of(clock.now())) {
                link.as_mut().start_send(lane, frame.taken())?;
                self.sent(receipt);
                *budget = budget.saturating_sub(1);
            }
            scan = Scan::START;
        }
        // No readiness was polled for what the spent budget left queued.
        if *budget == 0 && self.holds() {
            cx.waker().wake_by_ref();
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
