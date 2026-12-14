//! Sessions: the one shape every model call runs on. A [`Machine`] is the
//! state of a session: stepped with one [`Input`] and the time, it writes
//! its events into a [`Tx`], and does no I/O, reads no clock and takes no
//! lock. A [`LinkSession`] is the only I/O: it polls the link a transport opens
//! and a [`Clock`]'s timer, and steps the machine with what came. A plain
//! HTTP call is the session whose request went with the dial: its
//! machine takes no command and sends no frame. The rules that span calls
//! (loss, order, the lane lifecycle, close and drop, the turn) follow the
//! example: they are the crate's `CONTRACT.md`, kept in that one file.
//!
//! `LinkSession<M>` is the low-level wire session for one link driven by a
//! [`Machine`], unrelated to `rig_memory::Session` or [`crate::conversation::Conversation`].
//!
//! ```
//! use rig_core::session::Tx;
//!
//! let mut out = Tx::<rig_core::link::Downlink<()>, &str>::default();
//! assert!(out.emit("first").is_ok());
//! assert_eq!(out.take(), Some("first"));
//! ```
//!
#![doc = include_str!("../CONTRACT.md")]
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
use crate::link::{Boxed, Close, Datagrams, End, Lane, LaneEvent, Protocol, Recv};

mod close;
mod core;
mod lanes;
mod units;
use self::close::{Closing, Settled};
use self::core::{Act, Core, Dialed, Edge, Open, Phase, Reader, Resume, Stage, Ticks, Timer, Wire};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use lanes::Lanes;
use units::At;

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
    /// The link opened, with what its edge learned. The first input that
    /// comes from the link: a command can be stepped before it.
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
    /// The machine's [`deadline`](Machine::deadline) came.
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
    /// At 0 every expirable frame is dropped at once.
    pub expirable_frames: usize,
    /// The same cap in bytes, per lane. A frame larger than it is dropped at once.
    pub expirable_bytes: usize,
    /// Datagrams queued between a step and the next hand-over. Over it, the oldest is dropped.
    pub datagrams: usize,
    /// The lane limit. The session is at it while the lanes it holds, the
    /// main lane among them, and the lane ends not handed to the edge yet
    /// are together this many or more. Lanes are counted as
    /// [`LinkStats::lanes`] counts them: one with nothing queued is one.
    /// At it, a `send` or `send_until` that would open a lane fails with
    /// [`LinkError::Full`], and a peer's `Opened` is dropped: the machine is
    /// stepped with nothing of that lane. A reset or a stop counts until it
    /// is handed to the edge, so a lane opened and ended in one step still
    /// counts until the edge has its end. 0 is taken as 1: the main lane is
    /// always held.
    /// The edge is not told of a dropped `Opened`, and no reset or stop is
    /// sent for it: the limit bounds what the session holds, and an edge
    /// bounds the streams it accepts by its transport's own limit.
    pub lanes: usize,
    /// Events not taken at which the session stops reading its link: at 0
    /// it never reads. The owner takes events between turns: a turn that
    /// waits at this cap is not woken by taking one.
    pub events: usize,
    /// How long a lane that holds reliable frames may go without the edge
    /// taking a frame from it, counted from when the lane came to hold such
    /// a frame, having held none, or last had a frame taken, whichever is
    /// later. At it the session fails with [`LinkError::Stuck`]. No other lane,
    /// no datagram and no readiness refreshes it, and it runs while the link is still opening.
    /// The same length bounds a close, from when the close is first driven,
    /// as [`LinkError::CloseTimedOut`]; during a close only that bound
    /// applies. `None`: neither bound; say so on purpose. It is checked
    /// when the session is polled, and says nothing about a peer that is
    /// merely silent.
    pub stuck: Option<Duration>,
    /// Lane frames handed to the edge in one poll. When it is spent and
    /// frames remain, the session wakes itself, and the rest of the poll
    /// hands over no more of them. Datagrams and lane ends are not counted:
    /// [`Self::datagrams`] and [`Self::lanes`] bound them. The same number,
    /// counted on its own, bounds the inputs one poll reads from the link:
    /// at most one of them is stepped, and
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
            lanes: 64,
            events: 1024,
            stuck: Some(Duration::from_secs(10)),
            budget: 64,
        }
    }
}

/// What the session did so far. "Taken" is counted once the edge accepted
/// the hand-over, and means committed to the edge. Nothing here says
/// "delivered", and an abort is not counted. What an edge read and
/// dropped itself is the edge's to count. Byte counts are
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
    /// clock reached their `until`.
    pub expired: u64,
    /// Expirable frames and datagrams the session dropped for room: the
    /// oldest to admit a new one, or a new frame that could never fit.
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
    /// step or hand-over. It is not read from a clock when asked for, and it
    /// is not the no-progress time [`Limits::stuck`] bounds.
    pub oldest_wait: Option<Duration>,
    /// Lanes the session holds state for, the main lane among them: 1 or
    /// more, and no more than [`Limits::lanes`] with 0 taken as 1. Lane ends
    /// not handed over yet count against that limit and are not counted
    /// here. Returns to 1 when lanes end.
    pub lanes: usize,
    /// Most recent time spent waiting for the edge to accept and flush a sent
    /// frame.
    pub last_write_wait: Option<Duration>,
    /// Maximum time spent waiting for the edge to accept and flush a sent
    /// frame.
    pub max_write_wait: Option<Duration>,
    /// Most recent WebSocket ping-pong round-trip time, when heartbeat is
    /// enabled.
    pub ping_rtt: Option<Duration>,
    /// Elapsed time of the currently unanswered WebSocket ping, if one is in
    /// flight.
    pub ping_outstanding: Option<Duration>,
    /// Longest gap observed between consecutive inbound frames.
    pub max_output_gap: Option<Duration>,
}

/// Periodic transport health snapshot emitted by [`LinkSession`] when
/// configured with [`LinkSession::with_heartbeat`]. Contains only timing and
/// queue telemetry, never frame content or credentials.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkHealth {
    /// Maximum write-to-flush wait observed during this heartbeat window.
    pub write_wait: Option<Duration>,
    /// Most recent completed WebSocket ping-pong round-trip time.
    pub ping_rtt: Option<Duration>,
    /// How long an unanswered ping has been in flight, if any.
    pub ping_outstanding: Option<Duration>,
    /// Longest gap between inbound frames (or since the last inbound frame)
    /// observed during this heartbeat window.
    pub output_gap: Option<Duration>,
    /// Reliable frames queued when the snapshot was emitted.
    pub pending_reliable: usize,
    /// Expirable frames queued when the snapshot was emitted.
    pub pending_expirable: usize,
    /// Age in milliseconds of the oldest queued reliable frame, or `0` when
    /// none is queued.
    pub backlog_ms: u64,
}

/// Edge-side observation hook installed on a [`LinkSession`]. Pure
/// [`Machine`]s never hold observers; the session invokes this trait at its
/// I/O boundary.
pub(crate) trait SessionTap<P: Protocol, E>: WasmCompatSend {
    fn on_opened(&mut self);
    fn on_dial_failed(&mut self, error: &ProviderError);
    fn prepare_send(&mut self, lane: P::Lane, frame: &P::Up);
    fn commit_send(&mut self, ok: bool);
    fn on_received(&mut self, frame: &P::Down);
    fn on_event(&mut self, event: &E);
    fn on_note(&mut self, kind: &'static str, detail: &serde_json::Value);
    fn on_health(&mut self, _health: LinkHealth) {}
    fn on_session_ended(&mut self, error: Option<&ProviderError>);
}

/// Thin-pointer wrapper around a boxed [`SessionTap`] so `Option<Box<TapCell>>`
/// occupies a single pointer word on [`LinkSession`].
struct TapCell<P: Protocol, E>(Box<dyn SessionTap<P, E>>);

/// Heap-allocated observation buffer so unobserved `Tx` pays only 1 pointer.
#[derive(Default)]
struct TapState {
    unvisited_events: usize,
    notes: Vec<(&'static str, serde_json::Value)>,
}

/// Position of one reliable frame in this session's main lane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MainHandoff(u64);

/// What a step writes: its events for the owner, in order, and what it
/// sends, per lane.
pub struct Tx<P: Protocol, E> {
    pub(crate) events: VecDeque<E>,
    lanes: Lanes<P>,
    datagrams: VecDeque<P::Up>,
    close: Closing,
    /// Present only when an observer is installed on the owning session.
    tap_state: Option<Box<TapState>>,
}

impl<P: Protocol, E> Default for Tx<P, E> {
    fn default() -> Self {
        Self {
            events: VecDeque::new(),
            lanes: Lanes::default(),
            datagrams: VecDeque::new(),
            close: Closing::No,
            tap_state: None,
        }
    }
}

impl<P: Protocol, E> Tx<P, E> {
    /// Tell the owner.
    pub fn emit(&mut self, event: E) -> Result<(), ProviderError> {
        self.events.push_back(event);
        if let Some(state) = self.tap_state.as_deref_mut() {
            state.unvisited_events = state.unvisited_events.saturating_add(1);
        }
        Ok(())
    }

    /// Record a pure machine-local decision note for an installed observer.
    /// Does nothing when no observer is installed.
    pub fn note(&mut self, kind: &'static str, detail: serde_json::Value) {
        if let Some(state) = self.tap_state.as_deref_mut() {
            state.notes.push((kind, detail));
        }
    }

    /// The oldest event not taken yet.
    pub fn take(&mut self) -> Option<E> {
        let taken = self.events.pop_front();
        if let Some(state) = self.tap_state.as_deref_mut() {
            state.unvisited_events = state.unvisited_events.min(self.events.len());
        }
        taken
    }

    /// Send `frame` on `lane`, after everything already queued on that lane.
    /// Never dropped for age or room. Opens the lane on first use: its sending half, and
    /// the receiving half of a two-way lane.
    ///
    /// A frame that refers to earlier frames goes on their lane. Two lanes
    /// have no order between them on any edge, so a "commit" sent on another
    /// lane than the audio it commits can pass that audio.
    ///
    /// A lane's name is used once. The session forgets a lane when neither
    /// half of it is open, and does not know a later send under the same
    /// name from a first: it would open a second lane of that name. It forgets the lane
    /// before the step that is given the event ending its last half, so a
    /// send under that name in that same step already opens the second
    /// lane. A protocol with lanes made at run time numbers them, and both
    /// ends agree who opens which: on a link with real streams a two-way
    /// name has one opener, and the edge fails the link when both sides
    /// open it. Only on a folded link is a two-way lane that both sides
    /// open under one name held as one lane, with the peer's `Opened` for
    /// it not stepped. On a folded link only the main lane can be
    /// ended, so a protocol for one names a fixed set of lanes.
    ///
    /// # Errors
    ///
    /// [`LinkError::WrongWay`] (a lane only the peer sends on),
    /// [`LinkError::Ended`] with the cause (the session holds the lane and
    /// its sending half is finished, reset, or stopped by the peer),
    /// [`LinkError::Full`] (the frame would exceed a reliable limit, or the send
    /// would open a lane at the lane limit, [`Limits::lanes`]). Nothing is queued
    /// and no lane is opened on an error: every check comes before the
    /// lane's entry is made. One passed on with `?` ends the session; one
    /// the machine handles does not.
    pub fn send(&mut self, lane: P::Lane, frame: P::Up) -> Result<(), ProviderError> {
        self.lanes.send(lane, frame, None)
    }

    /// Queue one reliable main frame and return its hand-over position.
    /// An exhausted counter returns `None` without queueing the frame.
    pub(crate) fn send_main_tracked(
        &mut self,
        frame: P::Up,
    ) -> Result<Option<MainHandoff>, ProviderError> {
        let Some(position) = self.lanes.next_reliable_main() else {
            return Ok(None);
        };
        self.send(P::Lane::MAIN, frame)?;
        Ok(Some(MainHandoff(position)))
    }

    /// Whether this session's edge took the frame, not whether the peer read it.
    pub(crate) fn handed_over(&self, frame: MainHandoff) -> bool {
        self.lanes.stats.reliable_main_taken >= frame.0
    }

    /// As [`Self::send`], but the frame is dropped, and counted, if the edge
    /// has not taken it by `until` (time since the session began), or when
    /// its lane is over its expirable limit (oldest first). Order within the
    /// lane is kept among the frames that survive, reliable and expirable
    /// alike. The frame is dropped once the clock reads `until` or later,
    /// and the clock is read afresh at each hand-over, while the link is
    /// still opening too. Expiry is checked up to the hand-over only: a
    /// frame the edge took is never recalled. An expirable frame larger
    /// than [`Limits::expirable_bytes`], or any at a
    /// [`Limits::expirable_frames`] of 0, is dropped and counted at once: the
    /// call is still `Ok` and has still opened the lane. The one limit that
    /// refuses the call is the lane limit, [`Limits::lanes`], for a frame
    /// that would open a lane. A frame the peer cannot do without is sent with `send`.
    pub fn send_until(
        &mut self,
        lane: P::Lane,
        frame: P::Up,
        until: Duration,
    ) -> Result<(), ProviderError> {
        self.lanes.send(lane, frame, Some(until))
    }

    /// Drop the expirable frames queued on `lane` that the edge has not
    /// taken. Reliable frames stay, in order, and no half of the lane changes.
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
    /// lane's end fails the session with [`LinkError::Unsupported`] when it
    /// is handed over. A plain reply can be handed no lane end: a finish, a
    /// reset or a stop called for one waits, and a close while it waits is
    /// [`LinkError::Unsupported`].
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
    /// finish whose end has not left. Once the finish was handed to the
    /// edge the half is over and a reset is [`LinkError::NotOpen`]: that
    /// hand-over is the last point at which a send can be cancelled, and
    /// says nothing of delivery. A folded link has no reset, of the
    /// main lane either: the session fails with [`LinkError::Unsupported`]
    /// when the reset is handed over, and its socket is dropped.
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
    /// so. The lane's sending half is not changed: its frames still go, and
    /// a peer's `Stopped` for it is stepped as before. A folded link cannot
    /// stop a lane: the session fails with [`LinkError::Unsupported`] when
    /// the stop is handed over.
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
    /// each hand-over of a turn, under the rules of the ending table of the
    /// [module's contract](self#how-a-session-ends-one-state-table): from
    /// the one after this step when it has one, from the next
    /// turn's for a command's step. A session that ended before it settled,
    /// with its link kept, leaves it to [`LinkSession::close`]. The table says what follows from
    /// not reading.
    pub fn close(&mut self, close: Option<Close>) {
        self.close.ask(close);
    }

    /// Whether anything waits for the edge.
    fn pending(&self) -> bool {
        let refused = self.lanes.refused.is_some();
        self.lanes.waits() || !self.datagrams.is_empty() || self.close.asked() || refused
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
        let over = (self.datagrams.len()).saturating_sub(self.lanes.limits.datagrams);
        for oldest in self.datagrams.drain(..over) {
            self.lanes.evicted(P::size(&oldest));
        }
    }
}

/// The state of one session, stepped with or without a link. A machine's
/// step does no I/O, reads no clock and takes no lock: its session gives it
/// the time and does the I/O, so the same inputs at the same times give the
/// same outputs. What a machine has to say for a log it emits or keeps, and
/// its owner logs it; what it needs that is random is seeded before its
/// first step.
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

    /// Emit final events when a turn fails during hand-over or heartbeat,
    /// outside [`Self::step`]. The link is gone. Only emit events, never queue
    /// frames. The session reports the original error after these events.
    fn transport_failed(&mut self, _out: &mut Tx<Self::Link, Self::Event>) {}

    /// When the machine wants an [`Input::Tick`] if no other input comes
    /// first, as time since the session began. It gets one tick until it moves.
    fn deadline(&self) -> Option<Duration> {
        None
    }
}

/// Where a session reads the time. "Since the session began" means since
/// this clock's zero: the session has no other, and the owner gives
/// [`LinkSession::command`] a time on the same clock. A test's clock moves only
/// when the test moves it.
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

/// Maximum number of unread [`LinkHealth`] snapshots buffered on a session.
const MAX_HEALTH_EVENTS: usize = 256;

/// Maximum consecutive WebSocket Pongs drained in a single `Act::Read` poll
/// before yielding so commands, timers, and close handling cannot starve.
const MAX_PONGS_PER_POLL: usize = 64;

struct HeartbeatState {
    interval: Duration,
    next_at: Option<Duration>,
    timer: Option<(Duration, WasmBoxedFuture<'static, ()>)>,
    ping_seq: u64,
    pending_ping: Option<u64>,
    ping_unflushed: bool,
    ping_in_flight: Option<(u64, Duration)>,
    ping_rtt: Option<Duration>,
    window_write_wait: Option<Duration>,
    window_output_gap: Option<Duration>,
    events: VecDeque<LinkHealth>,
}

impl HeartbeatState {
    fn new(interval: Duration) -> Self {
        Self {
            interval,
            next_at: None,
            timer: None,
            ping_seq: 0,
            pending_ping: None,
            ping_unflushed: false,
            ping_in_flight: None,
            ping_rtt: None,
            window_write_wait: None,
            window_output_gap: None,
            events: VecDeque::new(),
        }
    }

    fn queue_ping(&mut self) {
        if self.ping_in_flight.is_none() && self.pending_ping.is_none() {
            self.ping_seq = self.ping_seq.saturating_add(1);
            self.pending_ping = Some(self.ping_seq);
        }
    }
}

#[derive(Default)]
struct HealthTracker {
    write_started: Option<Duration>,
    last_write_wait: Option<Duration>,
    max_write_wait: Option<Duration>,
    last_recv: Option<Duration>,
    max_output_gap: Option<Duration>,
    last_now: Duration,
    heartbeat: Option<Box<HeartbeatState>>,
}

impl HealthTracker {
    fn duration_ms(duration: Option<Duration>) -> Option<u64> {
        duration.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }

    fn bump_max(slot: &mut Option<Duration>, value: Duration) {
        *slot = Some(slot.map_or(value, |cur| cur.max(value)));
    }

    fn on_opened(&mut self, now: Duration) {
        self.last_now = now;
        self.last_recv = Some(now);
        if let Some(hb) = self.heartbeat.as_deref_mut() {
            hb.next_at = Some(now.saturating_add(hb.interval));
            hb.queue_ping();
        }
    }

    fn on_write_begin(&mut self, now: Duration) {
        self.last_now = now;
        if self.write_started.is_none() {
            self.write_started = Some(now);
        }
    }

    fn on_write_flushed(&mut self, now: Duration) {
        self.last_now = now;
        if let Some(started) = self.write_started.take() {
            let wait = now.saturating_sub(started);
            self.last_write_wait = Some(wait);
            Self::bump_max(&mut self.max_write_wait, wait);
            if let Some(hb) = self.heartbeat.as_deref_mut() {
                Self::bump_max(&mut hb.window_write_wait, wait);
            }
        }
    }

    fn on_frame_received(&mut self, now: Duration) {
        self.last_now = now;
        if let Some(prev) = self.last_recv {
            let gap = now.saturating_sub(prev);
            Self::bump_max(&mut self.max_output_gap, gap);
            if let Some(hb) = self.heartbeat.as_deref_mut() {
                Self::bump_max(&mut hb.window_output_gap, gap);
            }
        }
        self.last_recv = Some(now);
    }

    fn on_pong(&mut self, now: Duration, payload: &[u8]) {
        self.last_now = now;
        if let Some(hb) = self.heartbeat.as_deref_mut()
            && let Some((seq, sent_at)) = hb.ping_in_flight
            && payload == seq.to_be_bytes()
        {
            hb.ping_rtt = Some(now.saturating_sub(sent_at));
            hb.ping_in_flight = None;
        }
    }

    fn ping_rtt(&self) -> Option<Duration> {
        self.heartbeat.as_deref().and_then(|hb| hb.ping_rtt)
    }

    fn ping_outstanding(&self) -> Option<Duration> {
        self.heartbeat.as_deref().and_then(|hb| {
            hb.ping_in_flight
                .map(|(_, sent_at)| self.last_now.saturating_sub(sent_at))
        })
    }

    fn try_send_ping<D: 'static, U: 'static, L: Lane>(
        hb: &mut HeartbeatState,
        link: &mut Boxed<D, U, L>,
        cx: &mut Context<'_>,
        now: Duration,
    ) -> Result<(), ProviderError> {
        if let Some(seq) = hb.pending_ping {
            let payload = bytes::Bytes::copy_from_slice(&seq.to_be_bytes());
            match link.link().poll_ping(cx, payload) {
                Poll::Ready(Ok(true)) => {
                    hb.ping_in_flight = Some((seq, now));
                    hb.pending_ping = None;
                    hb.ping_unflushed = true;
                }
                Poll::Ready(Ok(false)) => {
                    hb.pending_ping = None;
                }
                Poll::Ready(Err(err)) => return Err(err),
                Poll::Pending => {}
            }
        }
        if hb.ping_unflushed {
            match link.link().poll_flush(cx) {
                Poll::Ready(Ok(())) => hb.ping_unflushed = false,
                Poll::Ready(Err(err)) => {
                    hb.ping_unflushed = false;
                    return Err(err);
                }
                Poll::Pending => {}
            }
        }
        Ok(())
    }

    fn poll_heartbeat<P: Protocol, E>(
        &mut self,
        link: &mut Boxed<P::Down, P::Up, P::Lane>,
        cx: &mut Context<'_>,
        clock: &impl Clock,
        tx: &Tx<P, E>,
        tap: Option<&mut TapCell<P, E>>,
    ) -> Result<bool, ProviderError> {
        let now = clock.now();
        self.last_now = now;
        let Some(hb) = self.heartbeat.as_deref_mut() else {
            return Ok(false);
        };
        if hb.next_at.is_none() {
            hb.next_at = Some(now.saturating_add(hb.interval));
            hb.queue_ping();
        }
        Self::try_send_ping(hb, link, cx, now)?;

        let Some(due) = hb.next_at else {
            return Ok(false);
        };
        if now >= due {
            let live_gap = self.last_recv.map(|prev| now.saturating_sub(prev));
            let output_gap = match (hb.window_output_gap.take(), live_gap) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(gap) = output_gap {
                Self::bump_max(&mut self.max_output_gap, gap);
            }
            let write_wait = hb.window_write_wait.take();
            let ping_outstanding = hb
                .ping_in_flight
                .map(|(_, sent_at)| now.saturating_sub(sent_at));
            let pending_reliable = tx.lanes.pending(true);
            let pending_expirable = tx.lanes.pending(false);
            let oldest_wait = tx.lanes.oldest().map(|at| tx.lanes.now.since(at));
            let backlog_ms = Self::duration_ms(oldest_wait).unwrap_or(0);

            let snapshot = LinkHealth {
                write_wait,
                ping_rtt: hb.ping_rtt,
                ping_outstanding,
                output_gap,
                pending_reliable,
                pending_expirable,
                backlog_ms,
            };

            let ping_rtt_ms = Self::duration_ms(snapshot.ping_rtt);
            let ping_outstanding_ms = Self::duration_ms(snapshot.ping_outstanding);
            let write_wait_ms = Self::duration_ms(snapshot.write_wait);
            let output_gap_ms = Self::duration_ms(snapshot.output_gap);
            tracing::info!(
                target: "live_transport",
                live_transport = true,
                ping_rtt_ms = ping_rtt_ms,
                ping_outstanding_ms = ping_outstanding_ms,
                backlog_ms = snapshot.backlog_ms,
                write_wait_ms = write_wait_ms,
                output_gap_ms = output_gap_ms,
                pending_reliable = snapshot.pending_reliable,
                pending_expirable = snapshot.pending_expirable,
                "live transport health"
            );

            if let Some(cell) = tap {
                cell.0.on_health(snapshot);
            }
            if hb.events.len() >= MAX_HEALTH_EVENTS {
                let _ = hb.events.pop_front();
            }
            hb.events.push_back(snapshot);

            // Send at most one ping in flight; if the previous ping is still
            // unanswered, report `ping_outstanding` and do not queue another.
            hb.queue_ping();
            Self::try_send_ping(hb, link, cx, now)?;

            // Advance past any missed intervals in O(1) without looping.
            let interval_ns = hb.interval.as_nanos();
            let elapsed_ns = now.saturating_sub(due).as_nanos();
            let steps = elapsed_ns
                .checked_div(interval_ns)
                .unwrap_or(0)
                .saturating_add(1);
            let advance_ns = steps.saturating_mul(interval_ns);
            let secs = advance_ns
                .checked_div(1_000_000_000)
                .and_then(|s| u64::try_from(s).ok())
                .unwrap_or(u64::MAX);
            let nanos = advance_ns
                .checked_rem(1_000_000_000)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(0);
            let next = due.saturating_add(Duration::new(secs, nanos));
            hb.next_at = Some(next);
            hb.timer = None;
            return Ok(true);
        }

        let need_arm = hb
            .timer
            .as_ref()
            .is_none_or(|(armed_at, _)| *armed_at != due);
        if need_arm {
            let sleep: WasmBoxedFuture<'static, ()> = Box::pin(clock.wait_until(due));
            hb.timer = Some((due, sleep));
        }
        if let Some((_, sleep)) = hb.timer.as_mut()
            && sleep.as_mut().poll(cx).is_ready()
        {
            hb.timer = None;
            cx.waker().wake_by_ref();
        }
        Ok(false)
    }
}

/// One session: a machine, the link it reads and writes, and the frames it
/// has not handed to the edge yet. It is the only place a frame is read or
/// sent, or a timer armed.
///
/// How a session ends, what each of its calls hands over and what a later
/// [`close`](Self::close) gives are the ending table of the
/// [module's contract](self#how-a-session-ends-one-state-table).
pub struct LinkSession<M: Machine> {
    pub(crate) machine: M,
    pub(crate) tx: Tx<M::Link, M::Event>,
    phase: Phase<Real<M>>,
    /// Made when the link is pending under a deadline: one that moved later
    /// is waited for on the timer already made, until that one fires.
    timer: Timer<Real<M>>,
    ticks: Ticks,
    tap: Option<Box<TapCell<M::Link, M::Event>>>,
    health: Option<Box<HealthTracker>>,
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

impl<M: Machine> LinkSession<M> {
    /// Over the link `opening` opens. Making it sends nothing: the first
    /// turn, or [`Self::close`], drives the link.
    /// The time is the clock's own, and runs while the link is still opening too.
    pub fn new(machine: M, opening: Opening<DownOf<M>, UpOf<M>, LaneOf<M>, ModeOf<M>>) -> Self {
        Self {
            machine,
            tx: Tx::default(),
            phase: Phase::Live(Stage::Running, Wire::Opening(opening)),
            timer: None,
            ticks: Ticks::default(),
            tap: None,
            health: None,
        }
    }

    /// Enable periodic transport health heartbeats and single-in-flight
    /// WebSocket ping monitoring every `interval` (`None` or zero disables
    /// heartbeats and sends no pings).
    #[must_use]
    pub fn with_heartbeat(mut self, interval: Option<Duration>) -> Self {
        match interval.filter(|iv| !iv.is_zero()) {
            Some(iv) => {
                let tracker = self.health.get_or_insert_with(Box::default);
                tracker.heartbeat = Some(Box::new(HeartbeatState::new(iv)));
            }
            None => {
                if let Some(tracker) = self.health.as_deref_mut() {
                    tracker.heartbeat = None;
                }
            }
        }
        self
    }

    /// Pop the oldest [`LinkHealth`] snapshot emitted by the heartbeat loop.
    pub fn health(&mut self) -> Option<LinkHealth> {
        self.health
            .as_deref_mut()
            .and_then(|h| h.heartbeat.as_deref_mut())
            .and_then(|hb| hb.events.pop_front())
    }

    /// Install an internal edge observation tap, synchronized with the
    /// session's current link phase.
    pub(crate) fn with_tap(mut self, mut tap: Box<dyn SessionTap<M::Link, M::Event>>) -> Self {
        match &self.phase {
            Phase::Live(Stage::Running, Wire::Opening(opening)) => {
                if opening.accepted {
                    tap.on_opened();
                }
            }
            Phase::Live(Stage::Running, Wire::Plain(..) | Wire::Full(..)) => tap.on_opened(),
            Phase::Live(Stage::Over, _) | Phase::Gone(_) => tap.on_session_ended(None),
        }
        self.tx.tap_state = Some(Box::new(TapState::default()));
        self.tap = Some(Box::new(TapCell(tap)));
        self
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
    /// # use rig_core::session::{Input, Machine, LinkSession, Turn, Tx};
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
    /// let _ = LinkSession::from_opened(Talk, ordered);
    /// ```
    ///
    /// ```compile_fail,E0308
    /// # use std::time::Duration;
    /// # use rig_core::driver::Opened;
    /// # use rig_core::link::{Datagrams, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, LinkSession, Turn, Tx};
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
    /// let _ = LinkSession::from_opened(Talk, ordered);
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
    /// # use rig_core::session::{Input, Machine, LinkSession, Turn, Tx};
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
    /// let _ = LinkSession::open(Talk, &Socket, ());
    /// ```
    ///
    /// ```compile_fail,E0277
    /// # use std::time::Duration;
    /// # use futures::SinkExt;
    /// # use rig_core::driver::{Exchange, Opened, Opening, Transport};
    /// # use rig_core::link::{Datagrams, Lane, Ordered, Protocol, Sole};
    /// # use rig_core::session::{Input, Machine, LinkSession, Turn, Tx};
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
    /// let _ = LinkSession::open(Talk, &Socket, ());
    /// ```
    pub fn open<T: Transport<M::Link>>(machine: M, edge: &T, dial: DialOf<M>) -> Self {
        Self::new(machine, edge.send(dial, Exchange::duplex()))
    }

    /// Replace the default limits. Before the first command or turn: a
    /// limit refuses what would be added, and takes away nothing the
    /// session already holds.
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

    /// Perform what the core says until it has a result. Every act is at most
    /// one call of the edge, of the clock's timer or of the waker, answered at
    /// once; the clock is read before each decision.
    fn drive(
        &mut self,
        cx: &mut Context<'_>,
        clock: &impl Clock,
        mut resume: Resume<M, Real<M>>,
    ) -> Done {
        let is_turn = matches!(resume, Resume::Turn);
        let Self {
            machine,
            tx,
            phase,
            timer,
            ticks,
            tap,
            health,
        } = self;
        loop {
            let now = At::of(clock.now());
            if let Some(h) = health.as_deref_mut() {
                h.last_now = now.get();
            }
            let core = Core {
                machine,
                tx,
                phase,
                timer,
                ticks,
            };
            let act = core.advance(now, resume);
            resume = match act {
                Act::Return(turn) => {
                    flush_tap_parts(tx, tap.as_deref_mut());
                    if matches!(
                        turn,
                        Poll::Pending | Poll::Ready(Ok(ControlFlow::Continue(())))
                    ) && let Phase::Live(Stage::Running, Wire::Full(link)) = phase
                        && let Some(h) = health.as_deref_mut()
                    {
                        match h.poll_heartbeat(link, cx, clock, tx, tap.as_deref_mut()) {
                            Ok(true) if matches!(turn, Poll::Pending) => {
                                return Done::Turn(Poll::Ready(Ok(ControlFlow::Continue(()))));
                            }
                            Ok(_) => {}
                            Err(err) => {
                                // Transition the session cleanly to terminal `Gone` so a
                                // ping/flush failure never leaves a broken link running.
                                *phase = Phase::Gone(close::Gone::Dropped);
                                *timer = None;
                                machine.transport_failed(tx);
                                flush_tap_parts(tx, tap.as_deref_mut());
                                if let Some(cell) = tap.as_deref_mut() {
                                    cell.0.on_session_ended(Some(&err));
                                }
                                return Done::Turn(Poll::Ready(Err(err)));
                            }
                        }
                    }
                    if let Some(cell) = tap.as_deref_mut() {
                        match &turn {
                            Poll::Ready(Ok(ControlFlow::Break(()))) => {
                                cell.0.on_session_ended(None)
                            }
                            Poll::Ready(Err(err)) => cell.0.on_session_ended(Some(err)),
                            Poll::Pending | Poll::Ready(Ok(ControlFlow::Continue(()))) => {}
                        }
                    }
                    return Done::Turn(turn);
                }
                Act::Closed(closed) => {
                    if is_turn && matches!(closed, Poll::Ready(Err(_))) {
                        machine.transport_failed(tx);
                    }
                    flush_tap_parts(tx, tap.as_deref_mut());
                    if let Some(cell) = tap.as_deref_mut() {
                        match &closed {
                            Poll::Ready(Ok(_)) => cell.0.on_session_ended(None),
                            Poll::Ready(Err(err)) => cell.0.on_session_ended(Some(err)),
                            Poll::Pending => {}
                        }
                    }
                    return Done::Closed(closed);
                }
                Act::Dial(mut dial, then) => {
                    let dialed = match Pin::new(&mut dial).poll(cx) {
                        Poll::Pending => Dialed::Pending(dial),
                        Poll::Ready(Err(error)) => {
                            if let Some(cell) = tap.as_deref_mut() {
                                cell.0.on_dial_failed(&error);
                            }
                            Dialed::Failed(error)
                        }
                        Poll::Ready(Ok(Opened { frames, meta, .. })) => {
                            health.get_or_insert_with(Box::default).on_opened(now.get());
                            if let Some(cell) = tap.as_deref_mut() {
                                cell.0.on_opened();
                            }
                            let open = match frames {
                                Frames::Link(link) => Open::Full(link),
                                plain @ (Frames::Once(_) | Frames::Stream(_)) => Open::Plain(plain),
                            };
                            Dialed::Opened(open, meta)
                        }
                    };
                    Resume::Dialed(then, dialed)
                }
                Act::Read(Reader::Plain(frames), then) => {
                    let read = frames.poll_recv(cx);
                    match &read {
                        Poll::Ready(Ok(Recv::Frame(lane, frame))) if tx.lanes.hears(*lane) => {
                            health
                                .get_or_insert_with(Box::default)
                                .on_frame_received(now.get());
                            if let Some(cell) = tap.as_deref_mut() {
                                cell.0.on_received(frame);
                            }
                        }
                        Poll::Ready(Ok(Recv::Pong(payload))) => {
                            if let Some(h) = health.as_deref_mut() {
                                h.on_pong(now.get(), payload);
                            }
                        }
                        Poll::Pending
                        | Poll::Ready(
                            Ok(
                                Recv::Frame(..)
                                | Recv::Datagram(_)
                                | Recv::Lane(..)
                                | Recv::Closed(_),
                            )
                            | Err(_),
                        ) => {}
                    }
                    Resume::Read(then, read)
                }
                Act::Read(Reader::Full(link), then) => {
                    let mut pongs = 0usize;
                    let read = loop {
                        let poll = link.link().poll_recv(cx);
                        if let Poll::Ready(Ok(Recv::Pong(payload))) = &poll {
                            if let Some(h) = health.as_deref_mut() {
                                h.on_pong(now.get(), payload);
                            }
                            pongs = pongs.saturating_add(1);
                            if pongs >= MAX_PONGS_PER_POLL {
                                cx.waker().wake_by_ref();
                                break Poll::Pending;
                            }
                            continue;
                        }
                        break poll;
                    };
                    if let Poll::Ready(Ok(Recv::Frame(lane, frame))) = &read
                        && tx.lanes.hears(*lane)
                    {
                        health
                            .get_or_insert_with(Box::default)
                            .on_frame_received(now.get());
                        if let Some(cell) = tap.as_deref_mut() {
                            cell.0.on_received(frame);
                        }
                    }
                    Resume::Read(then, read)
                }
                Act::Ready(link, lane, then) => {
                    let ready = link.link().poll_ready(cx, lane);
                    match &ready {
                        Poll::Pending => {
                            health
                                .get_or_insert_with(Box::default)
                                .on_write_begin(now.get());
                        }
                        Poll::Ready(Err(_)) => {
                            if let Some(h) = health.as_deref_mut() {
                                h.write_started = None;
                            }
                        }
                        Poll::Ready(Ok(())) => {}
                    }
                    let held = matches!(ready, Poll::Ready(Err(_))) && link.link().holds();
                    Resume::Ready(then, ready, held)
                }
                Act::Send(link, lane, frame, then) => {
                    let frame = frame.taken();
                    if let Some(cell) = tap.as_deref_mut() {
                        cell.0.prepare_send(lane, &frame);
                    }
                    let sent = link.link().start_send(lane, frame);
                    if sent.is_ok() {
                        health
                            .get_or_insert_with(Box::default)
                            .on_write_begin(now.get());
                    } else if let Some(h) = health.as_deref_mut() {
                        h.write_started = None;
                    }
                    if let Some(cell) = tap.as_deref_mut() {
                        cell.0.commit_send(sent.is_ok());
                    }
                    Resume::Sent(then, sent)
                }
                Act::Datagram(link, frame, then) => Resume::Posted(then, link.datagram(frame)),
                Act::End(link, lane, how, then) => Resume::Ended(then, link.link().end(lane, how)),
                Act::Flush(link, then) => {
                    let flushed = link.link().poll_flush(cx);
                    if matches!(flushed, Poll::Ready(Ok(())))
                        && let Some(h) = health.as_deref_mut()
                    {
                        h.on_write_flushed(now.get());
                    }
                    Resume::Flushed(then, flushed)
                }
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
            flush_tap_parts(tx, tap.as_deref_mut());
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
    /// returned `Ok` on any other input, `Break` too, the turn offers the edge
    /// what the step queued, inside this poll's budget, as the ending table
    /// of the [module's contract](self#how-a-session-ends-one-state-table) says: a close the step asked for is under its bound
    /// from there, and the turn in which it settles is `Break`. A step
    /// given the link's end or failure hands nothing over. What an ended
    /// session still holds is left to [`Self::close`] where the link is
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
    /// the step queued is offered to the edge at the next turn, as its
    /// readiness and the poll's budget allow. A command stepped before
    /// the link opened queues like any other: its frames can expire, and a
    /// reliable one can fail the session as stuck, before the dial completes.
    /// A command hands nothing over, so one whose step ends the session has
    /// no next turn: what that step queued is left to [`Self::close`], or
    /// abandoned with the link. A step that fails drops the link. On a
    /// session that ended the machine is not stepped, and the result is `Break`.
    pub fn command(&mut self, now: Duration, command: M::Command) -> Turn {
        let turn = self.core().command(At::of(now), command);
        flush_tap_parts(&mut self.tx, self.tap.as_deref_mut());
        if let Some(cell) = self.tap.as_deref_mut() {
            match &turn {
                Ok(ControlFlow::Break(())) => cell.0.on_session_ended(None),
                Err(err) => cell.0.on_session_ended(Some(err)),
                Ok(ControlFlow::Continue(())) => {}
            }
        }
        turn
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
        let counts = lanes.stats;
        let health = self.health.as_deref();
        LinkStats {
            taken: counts.taken,
            taken_expirable: counts.taken_expirable,
            datagrams_taken: counts.datagrams_taken,
            expired: counts.expired,
            evicted: counts.evicted,
            cleared: counts.cleared,
            refused: counts.refused,
            dropped_bytes: counts.dropped_bytes,
            pending_reliable: lanes.pending(true),
            pending_expirable: lanes.pending(false),
            oldest_wait: lanes.oldest().map(|at| lanes.now.since(at)),
            lanes: lanes.count(),
            last_write_wait: health.and_then(|h| h.last_write_wait),
            max_write_wait: health.and_then(|h| h.max_write_wait),
            ping_rtt: health.and_then(HealthTracker::ping_rtt),
            ping_outstanding: health.and_then(HealthTracker::ping_outstanding),
            max_output_gap: health.and_then(|h| h.max_output_gap),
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

    /// End in order and give the machine back. Success on a link that opened means: every queued
    /// reliable frame was taken and flushed, every lane finished, and the
    /// edge's orderly shutdown settled. It does not mean the peer's
    /// application read anything. A link that is still opening is waited
    /// for first, and the machine is not stepped with its opening. Bounded
    /// by [`Limits::stuck`] on `clock` unless that is `None`, from the first poll, or from the
    /// hand-over that began a close the machine had asked for: once it is
    /// reached the link is dropped and the result is [`LinkError::CloseTimedOut`]. The
    /// bound is asked before each step of a hand-over, the shutdown too:
    /// once reached the shutdown is not polled, and an answer a poll begun
    /// inside it returns is taken. Dropping the future drops the link too.
    ///
    /// On a session that ended it closes the link the session kept, with
    /// what it still holds and the status the machine asked for. A plain
    /// reply has no shutdown: its close settles at once, and a status asked
    /// for it is [`LinkError::Unsupported`], as is a close while a lane end
    /// the machine called for waits. What a link that is gone gives
    /// is in the ending table of the
    /// [module's contract](self#how-a-session-ends-one-state-table).
    ///
    /// A drop, an [`abort`](Self::abort) and a failed step start no new
    /// orderly end. What a `finish` had already handed to the edge is not
    /// taken back: the peer may have read that lane as finished. A close that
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
    /// # use rig_core::session::{Input, Machine, LinkSession, Turn, Tx};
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
    /// let mut session = LinkSession::new(Talk, Opening::failed(rig_core::ProviderError::Truncated));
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

    /// The machine of a session whose close succeeded.
    fn give(self, _settled: Settled) -> M {
        self.machine
    }

    /// Abort and give the machine back.
    pub fn into_machine(self) -> M {
        self.machine
    }
}

fn flush_tap_parts<P: Protocol, E>(tx: &mut Tx<P, E>, tap: Option<&mut TapCell<P, E>>) {
    let (Some(cell), Some(state)) = (tap, tx.tap_state.as_deref_mut()) else {
        return;
    };
    let unvisited = state.unvisited_events;
    if unvisited > 0 {
        state.unvisited_events = 0;
        let start = tx.events.len().saturating_sub(unvisited);
        for event in tx.events.iter().skip(start) {
            cell.0.on_event(event);
        }
    }
    for (kind, detail) in state.notes.drain(..) {
        cell.0.on_note(kind, &detail);
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
