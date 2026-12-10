use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use super::{Do, Flow, Kind, Model, Op, Probe, Saw, Setup, Went, sequence};
use crate::driver::{Opened, Opening};
use crate::error::ProviderError;
use crate::kit::{Manual, Memory, located};
use crate::link::{Close, Datagrams, Downlink, Lane, Link, Ordered, Protocol, Recv, Sole};
use crate::session::{Clock, Limits, LinkSession, Tx};

/// The clock reads one session may make: a poll that spins fails its test past them.
const READS: u64 = 10_000;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum L {
    Main,
    Side,
    /// A lane the probe never opens: the lane table drops what the peer sends on it.
    Stray,
}

impl Lane for L {
    const MAIN: Self = L::Main;
}

/// A wire with two lanes whose frame says whether it may expire.
struct Wire;

impl Protocol for Wire {
    type Dial = ();
    type Up = bool;
    type Down = Do;
    type Lane = L;
    type Mode = Ordered;
}

/// The same wire in the datagram mode.
struct Grams;

impl Protocol for Grams {
    type Dial = ();
    type Up = bool;
    type Down = Do;
    type Lane = L;
    type Mode = Datagrams;
}

/// A protocol the model's sessions run on: how its memory link opens, and what its frames are.
trait Runs: Protocol<Down = Do> + Sized {
    const SIDE: Self::Lane;
    /// A lane that is never open, where the wire has one.
    const STRAY: Option<Self::Lane>;
    fn frame(expirable: bool) -> Option<Self::Up>;
    /// Send one datagram, where the wire has them.
    fn datagram(out: &mut Tx<Self, Saw>);
    fn opened(setup: &Setup, memory: &Memory<Self>)
    -> Opened<Do, Self::Up, Self::Lane, Self::Mode>;
    /// A frame the edge took: whether on the second lane, and whether expirable.
    fn took(sent: &(Self::Lane, Self::Up)) -> (bool, bool);
}

impl Runs for Wire {
    const SIDE: L = L::Side;
    const STRAY: Option<L> = Some(L::Stray);

    fn frame(expirable: bool) -> Option<bool> {
        Some(expirable)
    }

    fn datagram(_out: &mut Tx<Self, Saw>) {}

    fn opened(setup: &Setup, memory: &Memory<Self>) -> Opened<Do, bool, L> {
        match setup.kind {
            Kind::Folded => memory.folded(),
            _ => memory.ordered(),
        }
    }

    fn took(sent: &(L, bool)) -> (bool, bool) {
        (sent.0 == L::Side, sent.1)
    }
}

impl Runs for Grams {
    const SIDE: L = L::Side;
    const STRAY: Option<L> = Some(L::Stray);

    fn frame(expirable: bool) -> Option<bool> {
        Some(expirable)
    }

    fn datagram(out: &mut Tx<Self, Saw>) {
        out.datagram(false);
    }

    fn opened(_setup: &Setup, memory: &Memory<Self>) -> Opened<Do, bool, L, Datagrams> {
        memory.opened()
    }

    fn took(sent: &(L, bool)) -> (bool, bool) {
        (sent.0 == L::Side, sent.1)
    }
}

/// A plain reply: the memory link's frames as a stream that ends with the
/// peer's close, or one frame and no stream.
impl Runs for Downlink<Do> {
    const SIDE: Sole = Sole;
    const STRAY: Option<Sole> = None;

    fn frame(_expirable: bool) -> Option<std::convert::Infallible> {
        None
    }

    fn datagram(_out: &mut Tx<Self, Saw>) {}

    fn opened(setup: &Setup, memory: &Memory<Self>) -> Opened<Do> {
        if let Some(frame) = setup.once {
            let frame = frame.then_some(setup.opened);
            return Opened::once(frame.ok_or(ProviderError::Truncated));
        }
        let memory = memory.clone();
        Opened::new(futures::stream::poll_fn(move |cx| {
            let next = Pin::new(&mut memory.clone()).poll_recv(cx);
            next.map(|next| match next {
                Ok(Recv::Frame(_, frame)) => Some(Ok(frame)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
        }))
    }

    fn took(_sent: &(Sole, std::convert::Infallible)) -> (bool, bool) {
        (false, false)
    }
}

type Closing<'c, P> = Pin<Box<dyn Future<Output = Result<Probe<P>, ProviderError>> + 'c>>;

/// What an edge was handed: frames, lane ends and its close.
type Edge = (Vec<(bool, bool)>, usize, Option<Option<u64>>);

/// A session on the memory link, its dial, and what its machine reported.
struct Real<'c, P: Runs> {
    kind: Kind,
    /// Whether the link is one frame, which holds no memory link.
    once: bool,
    clock: &'c Manual,
    memory: Memory<P>,
    /// How the dial went, whether it gave a link, and whether it was polled after it completed.
    dial: Arc<Mutex<Option<bool>>>,
    opened: Arc<AtomicBool>,
    again: Arc<AtomicBool>,
    session: Option<LinkSession<Probe<P>>>,
    closing: Option<Closing<'c, P>>,
    /// The machine a close gave back.
    back: Option<Probe<P>>,
    seen: Vec<Saw>,
}

impl<'c, P: Runs> Real<'c, P>
where
    P::Up: Send,
{
    fn new(setup: Setup, clock: &'c Manual) -> Self {
        let memory = Memory::<P>::default();
        memory.script().refuses = setup.refuses;
        let dial = Arc::new(Mutex::new(setup.opens));
        let (opened, again) = (Arc::<AtomicBool>::default(), Arc::<AtomicBool>::default());
        let mut link = Some(P::opened(&setup, &memory));
        let (went, gave, repolled) = (dial.clone(), opened.clone(), again.clone());
        // A link that was accepted is given open, with no dial to poll.
        let accepted = link.take_if(|_| setup.accepted).map(Opening::ready);
        opened.store(accepted.is_some(), Ordering::Relaxed);
        let dialed = Opening::new(std::future::poll_fn(move |_| {
            let went = *went.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(opens) = went else {
                return Poll::Pending;
            };
            // Not fused: a poll after it completed is recorded.
            let Some(link) = link.take() else {
                repolled.store(true, Ordering::Relaxed);
                return Poll::Pending;
            };
            gave.store(opens, Ordering::Relaxed);
            Poll::Ready(opens.then_some(link).ok_or(ProviderError::Truncated))
        }));
        let limits = Limits {
            stuck: setup.stuck,
            budget: setup.budget,
            ..Limits::default()
        };
        let opening = accepted.unwrap_or(dialed);
        let probe = Probe::new(setup, clock.clone(), P::frame, P::SIDE, P::datagram);
        Self {
            kind: setup.kind,
            once: setup.once.is_some(),
            clock,
            memory,
            dial,
            opened,
            again,
            session: Some(LinkSession::new(probe, opening).with_limits(limits)),
            closing: None,
            back: None,
            seen: Vec::new(),
        }
    }

    fn lane(&self, side: bool) -> P::Lane {
        match side && matches!(self.kind, Kind::Lanes | Kind::Datagrams) {
            true => P::SIDE,
            false => P::Lane::MAIN,
        }
    }

    /// Apply `op`: what the call returned when the owner made it.
    fn apply(&mut self, op: Op) -> Option<Went> {
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let mut went = None;
        match (op, &mut self.session) {
            (Op::Turn, Some(session)) => {
                went = Some(match session.poll_turn(cx, self.clock) {
                    Poll::Ready(turn) => Went::turn(&turn),
                    Poll::Pending => Went::Pending,
                });
            }
            (Op::Command(plan), Some(session)) => {
                went = Some(Went::turn(&session.command(self.clock.now(), plan)));
            }
            (Op::Abort, Some(session)) => session.abort(),
            // A close that is pending is aborted by dropping it.
            (Op::Abort, None) => self.closing = None,
            (Op::Deliver(plan), _) => {
                let frame = Recv::Frame(P::Lane::MAIN, plan);
                self.memory.script().inbound.push_back(frame);
            }
            (Op::Stray, _) => {
                let frame = P::STRAY.map(|lane| Recv::Frame(lane, Do::default()));
                self.memory.script().inbound.extend(frame);
            }
            (Op::Closes(status), _) => {
                let close = status.map(|code| Close::new(code, ""));
                self.memory.script().inbound.push_back(Recv::Closed(close));
            }
            (Op::Cut, _) => self.memory.script().cut = true,
            (Op::Block(side), _) => self.memory.script().blocked.push(self.lane(side)),
            (Op::Unblock(side), _) => {
                let lane = self.lane(side);
                self.memory.script().blocked.retain(|held| *held != lane);
            }
            (Op::Breaks, _) => self.memory.script().broken = true,
            (Op::Ends, _) => self.memory.script().gone = self.kind.lanes(),
            (Op::Settles(settles), _) => self.memory.script().settles = settles,
            (Op::Flushes(flushes), _) => self.memory.script().flushes = flushes,
            (Op::Opens(opens), _) => {
                let mut dial = self
                    .dial
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                dial.get_or_insert(opens);
            }
            (Op::Advance(by), _) => self.clock.advance(by),
            _ => {}
        }
        while let Some(saw) = self.session.as_mut().and_then(LinkSession::event) {
            self.seen.push(saw);
        }
        went
    }

    /// One poll of the owner's close, begun at the first.
    fn close(&mut self) -> Went {
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        if let Some(session) = self.session.take() {
            self.closing = Some(Box::pin(session.close(self.clock)));
        }
        let Some(closing) = &mut self.closing else {
            return Went::Pending;
        };
        let Poll::Ready(closed) = closing.as_mut().poll(cx) else {
            return Went::Pending;
        };
        self.closing = None;
        match closed {
            Ok(probe) => {
                self.back = Some(probe);
                Went::Closed
            }
            Err(error) => Went::error(&error),
        }
    }

    fn edge(&self) -> Edge {
        let script = self.memory.script();
        let closed = script.closed.as_ref();
        let closed = closed.map(|close| close.as_ref().map(|close| close.code));
        let taken = script.sent.iter().map(P::took).collect();
        (taken, script.ends.len(), closed)
    }

    /// Where this session and `model` differ, or which rule of an ending it broke.
    fn differs(&self, model: &Model) -> Option<String> {
        // A reply that is one frame holds no memory link to count.
        let (edge, alive) = (self.edge(), self.memory.links() > 0 || self.once);
        let want = (model.taken.clone(), model.ends, model.closed);
        let stats = self.session.as_ref().map(LinkSession::stats);
        let queued = stats.map(|stats| (stats.pending_reliable, stats.pending_expirable));
        let held = queued.is_none_or(|queued| queued == (model.queued(false), model.queued(true)));
        let alive = alive == (model.alive() || self.once);
        // The one timer the session holds is armed for the time the model has: the earliest
        // of the deadline, the next expiry, the stuck bound and the close's bound.
        let (timers, datagrams) = (self.clock.timers(), self.memory.script().datagrams.len());
        let armed = timers == Vec::from_iter(model.timer());
        let agrees = self.seen == model.seen
            && edge == want
            && alive
            && held
            && armed
            && datagrams == model.sent_datagrams;
        let overread = self.memory.script().overread || self.again.load(Ordering::Relaxed);
        // A folded link's sink is handed nothing after its close status or once its shutdown began.
        let late = self.memory.script().late;
        // A link that settled sent the status asked for, and holds no reliable frame.
        let lost = model.settled()
            && (model.queued(false) > 0
                || model
                    .status()
                    .is_some_and(|code| edge.2 != Some(Some(code))));
        (!agrees || overread || late || lost).then(|| {
            format!(
                "seen {:?}\nwant {:?}\nedge {edge:?}\nwant {want:?}\nalive as the model has it: {alive}, want {}, queued {queued:?} want {:?}, timers {timers:?} want {:?}, datagrams {datagrams} want {}, read after its end: {overread}, a sink asked after its shutdown began: {late}, settled with something lost: {lost}",
                self.seen,
                model.seen,
                model.alive(),
                (model.queued(false), model.queued(true)),
                model.timer(),
                model.sent_datagrams,
            )
        })
    }

    /// Which promise of a successful close this one broke, if it did.
    fn broke(&self) -> Option<&'static str> {
        let (probe, (taken, _, closed)) = (self.back.as_ref()?, self.edge());
        let reliable = taken.iter().filter(|(_, expirable)| !expirable).count();
        let opened = self.opened.load(Ordering::Relaxed);
        if probe.reliable != reliable {
            return Some("success with a reliable frame the edge never took");
        }
        if opened && self.kind != Kind::Plain && closed.is_none() {
            return Some("success for an opened link that was not closed in order");
        }
        if let Some(Some(code)) = probe.close
            && closed != Some(Some(code))
        {
            return Some("success with the status asked for not sent");
        }
        None
    }
}

/// How often the generated runs reached each ending, to show they did.
#[derive(Default, Debug)]
struct Reached {
    runs: u64,
    ops: u64,
    /// Closes by how they returned: `Went` in declaration order.
    closes: [u64; 8],
    /// Turns that returned each `Went`.
    turns: [u64; 8],
    /// Closes that were pending at first and settled later, and closes dropped while pending.
    late: u64,
    dropped: u64,
    /// Operations after a close's bound was spent.
    spent: u64,
    /// Datagrams the edge took, ticks the machine was stepped with, operations
    /// that left a timer armed, inputs the lane table dropped, and runs on a
    /// reply that is one frame.
    datagrams: u64,
    ticks: u64,
    armed: u64,
    strays: u64,
    once: u64,
}

fn at(went: Went) -> usize {
    let all = [
        Went::Pending,
        Went::Continue,
        Went::Break,
        Went::Closed,
        Went::TimedOut,
        Went::Stuck,
        Went::Unsupported,
        Went::Failed,
    ];
    all.iter().position(|one| *one == went).unwrap_or_default()
}

/// Run `ops` up to each of its lengths on a session and on the model, then
/// close both, with `tail` while the close is pending. Returns the first
/// disagreement. `doing` is kept at the length and the operation in hand.
fn run<P: Runs>(
    setup: Setup,
    ops: &[Op],
    tail: &[Op],
    reached: &mut Reached,
    doing: &Cell<(usize, usize)>,
) -> Result<(), String>
where
    P::Up: Send,
{
    for cut in 0..=ops.len() {
        let clock = Manual::capped(READS);
        let (mut real, mut model) = (Real::<P>::new(setup, &clock), Model::new(setup));
        let check = |real: &Real<'_, P>, model: &Model, what: String, went, want| {
            let differs = real.differs(model);
            let broke = real.broke();
            match went == want && differs.is_none() && broke.is_none() {
                true => Ok(()),
                false => Err(format!(
                    "{what}: {went:?}, want {want:?}; {broke:?}\n{}",
                    differs.unwrap_or_default()
                )),
            }
        };
        for (step, op) in ops.iter().take(cut).enumerate() {
            doing.set((cut, step));
            let (spent, edge) = (model.spent(), real.edge());
            let (went, want) = (real.apply(*op), model.apply(*op));
            check(
                &real,
                &model,
                format!("cut {cut}, op {step} {op:?}"),
                went,
                want,
            )?;
            // Nothing is handed over once a close's bound is spent.
            if spent && real.edge() != edge {
                return Err(format!(
                    "cut {cut}, op {step} {op:?}: handed over past the bound"
                ));
            }
            reached.ops += 1;
            reached.spent += u64::from(spent);
            reached.armed += u64::from(model.timer().is_some());
            reached.strays += u64::from(*op == Op::Stray && setup.kind != Kind::Plain);
            let turned = went.filter(|_| *op == Op::Turn);
            if let Some(count) = turned.and_then(|went| reached.turns.get_mut(at(went))) {
                *count += 1;
            }
        }
        let (mut went, mut polls) = (Went::Pending, 0);
        for op in std::iter::once(None).chain(tail.iter().copied().map(Some)) {
            doing.set((cut, cut + polls));
            let (spent, edge) = (model.spent(), real.edge());
            if let Some(op) = op {
                real.apply(op);
                model.apply(op);
            }
            let want = model.close();
            went = real.close();
            check(
                &real,
                &model,
                format!("cut {cut}, close after {op:?}"),
                Some(went),
                Some(want),
            )?;
            if spent && real.edge() != edge {
                return Err(format!(
                    "cut {cut}, close after {op:?}: handed over past the bound"
                ));
            }
            polls += 1;
            if went != Went::Pending {
                break;
            }
        }
        reached.runs += 1;
        reached.late += u64::from(polls > 1 && went == Went::Closed);
        reached.datagrams += model.sent_datagrams as u64;
        reached.ticks += model.seen.iter().filter(|saw| **saw == Saw::Tick).count() as u64;
        reached.once += u64::from(setup.once.is_some());
        if let Some(count) = reached.closes.get_mut(at(went)) {
            *count += 1;
        }
        if went == Went::Pending {
            // Dropping the close drops the link, and starts no orderly end.
            let edge = real.edge();
            real.apply(Op::Abort);
            model.apply(Op::Abort);
            reached.dropped += 1;
            check(
                &real,
                &model,
                format!("cut {cut}, close dropped"),
                None,
                None,
            )?;
            if real.edge() != edge || real.memory.links() > 0 {
                return Err(format!("cut {cut}: a dropped close handed something over"));
            }
        }
    }
    Ok(())
}

#[test]
fn a_session_agrees_with_the_model_of_its_ending_on_generated_sequences() {
    let mut reached = Reached::default();
    for seed in 0..crate::kit::sequences("ENDING_SEQUENCES", 6000) {
        let (setup, ops, tail) = sequence(seed, 12);
        let what = || format!("seed {seed}, {setup:?}\nops {ops:?}\ntail {tail:?}\n");
        // A panic of the session, or of a clock read too often, is this seed's failure too.
        let at = Cell::new((0, 0));
        let stopped = || {
            let (cut, op) = at.get();
            format!(
                "{}cut {cut}, at op {op} (past the cut: of the tail)",
                what()
            )
        };
        let ran = located(stopped, || match setup.kind {
            Kind::Plain => run::<Downlink<Do>>(setup, &ops, &tail, &mut reached, &at),
            Kind::Datagrams => run::<Grams>(setup, &ops, &tail, &mut reached, &at),
            _ => run::<Wire>(setup, &ops, &tail, &mut reached, &at),
        });
        if let Err(differs) = ran {
            panic!("{}{differs}", what());
        }
    }
    println!("MEASURE kit ending_model {reached:?}");
    // Every way a close and a turn can go was reached, and so were a late settlement and a spent bound.
    // A close is never `Stuck`: only its own bound applies. A turn never returns the machine.
    let closes = [
        Went::Pending,
        Went::Closed,
        Went::TimedOut,
        Went::Unsupported,
        Went::Failed,
    ];
    let closed = |went: &Went| {
        reached
            .closes
            .get(at(*went))
            .is_some_and(|count| *count > 0)
    };
    assert!(closes.iter().all(closed), "{reached:?}");
    let turned = |(went, count): (usize, &u64)| (went == at(Went::Closed)) != (*count > 0);
    assert!(reached.turns.iter().enumerate().all(turned), "{reached:?}");
    assert_eq!(reached.closes.get(at(Went::Stuck)), Some(&0), "{reached:?}");
    assert!(
        reached.late > 0 && reached.dropped > 0 && reached.spent > 0,
        "{reached:?}"
    );
    // So were datagrams, ticks, a timer left armed, dropped inputs and a reply of one frame.
    let more = [
        reached.datagrams,
        reached.ticks,
        reached.armed,
        reached.strays,
        reached.once,
    ];
    assert!(more.iter().all(|count| *count > 0), "{reached:?}");
    // The sequences seldom set a deadline back to the time it ticked at: it moved, and ticks again.
    let tick = |secs| Do {
        tick: Some(std::time::Duration::from_secs(secs)),
        ..Do::default()
    };
    let [now, later, back] = [0, 1, 0].map(|secs| Op::Command(tick(secs)));
    let ops = [now, Op::Turn, Op::Turn, later, back, Op::Turn];
    let clock = Manual::capped(READS);
    let (real, ..) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    assert_eq!(real.seen.iter().filter(|saw| **saw == Saw::Tick).count(), 2);
    // A probe sets no deadline back to a time already past, so it is set here: one a frame was
    // stepped past, that the step moved and that came back, ticks after the next frame.
    let [moves, stays] = [tick(4), Do::default()].map(Op::Deliver);
    let late = Op::Advance(std::time::Duration::from_secs(5));
    let clock = Manual::capped(READS);
    // The first turn opens the link.
    let ops = [now, late, moves, stays, Op::Turn, Op::Turn];
    let (mut real, mut model, _) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    model.deadline = Some(std::time::Duration::ZERO);
    if let Some(session) = &mut real.session {
        session.machine.deadline = model.deadline;
    }
    for saw in [Saw::Frame, Saw::Tick] {
        assert_eq!(real.apply(Op::Turn), model.apply(Op::Turn));
        assert_eq!((real.differs(&model), real.seen.last()), (None, Some(&saw)));
    }
}

/// The step that leaves: a reliable frame, a close with a status, `Break`.
const LEAVE: Do = Do {
    reliable: 1,
    expirable: 0,
    side: false,
    datagrams: 0,
    tick: None,
    finish: false,
    close: Some(Some(7)),
    slow: std::time::Duration::ZERO,
    flow: Flow::Break,
};

/// Run `ops` on a session of `setup` and on the model, and give both back with what the calls returned.
fn pinned<'c, P: Runs>(
    setup: Setup,
    clock: &'c Manual,
    ops: &[Op],
) -> (Real<'c, P>, Model, Vec<Went>)
where
    P::Up: Send,
{
    let (mut real, mut model, mut calls) =
        (Real::<P>::new(setup, clock), Model::new(setup), Vec::new());
    for op in ops {
        let (went, want) = (real.apply(*op), model.apply(*op));
        assert_eq!(went, want, "{op:?}");
        assert_eq!(real.differs(&model), None, "{op:?}");
        calls.extend(went);
    }
    (real, model, calls)
}

#[test]
fn a_close_the_ending_step_asked_for_is_under_its_bound_from_that_step() {
    // A bound of zero is spent as the close begins: nothing is handed over, by any way of ending.
    let zero = Setup {
        stuck: Some(std::time::Duration::ZERO),
        ..Setup::open(Kind::Lanes)
    };
    let stay = Do {
        flow: Flow::Continue,
        reliable: 0,
        ..LEAVE
    };
    for plan in [LEAVE, stay] {
        let clock = Manual::capped(READS);
        let ops = [Op::Turn, Op::Deliver(plan), Op::Turn];
        let (mut real, _, calls) = pinned::<Wire>(zero, &clock, &ops);
        assert_eq!(calls, [Went::Continue, Went::TimedOut]);
        assert_eq!(real.edge(), (Vec::new(), 0, None));
        assert_eq!((real.memory.links(), real.close()), (0, Went::Unsupported));
    }
    // A close begun by a command while the link opens, whose bound passes in the step given `Opened`.
    let slow = Do {
        slow: std::time::Duration::from_secs(10),
        ..LEAVE
    };
    let dialing = Setup {
        opens: None,
        opened: slow,
        ..Setup::open(Kind::Lanes)
    };
    let asks = Do {
        flow: Flow::Continue,
        ..LEAVE
    };
    let clock = Manual::capped(READS);
    let ops = [Op::Command(asks), Op::Turn, Op::Opens(true), Op::Turn];
    let (real, _, calls) = pinned::<Wire>(dialing, &clock, &ops);
    assert_eq!(calls, [Went::Continue, Went::Pending, Went::TimedOut]);
    assert_eq!(
        (real.edge(), real.memory.links()),
        ((Vec::new(), 0, None), 0)
    );
    // The owner's close of a session whose machine began one is under the bound that began then.
    let clock = Manual::capped(READS);
    let ops = [Op::Turn, Op::Settles(false), Op::Deliver(LEAVE), Op::Turn];
    let (mut real, _, calls) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    assert_eq!(calls, [Went::Continue, Went::Break]);
    real.apply(Op::Settles(true));
    real.apply(Op::Advance(std::time::Duration::from_secs(10)));
    assert_eq!(real.close(), Went::TimedOut);
    assert_eq!(real.edge(), (vec![(false, false)], 0, None));
}

#[test]
fn a_close_status_the_link_cannot_carry_is_refused_and_no_later_close_succeeds() {
    // A plain reply has nowhere to put a status; without one its close settles at once.
    for (close, turn, later) in [
        (Some(7), Went::Unsupported, Went::Unsupported),
        (None, Went::Break, Went::Closed),
    ] {
        let leave = Do {
            close: Some(close),
            ..LEAVE
        };
        let clock = Manual::capped(READS);
        let ops = [Op::Turn, Op::Deliver(leave), Op::Turn];
        let (mut real, _, calls) = pinned::<Downlink<Do>>(Setup::open(Kind::Plain), &clock, &ops);
        assert_eq!(calls, [Went::Continue, turn]);
        assert_eq!((real.memory.links(), real.close()), (0, later));
    }
    let clock = Manual::capped(READS);
    let (mut real, ..) = pinned::<Downlink<Do>>(Setup::open(Kind::Plain), &clock, &[Op::Turn]);
    assert_eq!(real.close(), Went::Closed);
    // An edge that refuses the status after it took the last frame: the link is dropped unsettled.
    let refuses = Setup {
        refuses: true,
        ..Setup::open(Kind::Lanes)
    };
    let clock = Manual::capped(READS);
    let ops = [Op::Turn, Op::Deliver(LEAVE), Op::Turn];
    let (mut real, _, calls) = pinned::<Wire>(refuses, &clock, &ops);
    assert_eq!(calls, [Went::Continue, Went::Unsupported]);
    assert_eq!(real.edge(), (vec![(false, false)], 0, None));
    assert_eq!(real.close(), Went::Unsupported);
    // So is a link aborted after the edge took a frame, and one whose read failed.
    for end in [Op::Abort, Op::Cut] {
        let stay = Do {
            close: None,
            flow: Flow::Continue,
            ..LEAVE
        };
        let clock = Manual::capped(READS);
        let ops = [Op::Turn, Op::Deliver(stay), Op::Turn, end, Op::Turn];
        let (mut real, ..) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
        assert_eq!((real.edge().0.len(), real.memory.links()), (1, 0));
        assert_eq!(real.close(), Went::Unsupported);
    }
    // A dial that never opened closes with success only when nothing is owed.
    for (owed, later) in [(Do::default(), Went::Closed), (LEAVE, Went::Unsupported)] {
        let failed = Setup {
            opens: Some(false),
            ..Setup::open(Kind::Lanes)
        };
        let clock = Manual::capped(READS);
        let asks = Do {
            flow: Flow::Continue,
            ..owed
        };
        let (mut real, ..) = pinned::<Wire>(failed, &clock, &[Op::Command(asks), Op::Turn]);
        assert_eq!(real.close(), later);
    }
}

#[test]
fn a_folded_sink_is_handed_nothing_after_its_close_status() {
    // The status is taken and the sink's shutdown is pending; then a command queues a reliable frame.
    let asks = Do {
        reliable: 0,
        flow: Flow::Continue,
        ..LEAVE
    };
    let sends = Do {
        close: None,
        flow: Flow::Continue,
        ..LEAVE
    };
    let ops = [
        Op::Turn,
        Op::Settles(false),
        Op::Command(asks),
        Op::Turn,
        Op::Command(sends),
        Op::Turn,
    ];
    let clock = Manual::capped(READS);
    let (mut real, _, calls) = pinned::<Wire>(Setup::open(Kind::Folded), &clock, &ops);
    let went = [
        Went::Continue,
        Went::Continue,
        Went::Pending,
        Went::Continue,
        Went::Unsupported,
    ];
    assert_eq!(calls, went);
    // The frame never reached the sink, which was asked nothing after its status.
    assert_eq!(real.edge(), (Vec::new(), 0, Some(Some(7))));
    assert!(!real.memory.script().late);
    assert_eq!((real.memory.links(), real.close()), (0, Went::Unsupported));
    // Without the frame, a shutdown that is pending is only polled again, and settles.
    let clock = Manual::capped(READS);
    let (mut real, ..) = pinned::<Wire>(
        Setup::open(Kind::Folded),
        &clock,
        ops.get(..4).unwrap_or_default(),
    );
    for _ in 0..3 {
        assert_eq!(real.apply(Op::Turn), Some(Went::Pending));
    }
    real.apply(Op::Settles(true));
    real.apply(Op::Closes(None));
    assert_eq!(real.apply(Op::Turn), Some(Went::Break));
    assert!(!real.memory.script().late);
    assert_eq!(real.edge(), (Vec::new(), 0, Some(Some(7))));
}

#[test]
fn a_close_waits_for_the_flush_of_what_the_edge_took_under_its_bound() {
    let stay = Do {
        close: None,
        flow: Flow::Continue,
        ..LEAVE
    };
    for kind in [Kind::Lanes, Kind::Folded] {
        // The edge took a frame and its flush is pending: the shutdown is not asked for.
        let ops = [Op::Turn, Op::Flushes(false), Op::Deliver(stay), Op::Turn];
        let clock = Manual::capped(READS);
        let (mut real, mut model, _) = pinned::<Wire>(Setup::open(kind), &clock, &ops);
        for _ in 0..3 {
            assert_eq!(
                (real.close(), model.close()),
                (Went::Pending, Went::Pending)
            );
            assert_eq!(real.edge(), (vec![(false, false)], 0, None), "{kind:?}");
        }
        // Once the flush returns, the close goes on and settles.
        real.apply(Op::Flushes(true));
        real.apply(Op::Closes(None));
        assert_eq!(real.close(), Went::Closed, "{kind:?}");
        assert_eq!(real.edge(), (vec![(false, false)], 0, Some(None)));
        // A flush that never returns is the close's bound, and no shutdown was asked for.
        let clock = Manual::capped(READS);
        let (mut real, mut model, _) = pinned::<Wire>(Setup::open(kind), &clock, &ops);
        assert_eq!(
            (real.close(), model.close()),
            (Went::Pending, Went::Pending)
        );
        let late = Op::Advance(std::time::Duration::from_secs(10));
        real.apply(late);
        model.apply(late);
        assert_eq!(
            (real.close(), model.close()),
            (Went::TimedOut, Went::TimedOut)
        );
        assert_eq!(real.edge(), (vec![(false, false)], 0, None), "{kind:?}");
        assert_eq!(real.memory.links(), 0);
    }
}

#[test]
fn a_link_that_was_given_open_is_dropped_by_an_abort_before_its_first_turn() {
    // An accepted link is open before the machine hears of it: letting go of it is no orderly end.
    for kind in [Kind::Lanes, Kind::Folded, Kind::Plain] {
        let accepted = Setup {
            accepted: true,
            ..Setup::open(kind)
        };
        let clock = Manual::capped(READS);
        let closed = match kind {
            Kind::Plain => {
                let (mut real, ..) = pinned::<Downlink<Do>>(accepted, &clock, &[Op::Abort]);
                (real.memory.links(), real.close(), real.edge())
            }
            _ => {
                let (mut real, ..) = pinned::<Wire>(accepted, &clock, &[Op::Abort]);
                (real.memory.links(), real.close(), real.edge())
            }
        };
        let untouched = (Vec::new(), 0, None);
        assert_eq!(closed, (0, Went::Unsupported, untouched), "{kind:?}");
    }
    // It still opens for its machine at the first turn, and closes in order without one.
    let accepted = Setup {
        accepted: true,
        ..Setup::open(Kind::Lanes)
    };
    let clock = Manual::capped(READS);
    let (real, _, calls) = pinned::<Wire>(accepted, &clock, &[Op::Turn]);
    assert_eq!(
        (calls, real.seen.as_slice()),
        (vec![Went::Continue], [Saw::Opened].as_slice())
    );
    let (mut real, ..) = pinned::<Wire>(accepted, &clock, &[]);
    assert_eq!((real.close(), real.edge().2), (Went::Closed, Some(None)));
    assert!(real.seen.is_empty());
    // A dial that is still pending never opened: with nothing owed, its close is a success.
    let dialing = Setup {
        opens: None,
        ..Setup::open(Kind::Lanes)
    };
    let (mut real, ..) = pinned::<Wire>(dialing, &clock, &[Op::Abort]);
    assert_eq!((real.memory.links(), real.close()), (0, Went::Closed));
}

#[test]
fn a_datagram_the_ending_step_queued_alone_is_handed_over() {
    // Nothing but a datagram waits for the edge when the step returns `Break` on a live link.
    let only = Do {
        datagrams: 1,
        flow: Flow::Break,
        ..Do::default()
    };
    let clock = Manual::capped(READS);
    let ops = [Op::Turn, Op::Deliver(only), Op::Turn];
    let (real, model, calls) = pinned::<Grams>(Setup::open(Kind::Datagrams), &clock, &ops);
    assert_eq!(calls, [Went::Continue, Went::Break]);
    let taken = real.memory.script().datagrams.len();
    assert_eq!((taken, model.sent_datagrams), (1, 1));
    assert_eq!(real.edge(), (Vec::new(), 0, None));
}

#[test]
fn a_turn_that_is_pending_holds_one_timer_for_the_earliest_time_it_must_look_again() {
    let sends = Do {
        close: None,
        flow: Flow::Continue,
        ..LEAVE
    };
    let asks = Do {
        reliable: 0,
        flow: Flow::Continue,
        ..LEAVE
    };
    let sec = std::time::Duration::from_secs(1);
    let clock = Manual::capped(READS);
    // Nothing queued and no deadline: no timer.
    let (mut real, mut model, _) =
        pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &[Op::Turn, Op::Turn]);
    assert_eq!(clock.timers(), []);
    let mut both = |op| {
        let (went, want) = (real.apply(op), model.apply(op));
        assert_eq!((went, real.differs(&model)), (want, None), "{op:?}");
        clock.timers()
    };
    // A reliable frame the edge does not take: its lane's stuck deadline, ten seconds on.
    both(Op::Block(false));
    both(Op::Advance(2 * sec));
    both(Op::Command(sends));
    assert_eq!(both(Op::Turn), [12 * sec]);
    // A close in progress replaces it with the close's bound once the earlier timer fired.
    both(Op::Advance(3 * sec));
    both(Op::Command(asks));
    assert_eq!(both(Op::Turn), [12 * sec]);
    both(Op::Advance(7 * sec));
    assert_eq!(both(Op::Turn), [15 * sec]);
    // A machine's deadline before it is the earliest.
    let waits = Do {
        tick: Some(sec),
        ..Do::default()
    };
    both(Op::Command(waits));
    assert_eq!(both(Op::Turn), [13 * sec]);
}

#[test]
fn a_refusal_at_readiness_waits_for_what_an_edge_that_knows_of_its_end_still_holds() {
    let says = Do {
        reliable: 1,
        ..Do::default()
    };
    let held = [Op::Deliver(Do::default()), Op::Deliver(Do::default())];
    let begun = [Op::Turn, Op::Command(says), held[0], held[1], Op::Ends];
    // A session that reads is told both frames in order, then ends with the refusal of its own.
    let clock = Manual::capped(READS);
    let ops = [&begun[..], &[Op::Turn; 3]].concat();
    let (real, model, calls) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    let told = [Went::Continue, Went::Continue];
    assert_eq!(
        calls,
        [&told[..], &[Went::Continue, Went::Failed, Went::Break]].concat()
    );
    assert_eq!(
        real.seen,
        [Saw::Opened, Saw::Command, Saw::Frame, Saw::Frame]
    );
    assert_eq!(
        (model.seen, real.edge()),
        (real.seen, (Vec::new(), 0, None))
    );
    // A close reads nothing: it has the refusal at once, whatever its bound.
    for stuck in [Limits::default().stuck, None] {
        let (clock, setup) = (Manual::capped(READS), Setup::open(Kind::Lanes));
        let (mut real, mut model, _) = pinned::<Wire>(Setup { stuck, ..setup }, &clock, &begun);
        assert_eq!((real.close(), model.close()), (Went::Failed, Went::Failed));
        assert_eq!(
            (real.seen, clock.now()),
            (vec![Saw::Opened, Saw::Command], std::time::Duration::ZERO)
        );
    }
    // A step that ends the session reads no more either: its hand-over has the refusal.
    let last = Do {
        flow: Flow::Break,
        ..Do::default()
    };
    let clock = Manual::capped(READS);
    let ops = [
        Op::Turn,
        Op::Command(says),
        Op::Deliver(last),
        held[0],
        Op::Ends,
        Op::Turn,
    ];
    let (real, _, calls) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    assert_eq!((calls.last(), real.seen.len()), (Some(&Went::Failed), 3));
    // A folded link learns of its end by reading it: nothing changes for it.
    let clock = Manual::capped(READS);
    let ops = [&begun[..], &[Op::Turn; 2]].concat();
    let (real, _, calls) = pinned::<Wire>(Setup::open(Kind::Folded), &clock, &ops);
    assert_eq!(calls.get(2..), Some(&[Went::Continue, Went::Continue][..]));
    assert_eq!(real.edge(), (vec![(false, false)], 0, None));
}

#[test]
fn a_refusal_that_waited_for_what_the_edge_held_outlives_the_frame_it_was_for() {
    let says = Do {
        expirable: 1,
        ..Do::default()
    };
    let asks = Do {
        close: Some(None),
        ..Do::default()
    };
    let held = Op::Deliver(Do::default());
    let begun = [Op::Turn, Op::Command(says), held];
    // The turn reads one frame and leaves the refusal for the next: a close drops the frame it was for.
    let clock = Manual::capped(READS);
    let ops = [&begun[..], &[held, Op::Ends, Op::Turn]].concat();
    let (mut real, mut model, calls) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    assert_eq!(calls.last(), Some(&Went::Continue));
    assert_eq!((real.close(), model.close()), (Went::Failed, Went::Failed));
    assert_eq!(real.seen.len(), 3);
    // So does the close a step asks for, in the hand-over after that step.
    let clock = Manual::capped(READS);
    let ops = [
        &begun[..],
        &[Op::Deliver(asks), held, Op::Ends, Op::Turn, Op::Turn],
    ]
    .concat();
    let (real, _, calls) = pinned::<Wire>(Setup::open(Kind::Lanes), &clock, &ops);
    assert_eq!(calls.get(2..), Some(&[Went::Continue, Went::Failed][..]));
    assert_eq!(real.edge(), (Vec::new(), 0, None));
}
