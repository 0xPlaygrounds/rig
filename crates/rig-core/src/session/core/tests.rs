//! Plain calls of the core: no executor, no waker, no `Context`. A fake
//! edge answers each act from a script and records it with the time, so a
//! rule is checked on what was asked of the edge and when.

use std::collections::VecDeque;
use std::time::Duration;

use super::*;
use crate::error::LinkError;
use crate::link::{Datagrams, Lane};
use crate::session::close::Closing;
use crate::session::units::leak;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum L {
    Main,
    Side,
}

impl Lane for L {
    const MAIN: Self = L::Main;
}

struct Wire2;

impl Protocol for Wire2 {
    type Dial = ();
    type Up = u8;
    type Down = u8;
    type Lane = L;
    type Mode = Datagrams;

    fn size(_frame: &u8) -> usize {
        1
    }
}

fn secs(at: u64) -> Duration {
    Duration::from_secs(at)
}

fn at(time: u64) -> At {
    At::of(secs(time))
}

/// What one step of the test machine does.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct Do {
    reliable: u8,
    /// An expirable frame on the side lane, and when it expires.
    expirable: Option<u64>,
    datagram: bool,
    finish: bool,
    close: Option<Option<u64>>,
    /// The deadline it sets.
    deadline: Option<Option<u64>>,
    ends: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Saw {
    Opened,
    Frame(u8),
    Other,
    Closed,
    Failed,
    Tick(u64),
    Command,
}

#[derive(Default)]
struct Plan {
    /// What the next steps do, then nothing.
    todo: VecDeque<Do>,
    seen: Vec<Saw>,
    deadline: Option<u64>,
    /// Whether a close was asked for, and whether the first to ask gave a status.
    asked: bool,
    status: bool,
}

impl Machine for Plan {
    type Link = Wire2;
    type Command = Do;
    type Event = ();

    fn step(
        &mut self,
        now: Duration,
        input: Input<Do, Wire2>,
        out: &mut Tx<Wire2, ()>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let (saw, todo) = match input {
            Input::Opened(_) => (Saw::Opened, None),
            Input::Frame(_, frame) => (Saw::Frame(frame), None),
            Input::Datagram(_) | Input::Lane(..) => (Saw::Other, None),
            Input::Closed(_) => (Saw::Closed, None),
            Input::Failed(_) => (Saw::Failed, None),
            Input::Tick => (Saw::Tick(now.as_secs()), None),
            Input::Command(todo) => (Saw::Command, Some(todo)),
        };
        self.seen.push(saw);
        let todo = todo.or_else(|| self.todo.pop_front()).unwrap_or_default();
        for _ in 0..todo.reliable {
            out.send(L::Main, 7)?;
        }
        if let Some(until) = todo.expirable {
            out.send_until(L::Side, 9, secs(until))?;
        }
        if todo.datagram {
            out.datagram(3);
        }
        if todo.finish {
            out.finish(L::Main)?;
        }
        if let Some(status) = todo.close {
            let first = !std::mem::replace(&mut self.asked, true);
            self.status |= first && status.is_some();
            out.close(status.map(|code| Close::new(code, "")));
        }
        self.deadline = todo.deadline.unwrap_or(self.deadline);
        Ok(match todo.ends {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        })
    }

    fn deadline(&self) -> Option<Duration> {
        self.deadline.map(secs)
    }
}

/// The handles of the fake edge: a dial that says whether it was given
/// open, and a timer that is the time it fires at.
struct Fake;

impl Edge for Fake {
    type Dial = bool;
    type Plain = ();
    type Full = ();
    type Sleep = At;

    fn accepted(dial: &bool) -> bool {
        *dial
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Opens {
    Never,
    Plain,
    Full,
    Fails,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Settles {
    Never,
    Now,
    Fails,
}

/// One act the edge was asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Did {
    Dial,
    Read,
    Ready,
    Send,
    Datagram,
    End,
    Flush,
    Shut,
    Arm(u64),
    Sleep,
}

/// The scripted edge, and what was asked of it.
struct World {
    now: u64,
    opens: Opens,
    inbound: VecDeque<Recv<u8, L>>,
    cut: bool,
    blocked: bool,
    /// A lane whose readiness is refused: the edge knows of its end, and holds what was not read.
    refuses: Option<L>,
    /// How long a readiness poll takes.
    slow: u64,
    /// How long a send or a shutdown takes.
    takes: u64,
    flushes: bool,
    settles: Settles,
    trace: Vec<(u64, Did)>,
    woken: usize,
    sent: usize,
    /// What the edge is: set when the dial completed.
    opened: Option<Opens>,
    unflushed: bool,
    settled: bool,
    over: bool,
    // What must never be seen.
    redialed: bool,
    overread: bool,
    dirty_shut: bool,
    late: bool,
    after_settled: bool,
    spun: bool,
}

impl World {
    fn new() -> Self {
        Self {
            now: 0,
            opens: Opens::Never,
            inbound: VecDeque::new(),
            cut: false,
            blocked: false,
            refuses: None,
            slow: 0,
            takes: 0,
            flushes: true,
            settles: Settles::Now,
            trace: Vec::new(),
            woken: 0,
            sent: 0,
            opened: None,
            unflushed: false,
            settled: false,
            over: false,
            redialed: false,
            overread: false,
            dirty_shut: false,
            late: false,
            after_settled: false,
            spun: false,
        }
    }

    fn count(&self, did: Did) -> usize {
        self.trace.iter().filter(|(_, was)| *was == did).count()
    }

    fn broke(&self) -> Option<&'static str> {
        [
            (self.redialed, "a dial that completed was polled again"),
            (self.overread, "a link was read after its end"),
            (self.dirty_shut, "a shutdown was asked for before the flush"),
            (self.late, "a close's link was acted on past its bound"),
            (
                self.after_settled,
                "a link was acted on after its shutdown settled",
            ),
            (self.spun, "a poll does not return"),
        ]
        .into_iter()
        .find_map(|(broke, what)| broke.then_some(what))
    }
}

struct Sess {
    machine: Plan,
    tx: Tx<Wire2, ()>,
    phase: Phase<Fake>,
    timer: Option<(At, At)>,
    ticks: Ticks,
}

impl Sess {
    fn core(&mut self) -> Core<'_, Plan, Fake> {
        Core {
            machine: &mut self.machine,
            tx: &mut self.tx,
            phase: &mut self.phase,
            timer: &mut self.timer,
            ticks: &mut self.ticks,
        }
    }

    fn gone(&self) -> Option<Gone> {
        match &self.phase {
            Phase::Live(..) => None,
            Phase::Gone(gone) => Some(*gone),
        }
    }

    fn timer(&self) -> Option<u64> {
        self.timer.as_ref().map(|(at, _)| at.get().as_secs())
    }
}

enum Out {
    Turn(Poll<Result<ControlFlow<()>, ProviderError>>),
    Closed(Poll<Result<Settled, ProviderError>>),
}

/// The acts one poll may take before it counts as a spin.
const CAP: usize = 2_000;

/// Perform what the core says on the fake edge, as the real driver does on a real one.
fn drive(s: &mut Sess, w: &mut World, mut resume: Resume<Wire2, Fake>) -> Out {
    for _ in 0..CAP {
        let now = at(w.now);
        let bound = s.tx.close.bound(s.tx.lanes.limits.stuck);
        let before = w.trace.len();
        resume = match s.core().advance(now, resume) {
            Act::Return(turn) => return Out::Turn(turn),
            Act::Closed(closed) => return Out::Closed(closed),
            Act::Dial(dial, then) => {
                w.trace.push((w.now, Did::Dial));
                w.redialed |= w.opened.is_some();
                let dialed = match w.opens {
                    Opens::Never => Dialed::Pending(dial),
                    Opens::Plain => Dialed::Opened(Open::Plain(()), LinkMeta::default()),
                    Opens::Full => Dialed::Opened(Open::Full(()), LinkMeta::default()),
                    Opens::Fails => Dialed::Failed(ProviderError::Truncated),
                };
                w.opened = (w.opens != Opens::Never).then_some(w.opens);
                Resume::Dialed(then, dialed)
            }
            Act::Read(_, then) => {
                w.trace.push((w.now, Did::Read));
                w.overread |= w.over;
                let next = match w.inbound.pop_front() {
                    Some(next) => {
                        w.over |= matches!(next, Recv::Closed(_));
                        Poll::Ready(Ok(next))
                    }
                    None if std::mem::take(&mut w.cut) => {
                        w.over = true;
                        Poll::Ready(Err(ProviderError::Truncated))
                    }
                    None => Poll::Pending,
                };
                Resume::Read(then, next)
            }
            Act::Ready(_, lane, then) => {
                w.trace.push((w.now, Did::Ready));
                w.now += w.slow;
                let ready = match w.blocked {
                    _ if w.refuses == Some(lane) => Poll::Ready(Err(ProviderError::Truncated)),
                    true => Poll::Pending,
                    false => Poll::Ready(Ok(())),
                };
                Resume::Ready(then, ready, !w.inbound.is_empty())
            }
            Act::Send(_, _, frame, then) => {
                w.trace.push((w.now, Did::Send));
                w.now += w.takes;
                let _frame: u8 = frame.taken();
                (w.sent, w.unflushed) = (w.sent + 1, true);
                Resume::Sent(then, Ok(()))
            }
            Act::Datagram(_, _, then) => {
                w.trace.push((w.now, Did::Datagram));
                Resume::Posted(then, Ok(Sent::Taken))
            }
            Act::End(_, _, _, then) => {
                w.trace.push((w.now, Did::End));
                Resume::Ended(then, Ok(()))
            }
            Act::Flush(_, then) => {
                w.trace.push((w.now, Did::Flush));
                let flushed = match w.flushes {
                    true => {
                        w.unflushed = false;
                        Poll::Ready(Ok(()))
                    }
                    false => Poll::Pending,
                };
                Resume::Flushed(then, flushed)
            }
            Act::Shut(_, _, then) => {
                w.trace.push((w.now, Did::Shut));
                w.now += w.takes;
                w.dirty_shut |= w.unflushed;
                let shut = match w.settles {
                    Settles::Never => Poll::Pending,
                    Settles::Now => {
                        w.settled = true;
                        Poll::Ready(Ok(()))
                    }
                    Settles::Fails => Poll::Ready(Err(ProviderError::Truncated)),
                };
                Resume::Shut(then, shut)
            }
            Act::Arm(at, then) => {
                w.trace.push((w.now, Did::Arm(at.get().as_secs())));
                Resume::Armed(then, at)
            }
            Act::Sleep(at, then) => {
                w.trace.push((w.now, Did::Sleep));
                let slept = match now >= *at {
                    true => Poll::Ready(()),
                    false => Poll::Pending,
                };
                Resume::Slept(then, slept)
            }
            Act::Now(then) => Resume::Now(then),
            Act::Wake(then) => {
                w.woken += 1;
                Resume::Woken(then)
            }
        };
        // What was just performed: an act on the link, or not.
        let did = w.trace.get(before).map(|(_, did)| *did);
        let on_link = did.is_some_and(|did| match did {
            Did::Ready | Did::Send | Did::Datagram | Did::End | Did::Flush | Did::Shut => true,
            Did::Dial | Did::Read | Did::Arm(_) | Did::Sleep => false,
        });
        w.late |= on_link && bound.is_some_and(|bound| now >= bound);
        w.after_settled |= on_link && w.settled && did != Some(Did::Shut);
    }
    w.spun = true;
    Out::Turn(Poll::Pending)
}

fn turn(s: &mut Sess, w: &mut World) -> Poll<Result<ControlFlow<()>, ProviderError>> {
    match drive(s, w, Resume::Turn) {
        Out::Turn(turn) => turn,
        Out::Closed(ended) => ended.map_ok(|_| ControlFlow::Break(())),
    }
}

/// One poll of a close. `None`: the core answered it as a turn.
fn close(s: &mut Sess, w: &mut World) -> Option<Poll<Result<Settled, ProviderError>>> {
    match drive(s, w, Resume::Close) {
        Out::Closed(closed) => Some(closed),
        Out::Turn(_) => None,
    }
}

/// A session over `wire`, and the edge it stands for.
fn open(wire: Wire<Fake>, stuck: Option<u64>, budget: usize) -> (Sess, World) {
    let mut world = World::new();
    world.opened = match wire {
        Wire::Opening(_) => None,
        Wire::Plain(()) => Some(Opens::Plain),
        Wire::Full(()) => Some(Opens::Full),
    };
    let mut tx = Tx::default();
    tx.lanes.limits.stuck = stuck.map(secs);
    tx.lanes.limits.budget = budget;
    let session = Sess {
        machine: Plan::default(),
        tx,
        phase: Phase::Live(Stage::Running, wire),
        timer: None,
        ticks: Ticks::default(),
    };
    (session, world)
}

const CONTINUE: Poll<Result<ControlFlow<()>, ProviderError>> =
    Poll::Ready(Ok(ControlFlow::Continue(())));
const BROKE: Poll<Result<ControlFlow<()>, ProviderError>> = Poll::Ready(Ok(ControlFlow::Break(())));

fn is(
    turn: &Poll<Result<ControlFlow<()>, ProviderError>>,
    want: &Poll<Result<ControlFlow<()>, ProviderError>>,
) -> bool {
    match (turn, want) {
        (Poll::Pending, Poll::Pending) => true,
        (Poll::Ready(Ok(flow)), Poll::Ready(Ok(want))) => flow == want,
        _ => false,
    }
}

fn timed_out(turn: &Poll<Result<ControlFlow<()>, ProviderError>>) -> bool {
    matches!(
        turn,
        Poll::Ready(Err(ProviderError::Link(LinkError::CloseTimedOut(_))))
    )
}

#[test]
fn a_tick_comes_once_the_time_reaches_the_deadline_and_once_for_each_deadline() {
    for deadline in 0..6 {
        for now in 0..8 {
            let (mut s, mut w) = open(Wire::Plain(()), None, 64);
            (s.machine.deadline, w.now) = (Some(deadline), now);
            let first = turn(&mut s, &mut w);
            let what = format!("deadline {deadline} at {now}: {first:?}, {:?}", w.trace);
            match now >= deadline {
                true => {
                    assert!(is(&first, &CONTINUE), "{what}");
                    assert_eq!(s.machine.seen, [Saw::Tick(now)], "{what}");
                    // The deadline did not move: it gets no second tick, and no timer.
                    assert!(is(&turn(&mut s, &mut w), &Poll::Pending), "{what}");
                    assert_eq!((s.machine.seen.len(), s.timer()), (1, None), "{what}");
                }
                false => {
                    assert!(is(&first, &Poll::Pending), "{what}");
                    let held = (s.machine.seen.len(), s.timer());
                    assert_eq!(held, (0, Some(deadline)), "{what}");
                }
            }
            assert_eq!(w.broke(), None, "{what}");
        }
    }
    // A deadline that moved and came back to a time that ticked has moved: it ticks again.
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    w.now = 5;
    let to = |deadline| Do {
        deadline: Some(deadline),
        ..Do::default()
    };
    let set = |s: &mut Sess, deadline| assert!(s.core().command(at(5), to(deadline)).is_ok());
    // Whether a turn stepped, and the ticks so far.
    let go = |s: &mut Sess, w: &mut World| {
        let stepped = is(&turn(s, w), &CONTINUE);
        let ticks = s.machine.seen.iter().filter(|saw| **saw == Saw::Tick(5));
        (stepped, ticks.count())
    };
    set(&mut s, Some(5));
    // The tick's own step sets the same time again: it did not move.
    s.machine.todo.push_back(to(Some(5)));
    assert_eq!(go(&mut s, &mut w), (true, 1));
    assert_eq!((go(&mut s, &mut w), s.timer()), ((false, 1), None));
    // To none, which a turn sees, and back.
    set(&mut s, None);
    assert_eq!((go(&mut s, &mut w), s.timer()), ((false, 1), None));
    set(&mut s, Some(5));
    assert_eq!(go(&mut s, &mut w), (true, 2));
    // To a later time and back, with no turn between.
    set(&mut s, Some(9));
    set(&mut s, Some(5));
    assert_eq!(go(&mut s, &mut w), (true, 3));
    // To a later time a turn waits for, back in the step of a frame, and on in the tick's
    // own step to a time already past, which that step's turn leaves for the next.
    set(&mut s, Some(9));
    assert_eq!((go(&mut s, &mut w), s.timer()), ((false, 3), Some(9)));
    w.inbound.push_back(Recv::Frame(L::Main, 1));
    s.machine.todo.extend([to(Some(5)), to(Some(2))]);
    assert_eq!(go(&mut s, &mut w), (true, 3));
    assert_eq!(go(&mut s, &mut w), (true, 4));
    assert_eq!(go(&mut s, &mut w), (true, 5));
    assert_eq!((go(&mut s, &mut w), s.timer()), ((false, 5), None));
    // With no step at all: a machine may read its deadline from what its owner holds.
    s.machine.deadline = None;
    assert_eq!((go(&mut s, &mut w), s.timer()), ((false, 5), None));
    s.machine.deadline = Some(2);
    assert_eq!(go(&mut s, &mut w), (true, 6));
    assert_eq!(w.broke(), None);
}

#[test]
fn an_input_in_hand_comes_before_a_due_tick_and_the_tick_follows_it() {
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    (s.machine.deadline, w.now) = (Some(2), 5);
    w.inbound
        .extend([Recv::Frame(L::Main, 1), Recv::Frame(L::Main, 2)]);
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert_eq!(s.machine.seen, [Saw::Frame(1), Saw::Tick(5)]);
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert_eq!(s.machine.seen.last(), Some(&Saw::Frame(2)));
    // A frame stepped as the time reads the deadline may have renewed it: no tick is forced.
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    (s.machine.deadline, w.now) = (Some(5), 5);
    w.inbound
        .extend([Recv::Frame(L::Main, 1), Recv::Frame(L::Main, 2)]);
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert_eq!(s.machine.seen, [Saw::Frame(1), Saw::Frame(2)]);
    // A frame whose step moved the deadline did not leave it where it was: set back there by a
    // command, it is a deadline no frame was stepped past, and the next input comes first.
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    (s.machine.deadline, w.now) = (Some(2), 5);
    w.inbound
        .extend([Recv::Frame(L::Main, 1), Recv::Frame(L::Main, 2)]);
    let to = |deadline| Do {
        deadline: Some(Some(deadline)),
        ..Do::default()
    };
    s.machine.todo.push_back(to(9));
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert!(s.core().command(at(5), to(2)).is_ok());
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    let seen = [Saw::Frame(1), Saw::Command, Saw::Frame(2), Saw::Tick(5)];
    assert_eq!((s.machine.seen.as_slice(), w.broke()), (&seen[..], None));
}

#[test]
fn a_timer_made_for_a_later_time_is_replaced_when_an_earlier_one_is_needed() {
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    s.machine.deadline = Some(100);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    assert_eq!(s.timer(), Some(100));
    // The deadline moved earlier: the next poll makes the timer for it, with no other wake.
    s.machine.deadline = Some(10);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    assert_eq!((s.timer(), w.count(Did::Arm(10))), (Some(10), 1));
    w.now = 10;
    assert!(is(&turn(&mut s, &mut w), &CONTINUE));
    assert_eq!(s.machine.seen, [Saw::Tick(10)]);
    // One that moved later costs no new timer: the one held is waited out.
    let (mut s, mut w) = open(Wire::Plain(()), None, 64);
    s.machine.deadline = Some(10);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    s.machine.deadline = Some(100);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    assert_eq!((s.timer(), w.count(Did::Arm(100))), (Some(10), 0));
    w.now = 10;
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    assert_eq!((s.timer(), s.machine.seen.len()), (Some(100), 0));
}

#[test]
fn one_poll_reads_at_most_its_budget_of_inputs_and_steps_at_most_one() {
    for budget in 1..5 {
        for dropped in 0..10 {
            let (mut s, mut w) = open(Wire::Full(()), None, budget);
            // A frame of a lane that is not open is dropped by the lane table.
            w.inbound
                .extend((0..dropped).map(|_| Recv::Frame(L::Side, 0)));
            w.inbound.push_back(Recv::Frame(L::Main, 1));
            let first = turn(&mut s, &mut w);
            let what = format!("budget {budget}, {dropped} dropped: {first:?}");
            assert_eq!(w.count(Did::Read), budget.min(dropped + 1), "{what}");
            match dropped < budget {
                true => assert!(is(&first, &CONTINUE) && w.woken == 0, "{what}"),
                false => assert!(is(&first, &Poll::Pending) && w.woken == 1, "{what}"),
            }
            let stepped = usize::from(dropped < budget);
            assert_eq!(s.machine.seen.len(), stepped, "{what}");
            assert_eq!(w.broke(), None, "{what}");
        }
    }
}

#[test]
fn a_lane_that_holds_a_reliable_frame_fails_the_session_at_the_stuck_bound_and_not_before() {
    for stuck in 1..5 {
        for now in 0..8 {
            let (mut s, mut w) = open(Wire::Full(()), Some(stuck), 64);
            w.blocked = true;
            assert!(s.tx.send(L::Main, 7).is_ok());
            w.now = now;
            let first = turn(&mut s, &mut w);
            let what = format!("stuck {stuck} at {now}: {first:?}");
            match now >= stuck {
                true => {
                    let stuck = matches!(
                        &first,
                        Poll::Ready(Err(ProviderError::Link(LinkError::Stuck { .. })))
                    );
                    assert!(stuck && s.gone() == Some(Gone::Dropped), "{what}");
                    assert_eq!(w.count(Did::Ready), 0, "{what}");
                }
                false => {
                    assert!(is(&first, &Poll::Pending), "{what}");
                    assert_eq!(s.timer(), Some(stuck), "{what}");
                }
            }
            // During a close only the close's bound applies, from its first hand-over.
            let (mut s, mut w) = open(Wire::Full(()), Some(stuck), 64);
            w.blocked = true;
            assert!(s.tx.send(L::Main, 7).is_ok());
            w.now = now;
            let closed = close(&mut s, &mut w);
            assert!(matches!(closed, Some(Poll::Pending)), "{what}");
            assert_eq!((s.gone(), s.timer()), (None, Some(now + stuck)), "{what}");
        }
    }
}

#[test]
fn a_frame_expires_by_the_time_of_its_admission_not_of_the_poll_that_began() {
    for slow in 0..8 {
        let (mut s, mut w) = open(Wire::Full(()), None, 64);
        assert!(s.tx.send_until(L::Main, 9, secs(5)).is_ok());
        // The readiness poll takes `slow`: its answer comes with the time after it.
        w.slow = slow;
        assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
        let went = (w.sent, s.tx.lanes.stats.expired);
        let want = (usize::from(slow < 5), u64::from(slow >= 5));
        assert_eq!(went, want, "slow {slow}");
        assert_eq!(w.broke(), None);
    }
}

#[test]
fn a_close_is_checked_against_its_bound_at_every_step_of_a_hand_over() {
    for bound in 1..6 {
        for slow in 0..8 {
            // The owner's close, a turn's hand-over before it reads, and the
            // hand-over after the step that asked for the close and went on, or ended.
            for way in 0..4 {
                let (mut s, mut w) = open(Wire::Full(()), Some(bound), 64);
                w.slow = slow;
                let late = match way {
                    0 => {
                        assert!(s.tx.send(L::Main, 7).is_ok());
                        let closed = close(&mut s, &mut w).map(|closed| {
                            closed.map(|closed| closed.map(|_| ControlFlow::Break(())))
                        });
                        closed.is_some_and(|closed| timed_out(&closed))
                    }
                    1 => {
                        assert!(s.tx.send(L::Main, 7).is_ok());
                        s.tx.close(None);
                        timed_out(&turn(&mut s, &mut w))
                    }
                    _ => {
                        w.inbound.push_back(Recv::Frame(L::Main, 1));
                        s.machine.todo.push_back(Do {
                            reliable: 1,
                            close: Some(None),
                            ends: way == 3,
                            ..Do::default()
                        });
                        timed_out(&turn(&mut s, &mut w))
                    }
                };
                let what = format!("bound {bound}, slow {slow}, way {way}: {:?}", w.trace);
                // The readiness answer came at `slow`: at or past the bound nothing more is asked.
                assert_eq!(late, slow >= bound, "{what}");
                let asked = (w.sent, w.count(Did::Shut), s.gone());
                match late {
                    true => assert_eq!(asked, (0, 0, Some(Gone::Dropped)), "{what}"),
                    false => assert_eq!(asked, (1, 1, Some(Gone::Settled)), "{what}"),
                }
                assert_eq!(w.broke(), None, "{what}");
            }
        }
    }
}

#[test]
fn the_step_that_ends_a_session_has_what_it_queued_handed_over_and_its_close_driven() {
    for (datagram, closes) in [(false, false), (true, false), (false, true), (true, true)] {
        let (mut s, mut w) = open(Wire::Full(()), Some(10), 64);
        w.inbound.push_back(Recv::Frame(L::Main, 1));
        s.machine.todo.push_back(Do {
            reliable: u8::from(!datagram),
            datagram,
            close: closes.then_some(None),
            ends: true,
            ..Do::default()
        });
        assert!(is(&turn(&mut s, &mut w), &BROKE));
        let went = (w.sent, w.count(Did::Datagram), w.count(Did::Shut));
        let want = (
            usize::from(!datagram),
            usize::from(datagram),
            usize::from(closes),
        );
        assert_eq!(
            went, want,
            "datagram {datagram}, closes {closes}: {:?}",
            w.trace
        );
        // The link is kept for a close unless the step's own close settled.
        assert_eq!(s.gone(), closes.then_some(Gone::Settled));
        assert_eq!(w.broke(), None);
    }
}

#[test]
fn a_plain_reply_refuses_a_close_while_it_holds_a_lane_end_it_cannot_hand_over() {
    for end in 0..4 {
        for by_turn in [false, true] {
            let (mut s, mut w) = open(Wire::Plain(()), Some(10), 64);
            let ended = match end {
                0 => Ok(()),
                1 => s.tx.reset(L::Main, 1),
                2 => s.tx.stop(L::Main, 1),
                _ => s.tx.finish(L::Main),
            };
            assert!(ended.is_ok());
            // The owner's close, and the hand-over of a turn after a step asked for one.
            let closed = match by_turn {
                true => {
                    s.tx.close(None);
                    Some(turn(&mut s, &mut w))
                }
                false => {
                    close(&mut s, &mut w).map(|closed| closed.map_ok(|_| ControlFlow::Break(())))
                }
            };
            let refused = matches!(
                closed,
                Some(Poll::Ready(Err(ProviderError::Link(
                    LinkError::Unsupported { .. }
                ))))
            );
            let settled = closed.is_some_and(|closed| is(&closed, &BROKE));
            let want = match end {
                0 => (false, true, Some(Gone::Settled)),
                _ => (true, false, Some(Gone::Dropped)),
            };
            let what = format!("end {end}, by a turn {by_turn}");
            assert_eq!((refused, settled, s.gone()), want, "{what}");
            assert_eq!(w.trace, [], "{what}");
        }
    }
}

#[test]
fn a_shutdown_polled_inside_the_bound_is_taken_and_none_is_polled_at_the_bound() {
    for begun in [4, 5] {
        let (mut s, mut w) = open(Wire::Full(()), Some(5), 64);
        w.settles = Settles::Never;
        assert!(matches!(close(&mut s, &mut w), Some(Poll::Pending)));
        // The shutdown takes a second: polled at 4, it answers as the clock reads the bound.
        (w.now, w.settles, w.takes) = (begun, Settles::Now, 1);
        let closed = close(&mut s, &mut w);
        let asked = (w.count(Did::Shut), s.gone());
        match begun < 5 {
            true => {
                assert!(matches!(closed, Some(Poll::Ready(Ok(_)))), "{closed:?}");
                assert_eq!((asked, w.now), ((2, Some(Gone::Settled)), 5));
            }
            false => {
                let closed = closed.map(|closed| closed.map_ok(|_| ControlFlow::Break(())));
                assert!(closed.is_some_and(|closed| timed_out(&closed)));
                assert_eq!(asked, (1, Some(Gone::Dropped)));
            }
        }
        assert_eq!(w.broke(), None);
    }
}

#[test]
fn the_stuck_bound_runs_from_when_the_edge_took_a_lanes_frame_not_from_its_readiness() {
    let (mut s, mut w) = open(Wire::Full(()), Some(10), 1);
    let queued = s.tx.send(L::Main, 7).and_then(|()| s.tx.send(L::Main, 7));
    assert!(queued.is_ok());
    // The lane is ready at 9 and the send takes a second: the edge has the frame at 10.
    (w.now, w.takes) = (9, 1);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    assert_eq!((w.sent, w.now, s.timer()), (1, 10, Some(20)));
    (w.now, w.blocked) = (19, true);
    assert!(is(&turn(&mut s, &mut w), &Poll::Pending));
    w.now = 20;
    let stuck = matches!(
        turn(&mut s, &mut w),
        Poll::Ready(Err(ProviderError::Link(LinkError::Stuck { .. })))
    );
    assert!(stuck && w.broke().is_none());
}

#[test]
fn a_refusal_that_waits_is_asked_for_again_before_another_lane_is_offered() {
    // The side lane's frame expires at 5. The main lane then holds a reliable frame or none,
    // and its readiness is pending or not.
    for (reliable, blocked) in [(false, false), (true, false), (true, true)] {
        for closes in [false, true] {
            let (mut s, mut w) = open(Wire::Full(()), None, 1);
            w.refuses = Some(L::Side);
            let held = [1, 2, 3].map(|frame| Recv::Frame(L::Main, frame));
            w.inbound.extend(held);
            assert!(s.tx.send_until(L::Side, 9, secs(5)).is_ok());
            assert!(is(&turn(&mut s, &mut w), &CONTINUE));
            (w.now, w.blocked) = (5, blocked);
            assert!(!reliable || s.tx.send(L::Main, 7).is_ok());
            let what = format!("reliable {reliable}, blocked {blocked}, closes {closes}");
            let refused = match closes {
                // A close reads nothing: it has the refusal, and no shutdown.
                true => {
                    close(&mut s, &mut w).map(|closed| closed.map_ok(|_| ControlFlow::Break(())))
                }
                // A turn that leaves a frame held keeps the refusal: the turn that reads the last has it.
                false => {
                    assert!(is(&turn(&mut s, &mut w), &CONTINUE), "{what}");
                    assert_eq!(s.tx.lanes.refused, Some(L::Side), "{what}");
                    Some(turn(&mut s, &mut w))
                }
            };
            let refused = matches!(refused, Some(Poll::Ready(Err(ProviderError::Truncated))));
            assert!(refused, "{what}: {:?}", w.trace);
            let asked = (w.sent, w.count(Did::Shut), w.broke());
            assert_eq!(asked, (0, 0, None), "{what}");
        }
    }
}

/// What a sequence does to a session and its edge.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Turn,
    Close,
    Command(Do),
    Abort,
    Later,
    Opens(Opens),
    Frame,
    Stray,
    Closed,
    Cut,
    Block,
    Flushes,
    Settles(Settles),
}

fn ops() -> Vec<Op> {
    let reliable = Do {
        reliable: 1,
        ..Do::default()
    };
    let expirable = Do {
        expirable: Some(2),
        datagram: true,
        ..Do::default()
    };
    let closes = Do {
        close: Some(None),
        ..Do::default()
    };
    let status = Do {
        reliable: 1,
        close: Some(Some(1000)),
        finish: true,
        ends: true,
        ..Do::default()
    };
    let mut all = vec![Op::Turn, Op::Close, Op::Abort, Op::Later];
    all.extend([reliable, expirable, closes, status].map(Op::Command));
    all.extend([Opens::Plain, Opens::Full, Opens::Fails].map(Op::Opens));
    all.extend([Op::Frame, Op::Stray, Op::Closed, Op::Cut]);
    all.extend([Op::Block, Op::Flushes]);
    all.extend([Settles::Never, Settles::Fails].map(Op::Settles));
    all
}

/// What is known of a session from outside it.
#[derive(Default)]
struct Known {
    /// A turn or a command returned `Break` or an error.
    ended: bool,
    aborted: bool,
    /// The link was given open.
    accepted: bool,
}

/// Apply `op`, and check what the ending model checks, on what the edge was asked for.
fn apply(s: &mut Sess, w: &mut World, known: &mut Known, op: Op) -> Result<(), String> {
    let (acts, steps) = (w.trace.len(), s.machine.seen.len());
    let was_gone = s.gone();
    let mut closed = None;
    match op {
        Op::Turn => {
            let woken = w.woken;
            let turn = turn(s, w);
            let quiet = w.trace.len() == acts && s.machine.seen.len() == steps;
            if known.ended && !(is(&turn, &BROKE) && quiet) {
                return Err(format!("an ended session did something: {turn:?}"));
            }
            known.ended |= !is(&turn, &CONTINUE) && !is(&turn, &Poll::Pending);
            // A pending turn that did not wake itself holds a timer for the earliest
            // time it must look again, and none when there is no such time.
            if turn.is_pending() && w.woken == woken {
                let due = s.machine.deadline.map(at);
                let wake = [
                    due.filter(|due| s.ticks.0 != Some((*due, super::Mark::Ticked))),
                    s.tx.lanes.wake_at(s.tx.close.asked()),
                    s.tx.close.bound(s.tx.lanes.limits.stuck),
                ];
                let wake = wake.into_iter().flatten().min();
                let wake = wake.map(|at| at.get().as_secs());
                let timer = s.timer();
                if wake.is_some() != timer.is_some() || timer > wake {
                    return Err(format!(
                        "a pending turn's timer is {timer:?}, wake {wake:?}"
                    ));
                }
            }
        }
        Op::Close => match close(s, w).inspect(|_| s.machine.asked = true) {
            None => return Err("a close was answered as a turn".into()),
            Some(Poll::Pending) => {}
            Some(Poll::Ready(result)) => closed = Some(result.is_ok()),
        },
        Op::Command(todo) => {
            let flow = s.core().command(at(w.now), todo);
            let stepped = s.machine.seen.len() != steps;
            if known.ended && (stepped || !matches!(flow, Ok(ControlFlow::Break(())))) {
                return Err("an ended session stepped a command".into());
            }
            known.ended |= !matches!(flow, Ok(ControlFlow::Continue(())));
            if w.trace.len() != acts {
                return Err("a command asked something of the edge".into());
            }
        }
        Op::Abort => {
            known.aborted |= s.gone().is_none();
            s.core().abort();
        }
        Op::Later => w.now += 1,
        Op::Opens(opens) => w.opens = opens,
        Op::Frame => w.inbound.push_back(Recv::Frame(L::Main, 1)),
        Op::Stray => w.inbound.push_back(Recv::Frame(L::Side, 1)),
        Op::Closed => w.inbound.push_back(Recv::Closed(None)),
        Op::Cut => w.cut = true,
        Op::Block => w.blocked = !w.blocked,
        Op::Flushes => w.flushes = !w.flushes,
        Op::Settles(settles) => w.settles = settles,
    }
    if let Some(what) = w.broke() {
        return Err(what.into());
    }
    // A link that is gone stays as it ended, and is asked for nothing.
    if let (Some(was), Some(gone)) = (was_gone, s.gone()) {
        if was != gone {
            return Err(format!("a link that was {was:?} is {gone:?}"));
        }
        if w.trace.len() != acts {
            return Err("a link that is gone was asked for something".into());
        }
    }
    // A close succeeds only if the edge's shutdown settled with nothing left
    // queued, or a plain reply was asked for no status and held no frame or
    // lane end, or the link never opened and nothing was owed.
    if closed == Some(true) {
        let owed = s.tx.lanes.pending(true) > 0 || s.machine.status;
        let orderly = match w.opened {
            Some(Opens::Full) => w.settled && s.tx.lanes.pending(true) == 0,
            Some(Opens::Plain) => !s.machine.status && !known.aborted && !s.tx.lanes.waits(),
            Some(Opens::Never | Opens::Fails) | None => !owed && !(known.aborted && known.accepted),
        };
        if !orderly || s.gone().is_none() {
            return Err("a close reported success that was not orderly".into());
        }
    }
    Ok(())
}

/// Run `ops` from a session that begins in the way numbered `begin`, then let go of it.
fn run(begin: usize, ops: &[Op]) -> Result<(), String> {
    let wire = match begin {
        0 => Wire::Opening(false),
        1 => Wire::Opening(true),
        2 => Wire::Plain(()),
        _ => Wire::Full(()),
    };
    let (mut s, mut w) = open(wire, Some(2), 2);
    s.machine.deadline = Some(1);
    let mut known = Known {
        accepted: begin == 1,
        ..Known::default()
    };
    for (index, op) in ops.iter().enumerate() {
        apply(&mut s, &mut w, &mut known, *op)
            .map_err(|what| format!("{what}: op {index} of {ops:?}, trace {:?}", w.trace))?;
    }
    s.core().abort();
    Ok(())
}

/// Every sequence of `depth` more operations after `prefix`, from each way a session begins.
fn sequences(ops: &[Op], depth: usize, prefix: &mut Vec<Op>, ran: &mut usize) {
    if depth == 0 {
        for begin in 0..4 {
            assert_eq!(run(begin, prefix), Ok(()), "begin {begin}");
            *ran += 1;
        }
        return;
    }
    for op in ops {
        prefix.push(*op);
        sequences(ops, depth - 1, prefix, ran);
        prefix.pop();
    }
}

#[test]
fn every_sequence_of_operations_up_to_a_depth_keeps_the_rules_of_an_ending() {
    // 19 operations from 4 beginnings: every sequence of 1 to 4 of them is
    // 550,240 runs, in under a second. `CORE_DEPTH=5` is 9,904,396 more.
    let depth = std::env::var("CORE_DEPTH").ok();
    let depth = depth.and_then(|depth| depth.parse().ok()).unwrap_or(4);
    let (before, mut ran) = (leak::leaks(), 0);
    for depth in 1..=depth {
        sequences(&ops(), depth, &mut Vec::new(), &mut ran);
    }
    assert!(ran >= 4 * 19);
    // Every frame on its way to the edge and every status asked for ended as taken or abandoned.
    assert_eq!(leak::leaks(), before);
}

/// The state numbered so, built directly.
fn state(phase: usize, closing: usize, queue: usize, timer: Option<u64>) -> (Sess, World) {
    let wire = |kind: usize| match kind {
        0 => Wire::Opening(false),
        1 => Wire::Opening(true),
        2 => Wire::Plain(()),
        _ => Wire::Full(()),
    };
    let (mut s, mut w) = open(wire(phase % 4), Some(5), 2);
    s.phase = match phase {
        0..4 => Phase::Live(Stage::Running, wire(phase)),
        4..8 => Phase::Live(Stage::Over, wire(phase - 4)),
        8 => Phase::Gone(Gone::Settled),
        9 => Phase::Gone(Gone::Unopened),
        _ => Phase::Gone(Gone::Dropped),
    };
    s.timer = timer.map(|time| (at(time), at(time)));
    match phase {
        // A link whose close settled owes nothing.
        8 => {
            (w.opened, w.settled) = (Some(Opens::Full), true);
            return (s, w);
        }
        9 => w.opened = None,
        10 => w.opened = Some(Opens::Full),
        _ => {}
    }
    let status = |status: bool| status.then(|| Owed::new(Close::new(1000, "")));
    (s.machine.asked, s.machine.status) = (closing > 0, matches!(closing, 2 | 4 | 5));
    s.tx.close = match closing {
        0 => Closing::No,
        1..=4 => Closing::Asked {
            status: status(closing.is_multiple_of(2)),
            began: (closing >= 3).then(|| at(0)),
        },
        _ => Closing::Ended {
            status: closing == 5,
        },
    };
    let queued = match queue {
        0 => Ok(()),
        1 => s.tx.send(L::Main, 7),
        2 => s.tx.send_until(L::Side, 9, secs(3)),
        _ => s.tx.send(L::Main, 7).and_then(|()| s.tx.finish(L::Main)),
    };
    assert!(queued.is_ok());
    (s, w)
}

/// Every state of a session's link, close, queue and timer, then every call
/// of its owner under every answer of the edge, twice.
#[test]
fn every_state_keeps_the_rules_under_every_call_and_every_answer() {
    let (before, mut ran) = (leak::leaks(), 0);
    let calls = [Op::Turn, Op::Close, Op::Abort, Op::Command(Do::default())];
    for phase in 0..11 {
        for closing in 0..7 {
            for queue in 0..4 {
                for timer in [None, Some(1), Some(9)] {
                    for call in calls {
                        for answers in 0..72_u64 {
                            let (mut s, mut w) = state(phase, closing, queue, timer);
                            (w.blocked, w.flushes) = (answers % 2 == 1, (answers / 2) % 2 == 1);
                            w.settles = match (answers / 4) % 3 {
                                0 => Settles::Never,
                                1 => Settles::Now,
                                _ => Settles::Fails,
                            };
                            match (answers / 12) % 3 {
                                0 => {}
                                1 => w.inbound.push_back(Recv::Closed(None)),
                                _ => w.cut = true,
                            }
                            // Before the close's bound, and past it.
                            w.now = (answers / 36) * 5;
                            let mut known = Known {
                                ended: !matches!(s.phase, Phase::Live(Stage::Running, _)),
                                aborted: s.gone() == Some(Gone::Dropped),
                                accepted: phase % 4 == 1,
                            };
                            let what = format!(
                                "phase {phase}, closing {closing}, queue {queue}, timer {timer:?}, {call:?}, answers {answers}"
                            );
                            for _ in 0..2 {
                                let applied = apply(&mut s, &mut w, &mut known, call);
                                assert_eq!(applied, Ok(()), "{what}: {:?}", w.trace);
                            }
                            s.core().abort();
                            ran += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(ran, 11 * 7 * 4 * 3 * 4 * 72);
    assert_eq!(leak::leaks(), before);
}

#[test]
fn a_session_is_no_larger_and_a_decision_is_small() {
    use crate::link::Downlink;
    struct Big;
    impl Machine for Big {
        type Link = Downlink<serde_json::Value>;
        type Command = std::convert::Infallible;
        type Event = ();
        fn step(
            &mut self,
            _: Duration,
            _: Input<Self::Command, Self::Link>,
            _: &mut Tx<Self::Link, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            Ok(ControlFlow::Continue(()))
        }
    }
    let session = std::mem::size_of::<crate::session::LinkSession<Big>>();
    let tx = std::mem::size_of::<Tx<Downlink<serde_json::Value>, ()>>();
    let act = std::mem::size_of::<Act<'_, <Big as Machine>::Link, crate::session::Real<Big>>>();
    let resume = std::mem::size_of::<Resume<<Big as Machine>::Link, crate::session::Real<Big>>>();
    println!("SIZE session {session} tx {tx} act {act} resume {resume}");
    // Before the core a plain reply's session was 736 bytes.
    assert!(session <= 736, "session {session}, tx {tx}");
    // One act and one answer live on the driver's stack.
    assert!(act <= 512 && resume <= 512, "act {act}, resume {resume}");
}
