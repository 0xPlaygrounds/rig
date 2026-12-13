use std::ops::ControlFlow;
use std::task::{Context, Poll};

use crate::error::{EndedBy, LinkError, ProviderError};
use crate::kit::model::{Model, Op, Probe, RESET, STOP, Saw, Went, sequence};
use crate::kit::{Manual, Memory, located};
use crate::link::{Dir, End, Lane, LaneEvent, Ordered, Protocol, Recv};
use crate::session::{Clock, Limits, LinkSession, LinkStats};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum L {
    Main,
    Both(u8),
    Up,
    Down,
}

impl Lane for L {
    const MAIN: Self = L::Main;

    fn dir(self) -> Dir {
        match self {
            L::Up => Dir::Up,
            L::Down => Dir::Down,
            _ => Dir::Both,
        }
    }
}

const LANES: [L; 5] = [L::Main, L::Both(1), L::Both(2), L::Up, L::Down];

struct Wire;

impl Protocol for Wire {
    type Dial = ();
    type Up = u8;
    type Down = u8;
    type Lane = L;
    type Mode = Ordered;

    fn size(_frame: &u8) -> usize {
        1
    }
}

/// The limits a seed runs under: the defaults, then caps a sequence
/// reaches, by frames, by bytes (both with room for three lanes), and
/// with no room for an expirable frame.
fn limits(seed: u64) -> Limits {
    let roomy = Limits {
        stuck: None,
        ..Limits::default()
    };
    let (reliable_frames, reliable_bytes, expirable_frames, expirable_bytes) = match seed % 4 {
        0 => return roomy,
        1 => (2, roomy.reliable_bytes, 2, roomy.expirable_bytes),
        2 => (roomy.reliable_frames, 3, roomy.expirable_frames, 1),
        _ => (1, roomy.reliable_bytes, 3, 0),
    };
    Limits {
        lanes: [roomy.lanes, 3][usize::from(seed % 4 < 3)],
        reliable_frames,
        reliable_bytes,
        expirable_frames,
        expirable_bytes,
        ..roomy
    }
}

/// A session on the memory link, and what its machine reported.
struct Real {
    session: LinkSession<Probe<Wire>>,
    link: Memory<Wire>,
    clock: Manual,
    calls: Vec<Went>,
    seen: Vec<(L, Option<LaneEvent>)>,
    failed: Option<ProviderError>,
}

/// What a session holds and what its edge was handed, as far as a test can see.
type Holds = (LinkStats, [usize; 5], usize, usize);

impl Real {
    fn new(folded: bool, limits: Limits) -> Self {
        let link = Memory::<Wire>::default();
        let opened = match folded {
            true => link.folded(),
            false => link.ordered(),
        };
        let session = LinkSession::from_opened(Probe::default(), opened).with_limits(limits);
        // A poll that spins on the clock fails the run past this many reads.
        let (clock, calls, seen) = (Manual::capped(100_000), Vec::new(), Vec::new());
        let mut real = Self {
            session,
            link,
            clock,
            calls,
            seen,
            failed: None,
        };
        real.turn();
        real
    }

    /// Turn until the link is pending, and keep what the machine reported.
    fn turn(&mut self) {
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        for _ in 0..1000 {
            match self.session.poll_turn(cx, &self.clock) {
                Poll::Ready(Ok(ControlFlow::Continue(()))) => {}
                Poll::Ready(Err(error)) => {
                    self.failed = Some(error);
                    break;
                }
                _ => break,
            }
        }
        while let Some(saw) = self.session.event() {
            match saw {
                Saw::Call(went) => self.calls.push(went),
                Saw::Frame(lane) => self.seen.push((lane, None)),
                Saw::Lane(lane, event) => self.seen.push((lane, Some(event))),
            }
        }
    }

    fn apply(&mut self, op: Op<L>) {
        match op {
            Op::Frame(lane) => self.link.script().inbound.push_back(Recv::Frame(lane, 0)),
            Op::Event(lane, event) => {
                self.link
                    .script()
                    .inbound
                    .push_back(Recv::Lane(lane, event));
            }
            Op::Block(lane) => self.link.script().blocked.push(lane),
            Op::Unblock(lane) => self
                .link
                .script()
                .blocked
                .retain(|blocked| *blocked != lane),
            call => {
                if let Err(error) = self.session.command(self.clock.now(), call) {
                    self.failed = Some(error);
                }
            }
        }
        self.turn();
    }

    fn holds(&self) -> Holds {
        let script = self.link.script();
        let queued = LANES.map(|lane| self.session.pending(lane));
        let (ends, sent) = (script.ends.len(), script.sent.len());
        (self.session.stats(), queued, ends, sent)
    }

    /// Where this session and `model` differ, if they do.
    fn differs(&self, model: &Model<L>, edge: bool) -> Option<String> {
        let script = self.link.script();
        let taken: Vec<L> = script.sent.iter().map(|(lane, _)| *lane).collect();
        let stats = self.session.stats();
        let machine = self.calls == model.calls && self.seen == model.seen;
        let table = stats.lanes == model.held()
            && (stats.cleared, stats.evicted) == (model.cleared, model.evicted)
            && stats.pending_reliable == model.queued(false)
            && stats.pending_expirable == model.queued(true);
        let handed = !edge || (script.ends == model.ends && taken == model.taken);
        (!(machine && table && handed)).then(|| {
            format!(
                "calls {:?}\n  want {:?}\nseen {:?}\n want {:?}\nends {:?}\n want {:?}\ntaken {taken:?}\n want {:?}\nlanes {} want {}, cleared {} want {}, evicted {} want {}, queued {}+{} want {}+{}",
                self.calls,
                model.calls,
                self.seen,
                model.seen,
                script.ends,
                model.ends,
                model.taken,
                stats.lanes,
                model.held(),
                stats.cleared,
                model.cleared,
                stats.evicted,
                model.evicted,
                stats.pending_reliable,
                stats.pending_expirable,
                model.queued(false),
                model.queued(true),
            )
        })
    }
}

/// What the generated runs refused, to show they reached it.
#[derive(Default, Debug)]
struct Refused {
    /// Calls that returned an error, and what the edge delivered that the machine was not stepped with.
    calls: u64,
    events: u64,
    /// `Full`, and of those the ones on a lane with no entry.
    full: u64,
    full_unopened: u64,
    /// `Full` for a `send_until`, which only the lane limit refuses.
    full_lanes: u64,
    evicted: u64,
}

impl Refused {
    /// If `op` was refused, the model and the session are as they were
    /// before it, `was` and `held`: an error and a drop change nothing.
    fn audit(&mut self, op: Op<L>, was: &Model<L>, held: &Holds, model: &Model<L>, real: &Real) {
        let went = model.calls.last().copied();
        let mut same = model.clone();
        match op {
            Op::Frame(_) | Op::Event(..) if model.seen.len() == was.seen.len() => self.events += 1,
            Op::Send(lane)
            | Op::SendUntil(lane)
            | Op::Finish(lane)
            | Op::Reset(lane)
            | Op::Stop(lane)
                if went != Some(Went::Ok) =>
            {
                same.calls.pop();
                self.calls += 1;
                // A lane with no entry is one whose finish is `NotOpen` and whose send is not `Ended`.
                let mut asked = was.clone();
                asked.apply(Op::Finish(lane));
                let unopened = asked.calls.last() == Some(&Went::NotOpen);
                self.full += u64::from(went == Some(Went::Full));
                self.full_unopened += u64::from(went == Some(Went::Full) && unopened);
                let until = matches!(op, Op::SendUntil(_));
                self.full_lanes += u64::from(went == Some(Went::Full) && until);
            }
            _ => return,
        }
        assert_eq!(&same, was, "{op:?} was refused and changed the model");
        assert_eq!(
            &real.holds(),
            held,
            "{op:?} was refused and changed the session"
        );
    }
}

#[test]
fn a_session_agrees_with_the_model_of_the_lane_table_on_generated_sequences() {
    let mut refused = Refused::default();
    for seed in 0..crate::kit::sequences("LANE_SEQUENCES", 4000) {
        let ops = sequence(seed, &LANES, 40, true);
        let limits = limits(seed);
        let mut model = Model::with_limits(&limits, 1);
        // A panic of the session, or of a clock read too often, names the seed and the operation.
        let what = |at: usize| format!("seed {seed}, op {at} of {ops:?}");
        let mut real = located(|| what(0), || Real::new(false, limits));
        for (at, op) in ops.iter().enumerate() {
            let (was, held) = (model.clone(), real.holds());
            located(|| what(at), || real.apply(*op));
            model.apply(*op);
            let differs = real.differs(&model, true);
            assert!(
                differs.is_none() && real.failed.is_none(),
                "seed {seed}, op {at} of {ops:?}: {:?}\n{}",
                real.failed,
                differs.unwrap_or_default()
            );
            refused.audit(*op, &was, &held, &model, &real);
        }
        refused.evicted += model.evicted;
    }
    println!("MEASURE kit lane_model {refused:?}");
    let lanes = refused.full_lanes;
    let reached = [refused.full, refused.full_unopened, lanes, refused.evicted];
    assert!(reached.iter().all(|count| *count > 0), "{refused:?}");
}

#[test]
fn a_folded_link_refuses_every_end_the_table_hands_it_but_the_finish_of_its_main_lane() {
    let (mut unsupported, mut whole, mut refused) = (0, 0, Refused::default());
    for seed in 0..crate::kit::sequences("LANE_SEQUENCES", 4000) / 4 {
        let ops = sequence(seed, &LANES, 40, true);
        let limits = limits(seed);
        let mut model = Model::with_limits(&limits, 1);
        let stopped = |at: usize| format!("seed {seed}, op {at} of {ops:?}");
        let mut real = located(|| stopped(0), || Real::new(true, limits));
        for (at, op) in ops.iter().enumerate() {
            let sent = model.taken.len();
            let finished = model.ends.contains(&(L::Main, End::Finish));
            let (was, held) = (model.clone(), real.holds());
            // A folded link has one readiness: its sink's, which is the main lane's.
            located(
                || stopped(at),
                || match *op {
                    Op::Block(_) => {
                        real.apply(Op::Block(L::Main));
                        LANES
                            .into_iter()
                            .for_each(|lane| model.apply(Op::Block(lane)));
                    }
                    Op::Unblock(_) => {
                        real.apply(Op::Unblock(L::Main));
                        LANES
                            .into_iter()
                            .for_each(|lane| model.apply(Op::Unblock(lane)));
                    }
                    op => {
                        real.apply(op);
                        model.apply(op);
                    }
                },
            );
            // The one end a folded link has closes its sink: a frame offered after it has nowhere
            // to go. A call changes the queues before the hand-over; anything else comes after it.
            let foreign = model.ends.iter().any(|end| *end != (L::Main, End::Finish));
            let call = !matches!(
                *op,
                Op::Frame(_) | Op::Event(..) | Op::Block(_) | Op::Unblock(_)
            );
            let offered = match call {
                true => model.taken.len() - sent + model.queued(false) + model.queued(true),
                false => was.queued(false) + was.queued(true),
            };
            let fails = foreign || (finished && offered > 0);
            let what = format!("seed {seed}, op {at} of {ops:?}: {:?}", real.failed);
            if fails {
                let failed = &real.failed;
                let refuses = matches!(
                    failed,
                    Some(ProviderError::Link(LinkError::Unsupported { .. }))
                );
                assert!(refuses, "{what}");
                unsupported += 1;
                break;
            }
            let differs = real.differs(&model, false);
            assert!(
                differs.is_none() && real.failed.is_none(),
                "{what}\n{differs:?}"
            );
            assert_eq!(real.link.script().sent.len(), model.taken.len(), "{what}");
            refused.audit(*op, &was, &held, &model, &real);
            whole += usize::from(at + 1 == ops.len());
        }
        refused.evicted += model.evicted;
    }
    println!("MEASURE kit folded lane_model unsupported={unsupported} whole={whole} {refused:?}");
    assert!(
        unsupported > 0 && whole > 0,
        "{unsupported} unsupported, {whole} whole"
    );
    let lanes = refused.full_lanes;
    let reached = [refused.full, refused.full_unopened, lanes, refused.evicted];
    assert!(reached.iter().all(|count| *count > 0), "{refused:?}");
}

#[test]
fn a_first_send_the_reliable_limit_refuses_opens_no_lane() {
    let mut real = Real::new(false, limits(1));
    real.apply(Op::Block(L::Main));
    for op in [Op::Send(L::Main), Op::Send(L::Main), Op::Send(L::Both(1))] {
        real.apply(op);
    }
    assert_eq!(real.calls, [Went::Ok, Went::Ok, Went::Full]);
    assert_eq!(real.session.stats().lanes, 1);
    // The lane is not open: no end of it is accepted, and the peer's opening of it is stepped.
    for op in [
        Op::Finish(L::Both(1)),
        Op::Reset(L::Both(1)),
        Op::Stop(L::Both(1)),
    ] {
        real.apply(op);
    }
    assert_eq!(real.calls.get(3..), Some(&[Went::NotOpen; 3][..]));
    real.apply(opened(L::Both(1)));
    assert_eq!(real.seen, [(L::Both(1), Some(LaneEvent::Opened))]);
    assert!(real.link.script().ends.is_empty() && real.failed.is_none());
}

/// A wire whose frame 0 reports the largest size there is, and any other 1.
struct Huge;

impl Protocol for Huge {
    type Dial = ();
    type Up = u8;
    type Down = u8;
    type Lane = L;
    type Mode = Ordered;

    fn size(frame: &u8) -> usize {
        match frame {
            0 => usize::MAX,
            _ => 1,
        }
    }
}

/// The queues are looked at again at the earliest expiry of any lane, and
/// at no time when nothing can expire or be stuck.
#[test]
fn the_wake_time_is_the_earliest_expiry_of_every_lane() {
    let secs = std::time::Duration::from_secs;
    let mut lanes = super::Lanes::<Huge>::default();
    lanes.limits.stuck = None;
    assert_eq!(lanes.wake_at(false), None);
    assert!(lanes.send(L::Main, 1, Some(secs(9))).is_ok());
    assert!(lanes.send(L::Both(1), 1, Some(secs(5))).is_ok());
    assert!(lanes.send(L::Both(1), 1, Some(secs(7))).is_ok());
    assert_eq!(lanes.wake_at(false), Some(super::At::of(secs(5))));
}

#[test]
fn a_frame_as_large_as_the_byte_cap_leaves_no_room_and_overflows_nothing() {
    let far = Some(std::time::Duration::from_secs(3600));
    let mut lanes = super::Lanes::<Huge>::default();
    lanes.limits.reliable_bytes = usize::MAX;
    lanes.limits.expirable_bytes = usize::MAX;
    // Reliable: the cap is spent, so the next frame is refused.
    assert!(lanes.send(L::Main, 0, None).is_ok());
    let full = lanes.send(L::Main, 1, None);
    assert!(
        matches!(
            &full,
            Err(ProviderError::Link(LinkError::Full { frames: 1, bytes, .. })) if *bytes == usize::MAX
        ),
        "{full:?}"
    );
    // Expirable: the next frame makes its room from the one that fills the cap.
    assert!(lanes.send(L::Both(1), 0, far).is_ok());
    assert!(lanes.send(L::Both(1), 1, far).is_ok());
    assert_eq!((lanes.stats.evicted, lanes.pending(false)), (1, 1));
    assert_eq!(lanes.queued(L::Both(1)), 1);
    // A reset of a lane that holds both classes takes each out of its own total.
    assert!(lanes.send(L::Main, 1, far).is_ok());
    assert!(lanes.end(L::Main, End::Reset(RESET)).is_ok());
    let reliable = super::queued(lanes.all(), true);
    let reliable = (reliable.0.get(), reliable.1.get());
    let held = (reliable.0, reliable.1, lanes.pending(false));
    assert_eq!((lanes.stats.cleared, held), (2, (0, 0, 1)));
    // Two lanes that expire in one turn, after drops that already filled the byte total.
    assert!(lanes.send(L::Both(1), 0, far).is_ok());
    assert!(lanes.send(L::Both(2), 0, far).is_ok());
    assert!(
        lanes
            .keep(super::At::of(std::time::Duration::from_secs(3600)), false)
            .is_ok()
    );
    assert_eq!((lanes.stats.evicted, lanes.stats.expired), (2, 2));
    assert!(lanes.stats.dropped_bytes >= usize::MAX as u64);
    // What was dropped is out of the queues exactly: both caps have their room again.
    assert_eq!(lanes.pending(false), 0);
    assert!(lanes.send(L::Both(1), 0, None).is_ok());
    assert!(lanes.send(L::Both(1), 0, far).is_ok());
    assert_eq!(
        (
            super::queued(lanes.all(), true).1.get(),
            lanes.pending(false)
        ),
        (usize::MAX, 1)
    );
    // An expirable frame found past its time at the hand-over is counted the same way.
    let now = super::At::of(std::time::Duration::from_secs(3600));
    let super::Taken::Frame(frame, receipt) = lanes.take(L::Both(1), now) else {
        unreachable!("the reliable head is not taken")
    };
    assert_eq!(frame.taken(), 0);
    lanes.sent(receipt, now);
    assert!(matches!(lanes.take(L::Both(1), now), super::Taken::Expired));
    assert_eq!((lanes.stats.expired, lanes.pending(false)), (3, 0));
}

#[test]
fn only_reliable_main_handoffs_advance_a_tracked_frame() {
    let mut tx = crate::session::Tx::<Wire, ()>::default();
    tx.lanes.stats.reliable_main_taken = u64::MAX - 2;
    assert!(tx.send_until(L::Main, 1, std::time::Duration::MAX).is_ok());
    assert!(tx.send(L::Main, 2).is_ok());
    let Ok(Some(target)) = tx.send_main_tracked(3) else {
        unreachable!("the last position is available")
    };
    assert!(matches!(tx.send_main_tracked(4), Ok(None)));
    assert_eq!(tx.lanes.queued(L::Main), 3);
    let now = super::At::default();
    for id in 1..=3 {
        let super::Taken::Frame(frame, receipt) = tx.lanes.take(L::Main, now) else {
            unreachable!("three queued frames")
        };
        assert_eq!(frame.taken(), id);
        assert!(!tx.handed_over(target));
        tx.lanes.sent(receipt, now);
    }
    assert!(tx.handed_over(target));
    assert!(matches!(tx.send_main_tracked(4), Ok(None)));
    assert_eq!(tx.lanes.queued(L::Main), 0);
}

#[test]
fn the_message_of_a_full_send_is_true_whichever_limit_refused_it() {
    let said =
        |lanes: &mut super::Lanes<Huge>, lane, frame, until| match lanes.send(lane, frame, until) {
            Err(ProviderError::Link(full @ LinkError::Full { .. })) => full.to_string(),
            other => format!("{other:?}"),
        };
    let (room, over) = ("no room for a new lane", "would exceed the reliable");
    // The lane limit alone, which is all that refuses a `send_until`: nothing is held.
    let mut lanes = super::Lanes::<Huge>::default();
    lanes.limits.lanes = 1;
    let far = Some(std::time::Duration::from_secs(3600));
    let full = said(&mut lanes, L::Both(1), 1, far);
    assert!(
        full.contains(room) && full.contains("holds 0 unsent"),
        "{full}"
    );
    // The backlog: the figures are what is held, not what the frame would make them.
    lanes.limits.reliable_frames = 1;
    assert!(lanes.send(L::Main, 1, None).is_ok());
    let full = said(&mut lanes, L::Main, 1, None);
    let held = "holds 1 unsent reliable frames (1 bytes)";
    assert!(full.contains(over) && full.contains(held), "{full}");
    // One frame over the byte limit, with room for its lane and nothing held: no limit is
    // said to be reached.
    let mut lanes = super::Lanes::<Huge>::default();
    let full = said(&mut lanes, L::Both(1), 0, None);
    let held = "holds 0 unsent reliable frames (0 bytes)";
    assert!(full.contains(over) && full.contains(held), "{full}");
    assert!(!full.contains("at their limit"), "{full}");
}

fn opened(lane: L) -> Op<L> {
    Op::Event(lane, LaneEvent::Opened)
}

#[test]
fn a_lane_the_peer_opened_and_this_side_never_sent_on_is_finished_and_reset_at_the_edge() {
    let mut real = Real::new(false, limits(0));
    for op in [opened(L::Both(1)), opened(L::Both(2))] {
        real.apply(op);
    }
    real.apply(Op::Finish(L::Both(1)));
    real.apply(Op::Reset(L::Both(2)));
    assert_eq!(real.calls, [Went::Ok, Went::Ok]);
    let ends = [(L::Both(1), End::Finish), (L::Both(2), End::Reset(RESET))];
    assert_eq!(real.link.script().ends, ends);
    // Each lane is still read; a second end of a half that is over is refused, and hands over nothing.
    assert_eq!(real.session.stats().lanes, 3);
    real.apply(Op::Finish(L::Both(1)));
    real.apply(Op::Reset(L::Both(2)));
    real.apply(Op::Send(L::Both(2)));
    let reset = Went::Ended(EndedBy::Reset);
    assert_eq!(
        real.calls.get(2..),
        Some(&[Went::NotOpen, Went::NotOpen, reset][..])
    );
    assert_eq!(real.link.script().ends.len(), 2);
    // The entry leaves the table when the receiving half ends too, and then the lane is not open.
    real.apply(Op::Event(L::Both(1), LaneEvent::Finished));
    real.apply(Op::Stop(L::Both(2)));
    assert_eq!(real.session.stats().lanes, 1);
    real.apply(Op::Finish(L::Both(1)));
    assert_eq!(real.calls.last(), Some(&Went::NotOpen));
}

#[test]
fn a_stop_needs_an_open_receiving_half_and_a_call_on_a_half_the_lane_lacks_is_wrong_way() {
    let mut real = Real::new(false, limits(0));
    // Before the peer's header: refused, nothing is handed over, and the lane still opens.
    real.apply(Op::Stop(L::Down));
    real.apply(opened(L::Down));
    real.apply(Op::Frame(L::Down));
    assert_eq!(real.calls, [Went::NotOpen]);
    assert_eq!(
        real.seen,
        [(L::Down, Some(LaneEvent::Opened)), (L::Down, None)]
    );
    // After it: whatever the edge still delivers for the lane, the machine sees none of it.
    real.apply(Op::Stop(L::Down));
    real.apply(Op::Frame(L::Down));
    real.apply(Op::Event(L::Down, LaneEvent::Finished));
    real.apply(Op::Stop(L::Down));
    assert_eq!(real.seen.len(), 2);
    assert_eq!(real.link.script().ends, [(L::Down, End::Stop(STOP))]);
    real.apply(Op::Send(L::Up));
    for op in [
        Op::Stop(L::Up),
        Op::Send(L::Down),
        Op::Finish(L::Down),
        Op::Reset(L::Down),
    ] {
        real.apply(op);
    }
    let wrong = [Went::WrongWay; 4];
    let before = [Went::NotOpen, Went::Ok, Went::NotOpen, Went::Ok];
    assert_eq!(real.calls.get(..4), Some(&before[..]));
    assert_eq!(real.calls.get(4..), Some(&wrong[..]));
    assert_eq!(real.link.script().ends.len(), 1);
    assert!(real.failed.is_none());
}

#[test]
fn the_lanes_held_at_once_are_capped_whoever_opens_them_and_a_lane_that_leaves_makes_room() {
    let cap = Limits::default().lanes;
    assert_eq!(cap, 64);
    let mut real = Real::new(false, limits(0));
    // Peer opens with no frame: past the cap the machine is stepped with nothing of the lane.
    for id in 0..=u8::MAX {
        real.apply(opened(L::Both(id)));
    }
    real.apply(Op::Frame(L::Both(u8::MAX)));
    assert_eq!(
        (real.seen.len(), real.session.stats().lanes),
        (cap - 1, cap)
    );
    // A send that would open a lane is refused, an expirable one too; one on a held lane is not.
    let held = [Op::Send(L::Main), Op::Send(L::Both(0))];
    for op in [Op::Send(L::Up), Op::SendUntil(L::Up)]
        .into_iter()
        .chain(held)
    {
        real.apply(op);
    }
    assert_eq!(real.calls, [Went::Full, Went::Full, Went::Ok, Went::Ok]);
    // A lane whose two halves are over leaves, and the next lane opens.
    for op in [
        Op::Reset(L::Both(0)),
        Op::Stop(L::Both(0)),
        Op::SendUntil(L::Up),
    ] {
        real.apply(op);
    }
    assert_eq!(real.calls.get(4..), Some(&[Went::Ok; 3][..]));
    assert!(real.failed.is_none());
}

#[test]
fn a_reset_after_the_finish_was_handed_over_is_not_open_on_a_lane_that_is_still_read() {
    let lane = L::Both(1);
    let mut real = Real::new(false, limits(0));
    for op in [Op::Send(lane), Op::Finish(lane), Op::Reset(lane)] {
        real.apply(op);
    }
    // The edge took the frame and the finish; nothing says the peer has either.
    assert_eq!(real.calls, [Went::Ok, Went::Ok, Went::NotOpen]);
    assert_eq!(real.link.script().ends, [(lane, End::Finish)]);
    // The entry is held for its receiving half, which is still stepped.
    real.apply(Op::Frame(lane));
    assert_eq!((real.session.stats().lanes, real.seen.len()), (2, 1));
    // A finish not handed over yet is still cancelled.
    real.apply(Op::Block(L::Both(2)));
    for op in [
        Op::Send(L::Both(2)),
        Op::Finish(L::Both(2)),
        Op::Reset(L::Both(2)),
    ] {
        real.apply(op);
    }
    assert_eq!(real.calls.get(3..), Some(&[Went::Ok; 3][..]));
    let ends = [(lane, End::Finish), (L::Both(2), End::Reset(RESET))];
    assert_eq!(real.link.script().ends, ends);
}

#[test]
fn a_lane_end_not_handed_over_holds_a_place_among_the_lanes_until_the_edge_has_it() {
    let two = Limits {
        lanes: 2,
        ..limits(0)
    };
    let mut real = Real::new(false, two);
    // Commands with no turn between them: nothing is handed over, and each lane leaves at once.
    for id in 0..50 {
        let lane = L::Both(id);
        for op in [Op::Send(lane), Op::Reset(lane), Op::Stop(lane)] {
            assert!(real.session.command(real.clock.now(), op).is_ok());
        }
        assert_eq!(real.session.stats().lanes, 1);
    }
    assert!(real.link.script().ends.is_empty());
    real.turn();
    // The first lane's two ends held the one place: no other lane opened, and no end was lost.
    let ends = [
        (L::Both(0), End::Reset(RESET)),
        (L::Both(0), End::Stop(STOP)),
    ];
    assert_eq!(real.link.script().ends, ends);
    let later = [Went::Full, Went::NotOpen, Went::NotOpen];
    assert_eq!(real.calls.get(..3), Some(&[Went::Ok; 3][..]));
    assert!(real.calls.chunks(3).skip(1).all(|calls| calls == later));
    // Handed over, they hold nothing: a fresh lane opens.
    real.apply(Op::Send(L::Both(50)));
    assert_eq!(
        (real.calls.len(), real.calls.last()),
        (151, Some(&Went::Ok))
    );
    assert!(real.failed.is_none());
}
