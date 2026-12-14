use std::sync::{Arc, atomic::AtomicU64, atomic::Ordering};

use super::*;
use crate::link::Downlink;

mod lanes {
    use super::*;
    use crate::error::{EndedBy, LinkError};
    use crate::kit::{self, Memory, interleave, permute};
    use crate::link::{Datagrams, Dir, End, Lane, LaneEvent, Protocol, Recv};

    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum L {
        A,
        B,
        N(u32),
        Peer,
    }

    impl Lane for L {
        const MAIN: Self = L::A;

        fn dir(self) -> Dir {
            match self {
                L::Peer => Dir::Down,
                L::N(_) => Dir::Up,
                _ => Dir::Both,
            }
        }
    }

    struct Two;

    impl Protocol for Two {
        type Dial = ();
        type Up = u8;
        type Down = u8;
        type Lane = L;
        type Mode = Datagrams;

        fn size(_frame: &u8) -> usize {
            10
        }
    }

    enum Ask {
        Send(L, u8),
        Until(L, u8, Duration),
        Datagram(u8),
        Finish(L),
        Reset(L),
        Stop(L),
        Clear(L),
        Close,
    }

    /// Does what it is asked and emits every frame it reads; a lane event is 200 and up, a tick 255.
    struct Relay(Option<Duration>);

    impl Machine for Relay {
        type Link = Two;
        type Command = Ask;
        type Event = (L, u8);

        fn step(
            &mut self,
            _now: Duration,
            input: Input<Ask, Two>,
            out: &mut Tx<Two, (L, u8)>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            match input {
                Input::Command(Ask::Send(lane, frame)) => out.send(lane, frame)?,
                Input::Command(Ask::Until(lane, frame, at)) => out.send_until(lane, frame, at)?,
                Input::Command(Ask::Datagram(frame)) => out.datagram(frame),
                Input::Command(Ask::Finish(lane)) => out.finish(lane)?,
                Input::Command(Ask::Reset(lane)) => out.reset(lane, 7)?,
                Input::Command(Ask::Stop(lane)) => out.stop(lane, 9)?,
                Input::Command(Ask::Clear(lane)) => drop(out.clear(lane)),
                Input::Command(Ask::Close) => out.close(None),
                Input::Frame(lane, frame) => out.emit((lane, frame))?,
                Input::Lane(lane, event) => out.emit((
                    lane,
                    match event {
                        LaneEvent::Opened => 200,
                        LaneEvent::Finished => 201,
                        LaneEvent::Reset(_) => 202,
                        _ => 203,
                    },
                ))?,
                Input::Tick => {
                    self.0 = None;
                    out.emit((L::A, 255))?;
                }
                Input::Closed(close) => {
                    let code = close.and_then(|close| u8::try_from(close.code).ok());
                    out.emit((L::A, code.unwrap_or(204)))?;
                }
                _ => {}
            }
            Ok(ControlFlow::Continue(()))
        }

        fn deadline(&self) -> Option<Duration> {
            self.0
        }
    }

    const SEC: Duration = Duration::from_secs(1);
    const FAR: Duration = Duration::from_secs(3600);

    /// A manual clock that fails its test when a poll spins on it and does not return.
    fn clock() -> kit::Manual {
        kit::Manual::capped(1_000_000)
    }

    fn session(deadline: Option<Duration>) -> (LinkSession<Relay>, Memory<Two>) {
        let link = Memory::<Two>::default();
        (
            LinkSession::from_opened(Relay(deadline), link.opened()),
            link,
        )
    }

    fn folded() -> (LinkSession<Folds>, Memory<One>) {
        let link = Memory::<One>::default();
        (LinkSession::from_opened(Folds, link.folded()), link)
    }

    /// How the last turn of a run went.
    #[derive(Debug)]
    enum Last {
        More,
        Done,
        Failed(ProviderError),
    }

    /// Turn until the link is pending, and give the events and how the last turn went.
    fn run<M: Machine>(session: &mut LinkSession<M>, clock: &kit::Manual) -> (Vec<M::Event>, Last) {
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let mut last = Last::More;
        for _ in 0..100_000 {
            match session.poll_turn(cx, clock) {
                Poll::Ready(Ok(ControlFlow::Continue(()))) => {}
                Poll::Ready(Ok(ControlFlow::Break(()))) => {
                    last = Last::Done;
                    break;
                }
                Poll::Ready(Err(error)) => {
                    last = Last::Failed(error);
                    break;
                }
                Poll::Pending => break,
            }
        }
        (std::iter::from_fn(|| session.event()).collect(), last)
    }

    fn failed(last: Last) -> Option<LinkError> {
        match last {
            Last::Failed(ProviderError::Link(error)) => Some(error),
            _ => None,
        }
    }

    fn ask(
        session: &mut LinkSession<Relay>,
        clock: &kit::Manual,
        ask: Ask,
    ) -> Result<ControlFlow<()>, ProviderError> {
        session.command(clock.now(), ask)
    }

    fn link_error(turn: Result<ControlFlow<()>, ProviderError>) -> Option<LinkError> {
        match turn {
            Err(ProviderError::Link(error)) => Some(error),
            _ => None,
        }
    }

    #[test]
    fn a_blocked_lane_stalls_no_other_lane_no_read_and_no_due_tick() {
        let now = clock();
        let (mut session, link) = session(Some(5 * SEC));
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        link.script().inbound.push_back(Recv::Frame(L::A, 9));
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Send(L::A, 2)).is_ok());
        assert!(ask(&mut session, &now, Ask::Datagram(3)).is_ok());
        assert_eq!(run(&mut session, &now).0, [(L::A, 9)]);
        assert_eq!(link.script().sent, [(L::A, 2)]);
        assert_eq!(link.script().datagrams, [3]);
        assert_eq!(session.pending(L::B), 1);
        now.set(6 * SEC);
        assert_eq!(run(&mut session, &now).0, [(L::A, 255)]);
        link.script().blocked.clear();
        run(&mut session, &now);
        assert_eq!(link.script().sent, [(L::A, 2), (L::B, 1)]);
    }

    #[test]
    fn every_expirable_frame_is_taken_in_time_or_counted_and_a_reliable_one_is_never_dropped() {
        let now = clock();
        let (mut session, link) = session(None);
        let limits = Limits {
            expirable_frames: 8,
            reliable_frames: 4,
            stuck: Some(30 * SEC),
            ..Limits::default()
        };
        session = session.with_limits(limits);
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Until(L::B, 2, FAR)).is_ok());
        assert!(ask(&mut session, &now, Ask::Until(L::B, 3, SEC)).is_ok());
        assert!(ask(&mut session, &now, Ask::Send(L::B, 4)).is_ok());
        // The session wakes itself for the expiry: no input and no deadline is needed.
        now.set(2 * SEC);
        run(&mut session, &now);
        let stats = session.stats();
        assert_eq!((stats.expired, stats.dropped_bytes), (1, 10));
        assert_eq!((stats.pending_reliable, stats.pending_expirable), (2, 1));
        assert_eq!(stats.oldest_wait, Some(2 * SEC));
        link.script().blocked.clear();
        run(&mut session, &now);
        assert_eq!(link.script().sent, [(L::B, 1), (L::B, 2), (L::B, 4)]);

        // Over its limit, an expirable frame makes room from the oldest; `clear` drops the rest.
        link.script().blocked.push(L::B);
        for frame in 10..22 {
            assert!(ask(&mut session, &now, Ask::Until(L::B, frame, FAR)).is_ok());
        }
        assert_eq!((session.stats().evicted, session.pending(L::B)), (4, 8));
        assert!(ask(&mut session, &now, Ask::Send(L::B, 30)).is_ok());
        assert!(ask(&mut session, &now, Ask::Clear(L::B)).is_ok());
        assert_eq!((session.stats().cleared, session.pending(L::B)), (8, 1));
        link.script().blocked.clear();
        run(&mut session, &now);
        let stats = session.stats();
        let sent = 2 + 12;
        assert_eq!(
            stats.taken_expirable + stats.expired + stats.evicted + stats.cleared,
            sent
        );
        assert_eq!(stats.taken, 4);

        // Over the reliable limit a send fails with a typed error, and the session is over.
        link.script().blocked.push(L::B);
        for _ in 0..4 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, 0)).is_ok());
        }
        let full = link_error(ask(&mut session, &now, Ask::Send(L::B, 0)));
        assert!(
            matches!(full, Some(LinkError::Full { frames: 4, .. })),
            "{full:?}"
        );
        assert!(matches!(
            ask(&mut session, &now, Ask::Send(L::A, 0)),
            Ok(ControlFlow::Break(()))
        ));
    }

    #[test]
    fn a_lane_that_still_moves_is_never_stuck_and_the_bound_runs_from_its_last_frame_taken() {
        let now = clock();
        let (mut session, link) = session(None);
        // One hand-over a poll: a lane that takes a frame a second.
        session = session.with_limits(Limits {
            budget: 1,
            ..Limits::default()
        });
        run(&mut session, &now);
        for frame in 0..15 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        // The last frame waits 15 s in the queue, past the bound of 10 s, and still leaves.
        for second in 1..=15 {
            now.set(second * SEC);
            assert!(session.poll_turn(cx, &now).is_pending());
            assert_eq!(link.script().sent.len(), second as usize);
        }
        assert_eq!(session.stats().pending_reliable, 0);

        // A lane that took a frame at 19 s and then stops is stuck at 29 s, not 10 s after the queueing.
        link.script().blocked.push(L::B);
        now.set(15 * SEC);
        for frame in 0..2 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        now.set(19 * SEC);
        link.script().blocked.clear();
        assert!(session.poll_turn(cx, &now).is_pending());
        link.script().blocked.push(L::B);
        assert_eq!(link.script().sent.len(), 16);
        now.set(28 * SEC);
        assert!(matches!(run(&mut session, &now).1, Last::More));
        now.set(29 * SEC);
        let stuck = failed(run(&mut session, &now).1);
        assert_eq!(
            stuck,
            Some(LinkError::Stuck {
                lane: "B".into(),
                idle: 10 * SEC
            })
        );
    }

    #[test]
    fn a_lane_that_stops_is_stuck_at_its_own_bound_while_another_lane_stays_busy() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        now.set(2 * SEC);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 0)).is_ok());
        // The main lane takes a frame every second, and datagrams go: neither refreshes the other lane.
        for second in 3..12 {
            now.set(second * SEC);
            assert!(ask(&mut session, &now, Ask::Send(L::A, 1)).is_ok());
            assert!(ask(&mut session, &now, Ask::Datagram(1)).is_ok());
            assert!(matches!(run(&mut session, &now).1, Last::More));
        }
        assert_eq!(link.script().sent.len(), 9);
        now.set(12 * SEC);
        assert!(ask(&mut session, &now, Ask::Send(L::A, 1)).is_ok());
        let stuck = failed(run(&mut session, &now).1);
        assert_eq!(
            stuck,
            Some(LinkError::Stuck {
                lane: "B".into(),
                idle: 10 * SEC
            })
        );
    }

    struct Wakes(AtomicU64);

    impl std::task::Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn one_poll_steps_one_input_and_hands_over_at_most_the_budget_then_wakes_itself() {
        let now = clock();
        let limits = |budget| Limits {
            budget,
            ..Limits::default()
        };
        let (mut session, link) = session(None);
        session = session.with_limits(limits(4));
        run(&mut session, &now);
        for frame in 0..10 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        link.script()
            .inbound
            .extend((0..3).map(|frame| Recv::Frame(L::A, frame)));
        let wakes = Arc::new(Wakes(AtomicU64::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        let cx = &mut Context::from_waker(&waker);
        // One poll: one input stepped, and four frames handed over before and after the step together.
        assert!(session.poll_turn(cx, &now).is_ready());
        assert!(wakes.0.load(Ordering::Relaxed) > 0);
        assert_eq!(std::iter::from_fn(|| session.event()).count(), 1);
        assert_eq!(link.script().inbound.len(), 2);
        assert_eq!(link.script().sent.len(), 4);
        assert_eq!(session.stats().taken, 4);

        // A budget that was enough leaves nothing to come back for: no self-wake.
        let (mut session, link) = self::session(None);
        session = session.with_limits(limits(4));
        run(&mut session, &now);
        for frame in 0..4 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        let wakes = Arc::new(Wakes(AtomicU64::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        let cx = &mut Context::from_waker(&waker);
        assert!(session.poll_turn(cx, &now).is_pending());
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        assert_eq!(link.script().sent.len(), 4);

        // A budget of nothing is a budget of one: the session neither stalls nor spins without sending.
        let (mut session, link) = self::session(None);
        session = session.with_limits(limits(0));
        run(&mut session, &now);
        for frame in 0..3 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        for taken in 1..=3 {
            assert!(session.poll_turn(cx, &now).is_pending());
            assert_eq!(link.script().sent.len(), taken);
        }
    }

    #[test]
    fn one_poll_reads_at_most_the_budget_of_inputs_the_table_drops_then_wakes_itself() {
        let now = clock();
        for (budget, each) in [(4, 4), (0, 1)] {
            // A peer that never stops sending on a lane it never opened: always ready, always dropped.
            let read = Arc::new(AtomicU64::new(0));
            let counted = read.clone();
            let flood = futures::stream::repeat_with(move || {
                let reads = counted.fetch_add(1, Ordering::Relaxed);
                assert!(reads < 1000, "the session reads on past its budget");
                Ok(Recv::Frame(L::B, 0))
            });
            let limits = Limits {
                budget,
                ..Limits::default()
            };
            let opened = Opened::duplex(Memory::<One>::default(), flood);
            let mut session = LinkSession::from_opened(Folds, opened).with_limits(limits);
            let wakes = Arc::new(Wakes(AtomicU64::new(0)));
            let waker = std::task::Waker::from(wakes.clone());
            let cx = &mut Context::from_waker(&waker);
            // The opening is stepped by itself; then each poll reads its budget, steps nothing and comes back.
            assert!(session.poll_turn(cx, &now).is_ready());
            assert_eq!(read.load(Ordering::Relaxed), 0);
            for poll in 1..=3 {
                assert!(session.poll_turn(cx, &now).is_pending());
                assert_eq!(read.load(Ordering::Relaxed), poll * each);
                assert_eq!(wakes.0.load(Ordering::Relaxed), poll);
            }
            assert!(session.event().is_none());
        }
    }

    /// Three polls that are each pending, and the count of the wakes they and anything later give.
    fn asleep<M: Machine>(session: &mut LinkSession<M>, now: &kit::Manual) -> Arc<Wakes> {
        let wakes = Arc::new(Wakes(AtomicU64::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        let cx = &mut Context::from_waker(&waker);
        for _ in 0..3 {
            assert!(session.poll_turn(cx, now).is_pending());
        }
        wakes
    }

    #[test]
    fn the_kits_link_wakes_a_session_for_a_script_that_was_taken_and_never_for_its_own_calls() {
        let now = clock();
        let count = |wakes: &Wakes| wakes.0.load(Ordering::Relaxed);
        let (mut session, link) = session(None);
        run(&mut session, &now);
        // Nothing to do, a send blocked, a frame taken, a flush that does not return: asleep, folded too.
        let idle = asleep(&mut session, &now);
        assert_eq!(count(&idle), 0);
        link.script().blocked.push(L::B);
        assert_eq!(count(&idle), 1);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        let blocked = asleep(&mut session, &now);
        assert!(ask(&mut session, &now, Ask::Send(L::A, 2)).is_ok());
        let sent = asleep(&mut session, &now);
        link.script().flushes = false;
        assert!(ask(&mut session, &now, Ask::Send(L::A, 3)).is_ok());
        let held = asleep(&mut session, &now);
        assert_eq!((count(&blocked), count(&sent), count(&held)), (0, 1, 0));
        // A datagram, a lane's end and a close that does not settle: each call finds a waker saved.
        link.script().flushes = true;
        link.script().settles = false;
        let mut quiet = vec![asleep(&mut session, &now)];
        for step in [Ask::Datagram(4), Ask::Reset(L::B), Ask::Close] {
            assert!(ask(&mut session, &now, step).is_ok());
            quiet.push(asleep(&mut session, &now));
        }
        assert!(quiet.iter().all(|wakes| count(wakes) == 0));
        let script = link.script();
        assert_eq!((script.datagrams.len(), script.ends.len()), (1, 1));

        let (mut session, link) = folded();
        run(&mut session, &now);
        let idle = asleep(&mut session, &now);
        link.script().blocked.push(L::A);
        assert!(session.command(now.now(), 2).is_ok());
        let blocked = asleep(&mut session, &now);
        link.script().blocked.clear();
        let sent = asleep(&mut session, &now);
        assert!(session.command(now.now(), 2).is_ok());
        asleep(&mut session, &now);
        assert_eq!((count(&idle), count(&blocked), count(&sent)), (1, 1, 0));
        link.script().settles = false;
        let quiet = asleep(&mut session, &now);
        assert!(session.command(now.now(), 9).is_ok());
        let closing = asleep(&mut session, &now);
        assert_eq!((count(&quiet), count(&closing)), (0, 0));
    }

    /// Queues one expirable frame for half a second on, then takes a second of the clock in its step.
    struct Slow(kit::Manual);

    impl Machine for Slow {
        type Link = Two;
        type Command = ();
        type Event = ();

        fn step(
            &mut self,
            now: Duration,
            input: Input<(), Two>,
            out: &mut Tx<Two, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            if let Input::Frame(..) = input {
                out.send_until(L::B, 1, now + SEC / 2)?;
                self.0.advance(SEC);
            }
            Ok(ControlFlow::Continue(()))
        }
    }

    #[test]
    fn a_frame_that_expires_during_the_step_that_queued_it_is_not_handed_over() {
        let now = clock();
        let link = Memory::<Two>::default();
        let mut session = LinkSession::from_opened(Slow(now.clone()), link.opened());
        link.script().inbound.push_back(Recv::Frame(L::A, 0));
        assert!(matches!(run(&mut session, &now).1, Last::More));
        assert!(link.script().sent.is_empty());
        let stats = session.stats();
        assert_eq!(
            (stats.expired, stats.taken, stats.pending_expirable),
            (1, 0, 0)
        );
    }

    #[test]
    fn the_byte_caps_are_the_reason_for_an_eviction_and_for_full() {
        let now = clock();
        // Every frame of `Two` is 10 bytes: the frame caps are far away, the byte caps are not.
        let limits = |expirable_bytes| Limits {
            reliable_bytes: 25,
            expirable_bytes,
            ..Limits::default()
        };
        let (mut session, link) = session(None);
        session = session.with_limits(limits(25));
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        for frame in 0..3 {
            assert!(ask(&mut session, &now, Ask::Until(L::B, frame, FAR)).is_ok());
        }
        let stats = session.stats();
        assert_eq!((stats.evicted, stats.dropped_bytes), (1, 10));
        assert_eq!(stats.pending_expirable, 2);
        for frame in 0..2 {
            assert!(ask(&mut session, &now, Ask::Send(L::B, frame)).is_ok());
        }
        let full = link_error(ask(&mut session, &now, Ask::Send(L::B, 2)));
        assert_eq!(
            full,
            Some(LinkError::Full {
                lane: "B".into(),
                frames: 2,
                bytes: 20
            })
        );

        // A frame larger than the whole cap is dropped and counted, and evicts nothing for itself.
        let (mut session, link) = self::session(None);
        session = session.with_limits(limits(15));
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        assert!(ask(&mut session, &now, Ask::Until(L::B, 0, FAR)).is_ok());
        session = session.with_limits(limits(5));
        assert!(ask(&mut session, &now, Ask::Until(L::B, 1, FAR)).is_ok());
        let stats = session.stats();
        assert_eq!((stats.evicted, stats.pending_expirable), (1, 1));
        assert_eq!(session.pending(L::B), 1);
    }

    #[test]
    fn a_finish_follows_its_lanes_frames_a_reset_drops_them_and_a_close_is_orderly() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        link.script().blocked.extend([L::A, L::B]);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Finish(L::B)).is_ok());
        let ended = link_error(ask(&mut session, &now, Ask::Send(L::B, 5)));
        let (lane, by) = ("B".into(), EndedBy::Finished);
        assert_eq!(ended, Some(LinkError::Ended { lane, by }));
        let (mut session, link) = self::session(None);
        run(&mut session, &now);
        link.script().blocked.extend([L::A, L::B]);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Finish(L::B)).is_ok());
        assert!(ask(&mut session, &now, Ask::Send(L::N(1), 2)).is_ok());
        assert!(ask(&mut session, &now, Ask::Reset(L::N(1))).is_ok());
        run(&mut session, &now);
        assert_eq!(link.script().ends, [(L::N(1), End::Reset(7))]);
        assert!(link.script().sent.is_empty());
        assert_eq!(session.stats().cleared, 1);
        link.script().blocked.clear();
        assert!(ask(&mut session, &now, Ask::Close).is_ok());
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().sent, [(L::B, 1)]);
        assert_eq!(
            link.script().ends,
            [(L::N(1), End::Reset(7)), (L::B, End::Finish)]
        );
        assert_eq!(link.script().closed, Some(None));

        let (mut session, _link) = self::session(None);
        let wrong = link_error(ask(&mut session, &now, Ask::Send(L::Peer, 1)));
        assert_eq!(
            wrong,
            Some(LinkError::WrongWay {
                lane: "Peer".into()
            })
        );
    }

    #[test]
    fn the_lane_table_returns_to_its_floor_and_a_stopped_lane_is_over() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        assert!(ask(&mut session, &now, Ask::Send(L::A, 0)).is_ok());
        run(&mut session, &now);
        let floor = session.stats().lanes;
        let mut most = 0;
        for lane in 0..10_000 {
            assert!(ask(&mut session, &now, Ask::Send(L::N(lane), 1)).is_ok());
            match lane % 2 {
                0 => assert!(ask(&mut session, &now, Ask::Finish(L::N(lane))).is_ok()),
                _ => assert!(ask(&mut session, &now, Ask::Reset(L::N(lane))).is_ok()),
            }
            most = most.max(session.stats().lanes);
            run(&mut session, &now);
        }
        assert_eq!((floor, session.stats().lanes, most), (1, 1, 2));
        assert_eq!(link.script().ends.len(), 10_000);

        // The peer stops a lane: its queue is dropped and counted, and the lane is held as over.
        link.script().blocked.push(L::B);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        let cleared = session.stats().cleared;
        let stopped = |lane| Recv::Lane(lane, LaneEvent::Stopped(4));
        link.script().inbound.push_back(stopped(L::B));
        assert_eq!(run(&mut session, &now).0, [(L::B, 203)]);
        assert_eq!(
            (session.pending(L::B), session.stats().cleared - cleared),
            (0, 1)
        );
        link.script().blocked.clear();
        assert_eq!(session.stats().lanes, floor + 1);
        // Until it is let go, a send on a stopped lane is refused, with what ended it.
        let ended = link_error(ask(&mut session, &now, Ask::Send(L::B, 2)));
        let (lane, by) = ("B".into(), EndedBy::PeerStopped);
        assert_eq!(ended, Some(LinkError::Ended { lane, by }));
        // The machine lets it go, by a finish or a reset: the edge is handed nothing, and a
        // two-way lane is held until its receiving half ends too.
        let (mut session, link) = self::session(None);
        run(&mut session, &now);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        link.script().inbound.push_back(stopped(L::B));
        run(&mut session, &now);
        assert!(ask(&mut session, &now, Ask::Finish(L::B)).is_ok());
        assert_eq!(session.stats().lanes, floor + 1);
        let finished = Recv::Lane(L::B, LaneEvent::Finished);
        link.script().inbound.push_back(finished);
        assert_eq!(run(&mut session, &now).0, [(L::B, 201)]);
        assert_eq!(
            (session.stats().lanes, link.script().ends.len()),
            (floor, 0)
        );
        for lane in 10_000..20_000 {
            assert!(ask(&mut session, &now, Ask::Send(L::N(lane), 1)).is_ok());
            run(&mut session, &now);
            link.script().inbound.push_back(stopped(L::N(lane)));
            run(&mut session, &now);
            assert_eq!(session.stats().lanes, floor + 1);
            match lane % 2 {
                0 => assert!(ask(&mut session, &now, Ask::Finish(L::N(lane))).is_ok()),
                _ => assert!(ask(&mut session, &now, Ask::Reset(L::N(lane))).is_ok()),
            }
            assert_eq!(session.stats().lanes, floor);
        }
        // A stop that finds a finish not yet handed over drops it with the queue. The lane is
        // held like any stopped lane, and the stop of a lane already over is not stepped.
        link.script().blocked.push(L::N(1));
        assert!(ask(&mut session, &now, Ask::Send(L::N(1), 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Finish(L::N(1))).is_ok());
        link.script().inbound.push_back(stopped(L::N(1)));
        assert_eq!(run(&mut session, &now).0, [(L::N(1), 203)]);
        assert_eq!(session.stats().lanes, floor + 1);
        assert!(ask(&mut session, &now, Ask::Reset(L::N(1))).is_ok());
        link.script().inbound.push_back(stopped(L::N(1)));
        assert_eq!(run(&mut session, &now).0, []);
        assert_eq!(
            (session.stats().lanes, link.script().ends.len()),
            (floor, 0)
        );
    }

    #[test]
    fn a_stopped_lane_steps_no_frame_and_no_event_and_none_is_made_up() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        link.script()
            .inbound
            .push_back(Recv::Lane(L::Peer, LaneEvent::Opened));
        link.script().inbound.push_back(Recv::Frame(L::Peer, 1));
        assert_eq!(run(&mut session, &now).0, [(L::Peer, 200), (L::Peer, 1)]);
        assert!(ask(&mut session, &now, Ask::Stop(L::Peer)).is_ok());
        link.script().inbound.extend([
            Recv::Frame(L::Peer, 2),
            Recv::Frame(L::A, 3),
            Recv::Lane(L::Peer, LaneEvent::Reset(9)),
        ]);
        assert_eq!(run(&mut session, &now).0, [(L::A, 3)]);
        assert_eq!(link.script().ends, [(L::Peer, End::Stop(9))]);

        // A stop ends the incoming side only: the peer's stop of this side's sending still comes.
        let opened = Recv::Lane(L::B, LaneEvent::Opened);
        link.script().inbound.push_back(opened);
        assert_eq!(run(&mut session, &now).0, [(L::B, 200)]);
        assert!(ask(&mut session, &now, Ask::Stop(L::B)).is_ok());
        link.script().inbound.extend([
            Recv::Frame(L::B, 4),
            Recv::Lane(L::B, LaneEvent::Finished),
            Recv::Lane(L::B, LaneEvent::Stopped(1)),
        ]);
        assert_eq!(run(&mut session, &now).0, [(L::B, 203)]);
        let ended = link_error(ask(&mut session, &now, Ask::Send(L::B, 5)));
        let (lane, by) = ("B".into(), EndedBy::PeerStopped);
        assert_eq!(ended, Some(LinkError::Ended { lane, by }));
    }

    #[test]
    fn map_frames_maps_a_plain_reply_and_refuses_a_link_under_the_same_type() {
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let mut first = |mut opened: Opened<u8>| opened.frames.poll_recv(cx);
        let doubled = |opened: Opened<u8>| {
            opened
                .map_frames(|frames| futures::StreamExt::map(frames, |frame| frame.map(|n| 2 * n)))
        };
        // The three constructors of a plain reply are mapped.
        let stream = Opened::new(futures::stream::iter([Ok(4)]));
        assert!(matches!(
            first(doubled(stream)),
            Poll::Ready(Ok(Recv::Frame(crate::link::Sole, 8)))
        ));
        assert!(matches!(
            first(doubled(Opened::once(Ok(4)))),
            Poll::Ready(Ok(Recv::Frame(crate::link::Sole, 8)))
        ));
        let failed = first(doubled(Opened::failed(ProviderError::Truncated)));
        assert!(matches!(failed, Poll::Ready(Err(ProviderError::Truncated))));
        // The three constructors of a link are refused: the link is dropped, and the reply is one failure.
        let link = Memory::<Downlink<u8>>::default();
        link.script()
            .inbound
            .push_back(Recv::Frame(crate::link::Sole, 4));
        let makes: [fn(&Memory<Downlink<u8>>) -> Opened<u8>; 3] = [
            |link| link.ordered(),
            |link| link.folded(),
            |link| link.opened(),
        ];
        for make in makes {
            let refused = first(doubled(make(&link)));
            let Poll::Ready(Err(ProviderError::Link(refused))) = refused else {
                unreachable!("a link was mapped into a stream of frames")
            };
            assert!(matches!(refused, LinkError::Unsupported { .. }));
            assert_eq!(link.links(), 0);
        }
        assert_eq!(link.script().inbound.len(), 1);
    }

    #[test]
    fn a_drop_an_abort_and_a_close_dropped_before_its_end_left_start_no_orderly_end() {
        let now = clock();
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let untouched = |link: &Memory<Two>| {
            let script = link.script();
            script.sent.is_empty() && script.ends.is_empty() && script.closed.is_none()
        };
        let busy = || {
            let (mut session, link) = session(None);
            run(&mut session, &now);
            link.script().blocked.extend([L::A, L::B]);
            assert!(ask(&mut session, &now, Ask::Send(L::A, 1)).is_ok());
            assert!(ask(&mut session, &now, Ask::Send(L::B, 2)).is_ok());
            assert!(ask(&mut session, &now, Ask::Finish(L::B)).is_ok());
            run(&mut session, &now);
            assert_eq!(link.links(), 1);
            (session, link)
        };
        // A drop.
        let (session, link) = busy();
        drop(session);
        assert!(link.links() == 0 && untouched(&link));
        // An abort of a link with several lanes in use: every later turn and command is the end.
        let (mut session, link) = busy();
        session.abort();
        assert!(link.links() == 0 && untouched(&link));
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        let after = ask(&mut session, &now, Ask::Send(L::A, 3));
        assert!(matches!(after, Ok(ControlFlow::Break(()))));
        assert!(untouched(&link));
        // A close whose future is dropped while its frames still wait: the link is dropped, unfinished.
        let (session, link) = busy();
        let mut closing = Box::pin(session.close(&now));
        assert!(closing.as_mut().poll(cx).is_pending());
        drop(closing);
        assert!(link.links() == 0 && untouched(&link));
        // A step that fails.
        let (mut session, link) = busy();
        assert!(ask(&mut session, &now, Ask::Send(L::Peer, 1)).is_err());
        assert!(link.links() == 0 && untouched(&link));
    }

    #[test]
    fn a_close_that_times_out_or_is_dropped_after_its_status_left_has_still_sent_it() {
        let now = clock();
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let bye = Some(Some(Close::new(1000, "bye")));
        for timed_out in [true, false] {
            let (mut session, link) = folded();
            run(&mut session, &now);
            link.script().settles = false;
            assert!(session.command(now.now(), 9).is_ok());
            let mut closing = Box::pin(session.close(&now));
            assert!(closing.as_mut().poll(cx).is_pending());
            // The status is with the sink: to the peer the end may already look orderly.
            assert_eq!(link.script().closed, bye);
            if timed_out {
                now.advance(10 * SEC);
                let Poll::Ready(closed) = closing.as_mut().poll(cx) else {
                    unreachable!("the close is still pending at its bound")
                };
                assert!(matches!(
                    closed,
                    Err(ProviderError::Link(LinkError::CloseTimedOut(_)))
                ));
            }
            drop(closing);
            // The caller was told the truth, and the link is gone; the status is not taken back.
            assert_eq!(link.links(), 0);
            assert_eq!(link.script().closed, bye);
        }
    }

    #[test]
    fn a_close_waits_for_a_link_that_is_still_opening_and_drops_nothing_queued_for_it() {
        use std::sync::atomic::AtomicBool;
        let now = clock();
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let opening = |link: &Memory<Two>, gate: &Arc<AtomicBool>| {
            let (link, gate) = (link.clone(), gate.clone());
            Opening::new(std::future::poll_fn(move |_| {
                match gate.load(Ordering::Relaxed) {
                    true => Poll::Ready(Ok(link.opened())),
                    false => Poll::Pending,
                }
            }))
        };
        let (link, gate) = (Memory::<Two>::default(), Arc::new(AtomicBool::new(false)));
        let mut session = LinkSession::new(Relay(None), opening(&link, &gate));
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        let mut closing = Box::pin(session.close(&now));
        assert!(closing.as_mut().poll(cx).is_pending());
        gate.store(true, Ordering::Relaxed);
        assert!(matches!(closing.as_mut().poll(cx), Poll::Ready(Ok(_))));
        assert_eq!(link.script().sent, [(L::B, 1)]);
        assert_eq!(link.script().closed, Some(None));

        // An opening that never completes is bounded like any close.
        let (link, gate) = (Memory::<Two>::default(), Arc::new(AtomicBool::new(false)));
        let mut session = LinkSession::new(Relay(None), opening(&link, &gate));
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        let mut closing = Box::pin(session.close(&now));
        assert!(closing.as_mut().poll(cx).is_pending());
        now.advance(10 * SEC);
        assert!(matches!(
            closing.as_mut().poll(cx),
            Poll::Ready(Err(ProviderError::Link(LinkError::CloseTimedOut(_))))
        ));
    }

    #[test]
    fn a_links_close_status_reaches_the_machine_and_a_read_error_fails_a_folded_close() {
        use futures::SinkExt;
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        let close = Close::new(77, "done");
        link.script().inbound.push_back(Recv::Closed(Some(close)));
        let (events, last) = run(&mut session, &now);
        assert_eq!(events, [(L::A, 77)]);
        assert!(matches!(last, Last::Done));

        // A folded close settles on the peer's close or the stream's end, not on a read error.
        let up = futures::sink::drain().sink_map_err(|never| match never {});
        let down = futures::stream::iter([Err(ProviderError::Truncated)]);
        let session = LinkSession::from_opened(Folds, Opened::duplex(up, down));
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let mut closing = Box::pin(session.close(&now));
        assert!(matches!(
            closing.as_mut().poll(cx),
            Poll::Ready(Err(ProviderError::Truncated))
        ));
    }

    #[test]
    fn a_link_with_real_lanes_and_no_datagrams_keeps_its_lanes_apart_and_ends_each() {
        let now = clock();
        let link = Memory::<One>::default();
        let mut session = LinkSession::from_opened(Folds, link.ordered());
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        for command in [0, 1, 2] {
            assert!(session.command(now.now(), command).is_ok());
        }
        run(&mut session, &now);
        // The control lane is not behind the blocked audio lane, and each frame is on its own lane.
        assert_eq!(link.script().sent, [(L::A, CANCEL)]);
        link.script().blocked.clear();
        assert!(session.command(now.now(), 4).is_ok());
        run(&mut session, &now);
        assert_eq!(
            link.script().sent.get(1..),
            Some(&[(L::B, APPEND), (L::B, COMMIT), (L::B, CREATE)][..])
        );
        assert_eq!(link.script().ends, [(L::B, End::Finish)]);
        assert!(session.command(now.now(), 9).is_ok());
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().closed, Some(Some(Close::new(1000, "bye"))));
    }

    #[test]
    fn datagrams_are_taken_refused_or_evicted_and_each_is_counted() {
        let now = clock();
        let (mut session, link) = session(None);
        session = session.with_limits(Limits {
            datagrams: 4,
            events: 2,
            ..Limits::default()
        });
        run(&mut session, &now);
        link.script().room = 3;
        for frame in 0..6 {
            assert!(ask(&mut session, &now, Ask::Datagram(frame)).is_ok());
        }
        run(&mut session, &now);
        let stats = session.stats();
        assert_eq!(
            (stats.datagrams_taken, stats.refused, stats.evicted),
            (3, 1, 2)
        );
        assert_eq!(link.script().datagrams, [2, 3, 4]);

        // With two events untaken the link is not read; taking them reads on.
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        link.script()
            .inbound
            .extend((0..5).map(|frame| Recv::Frame(L::A, frame)));
        while session.poll_turn(cx, &now).is_ready() {}
        assert_eq!(link.script().inbound.len(), 3);
        let taken: Vec<_> = std::iter::from_fn(|| session.event()).collect();
        assert_eq!(taken, [(L::A, 0), (L::A, 1)]);
        assert_eq!(run(&mut session, &now).0, [(L::A, 2), (L::A, 3)]);
        assert_eq!(run(&mut session, &now).0, [(L::A, 4)]);
        assert!(link.script().inbound.is_empty());
    }

    #[test]
    fn a_finish_the_edge_was_handed_stays_sent_when_the_session_is_then_aborted() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(ask(&mut session, &now, Ask::Finish(L::B)).is_ok());
        run(&mut session, &now);
        let finished = [(L::B, End::Finish)];
        assert_eq!(link.script().ends, finished);
        // The abort starts no new end, and takes nothing back: the peer may read the lane as finished.
        assert!(ask(&mut session, &now, Ask::Send(L::A, 2)).is_ok());
        session.abort();
        assert_eq!(link.links(), 0);
        let script = link.script();
        assert_eq!(
            (&script.ends[..], script.closed.clone()),
            (&finished[..], None)
        );
        assert_eq!(script.sent, [(L::B, 1)]);
    }

    #[test]
    fn once_a_step_closed_the_link_it_is_not_read_again() {
        let now = clock();
        let (mut session, link) = session(None);
        run(&mut session, &now);
        link.script().settles = false;
        assert!(ask(&mut session, &now, Ask::Close).is_ok());
        link.script()
            .inbound
            .extend((0..3).map(|frame| Recv::Frame(L::A, frame)));
        // The close is pending: what the peer still sends is left with the edge.
        let (events, last) = run(&mut session, &now);
        assert!(events.is_empty() && matches!(last, Last::More));
        assert_eq!(link.script().inbound.len(), 3);
        link.script().settles = true;
        let (events, last) = run(&mut session, &now);
        assert!(events.is_empty() && matches!(last, Last::Done));
        assert_eq!(link.script().closed, Some(None));
    }

    #[test]
    fn a_bound_too_long_for_the_clock_to_reach_arms_no_timer_and_ends_nothing() {
        let now = clock();
        now.set(SEC);
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let unbounded = || {
            let (session, link) = session(None);
            let stuck = Some(Duration::MAX);
            let limits = Limits {
                stuck,
                ..Limits::default()
            };
            (session.with_limits(limits), link)
        };
        // A blocked send, then the machine's close behind it.
        let (mut session, link) = unbounded();
        run(&mut session, &now);
        link.script().blocked.push(L::B);
        assert!(ask(&mut session, &now, Ask::Send(L::B, 1)).is_ok());
        assert!(matches!(run(&mut session, &now).1, Last::More));
        assert!(ask(&mut session, &now, Ask::Close).is_ok());
        assert!(matches!(run(&mut session, &now).1, Last::More));
        now.advance(FAR);
        assert!(matches!(run(&mut session, &now).1, Last::More));
        // The owner's close.
        let (mut session, link) = unbounded();
        run(&mut session, &now);
        link.script().settles = false;
        let mut closing = Box::pin(session.close(&now));
        assert!(closing.as_mut().poll(cx).is_pending());
        now.advance(FAR);
        assert!(closing.as_mut().poll(cx).is_pending());
    }

    /// Ends at its first frame: after a last frame of its own, and for a frame other than 0 a
    /// close.
    struct Leaves;

    impl Machine for Leaves {
        type Link = Two;
        type Command = ();
        type Event = ();

        fn step(
            &mut self,
            _now: Duration,
            input: Input<(), Two>,
            out: &mut Tx<Two, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            let Input::Frame(_, frame) = input else {
                return Ok(ControlFlow::Continue(()));
            };
            out.send(L::A, 1)?;
            if frame != 0 {
                out.close(Some(Close::new(1000, "bye")));
            }
            Ok(ControlFlow::Break(()))
        }
    }

    #[test]
    fn the_step_that_ends_a_session_on_a_live_link_has_what_it_queued_handed_over() {
        let now = clock();
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let leaves = |frame| {
            let link = Memory::<Two>::default();
            link.script().inbound.push_back(Recv::Frame(L::A, frame));
            (LinkSession::from_opened(Leaves, link.opened()), link)
        };
        // A ready edge takes the frame in the turn of the step that queued it.
        let (mut session, link) = leaves(0);
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().sent, [(L::A, 1)]);
        assert_eq!(link.script().closed, None);
        // A close that step asked for is driven in the same turn, after the frame.
        let (mut session, link) = leaves(9);
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().sent, [(L::A, 1)]);
        assert_eq!(link.script().closed, Some(Some(Close::new(1000, "bye"))));
        // What the edge could not take then is handed over by no later turn, and by the owner's close.
        let (mut session, link) = leaves(0);
        link.script().blocked.push(L::A);
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        link.script().blocked.clear();
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert!(link.script().sent.is_empty());
        let mut closing = Box::pin(session.close(&now));
        assert!(matches!(closing.as_mut().poll(cx), Poll::Ready(Ok(_))));
        assert_eq!(link.script().sent, [(L::A, 1)]);
    }

    /// Stops the first lane its peer opens, and ends.
    struct Declines;

    impl Machine for Declines {
        type Link = Two;
        type Command = ();
        type Event = ();

        fn step(
            &mut self,
            _now: Duration,
            input: Input<(), Two>,
            out: &mut Tx<Two, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            let Input::Lane(lane, LaneEvent::Opened) = input else {
                return Ok(ControlFlow::Continue(()));
            };
            out.stop(lane, 9)?;
            Ok(ControlFlow::Break(()))
        }
    }

    #[test]
    fn a_lane_end_alone_is_handed_over_in_the_turn_of_the_step_that_made_it() {
        let now = clock();
        let link = Memory::<Two>::default();
        let opened = Recv::Lane(L::Peer, LaneEvent::Opened);
        link.script().inbound.push_back(opened);
        let mut session = LinkSession::from_opened(Declines, link.opened());
        // Nothing is queued and no lane is finishing: the stop is all that waits for the edge.
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().ends, [(L::Peer, End::Stop(9))]);
    }

    /// A wire whose every frame reports the largest size there is.
    struct Vast;

    impl Protocol for Vast {
        type Dial = ();
        type Up = u8;
        type Down = u8;
        type Lane = L;
        type Mode = Datagrams;

        fn size(_frame: &u8) -> usize {
            usize::MAX
        }
    }

    /// Sends three datagrams for each command.
    struct Sprays;

    impl Machine for Sprays {
        type Link = Vast;
        type Command = ();
        type Event = ();

        fn step(
            &mut self,
            _now: Duration,
            input: Input<(), Vast>,
            out: &mut Tx<Vast, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            if let Input::Command(()) = input {
                (0..3).for_each(|frame| out.datagram(frame));
            }
            Ok(ControlFlow::Continue(()))
        }
    }

    #[test]
    fn dropped_datagrams_of_the_largest_size_overflow_no_count() {
        let now = clock();
        let link = Memory::<Vast>::default();
        link.script().room = 0;
        let limits = Limits {
            datagrams: 2,
            ..Limits::default()
        };
        let mut session = LinkSession::from_opened(Sprays, link.opened()).with_limits(limits);
        run(&mut session, &now);
        // One is evicted for room, the edge refuses the two that stayed, then four more are evicted.
        assert!(session.command(now.now(), ()).is_ok());
        run(&mut session, &now);
        assert!(session.command(now.now(), ()).is_ok());
        assert!(session.command(now.now(), ()).is_ok());
        let stats = session.stats();
        assert_eq!((stats.evicted, stats.refused), (5, 2));
        assert!(stats.dropped_bytes >= usize::MAX as u64);
    }

    #[test]
    fn a_folded_link_whose_stream_ended_is_closed_without_reading_it_again() {
        use futures::SinkExt;
        let now = clock();
        let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
        let ends: [fn() -> Option<Result<Recv<u8, L>, ProviderError>>; 3] = [
            || None,
            || Some(Ok(Recv::Closed(None))),
            || Some(Err(ProviderError::Truncated)),
        ];
        for end in ends {
            // Not fused: a poll after its end fails the test.
            let mut ended = false;
            let down = futures::stream::poll_fn(move |_| {
                let again = std::mem::replace(&mut ended, true);
                assert!(!again, "a stream that ended was polled again");
                Poll::Ready(end())
            });
            let up = futures::sink::drain().sink_map_err(|never| match never {});
            let mut session = LinkSession::from_opened(Folds, Opened::duplex(up, down));
            assert!(matches!(run(&mut session, &now).1, Last::Done));
            let mut closing = Box::pin(session.close(&now));
            // The peer's end leaves a link to close; a read that failed dropped it unsettled.
            let failed = matches!(end(), Some(Err(_)));
            let closed = closing.as_mut().poll(cx).map(|closed| closed.err());
            match (failed, closed) {
                (false, Poll::Ready(None)) => {}
                (true, Poll::Ready(Some(error))) => assert!(unsupported(&error), "{error:?}"),
                (_, closed) => panic!("{closed:?}"),
            }
        }
    }

    fn unsupported(error: &ProviderError) -> bool {
        matches!(error, ProviderError::Link(LinkError::Unsupported { .. }))
    }

    /// Sends a frame when its link ends, and goes on.
    struct Parting;

    impl Machine for Parting {
        type Link = Two;
        type Command = ();
        type Event = ();

        fn step(
            &mut self,
            _now: Duration,
            input: Input<(), Two>,
            out: &mut Tx<Two, ()>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            if let Input::Closed(_) = input {
                out.send(L::A, 1)?;
            }
            Ok(ControlFlow::Continue(()))
        }
    }

    #[test]
    fn a_step_given_the_links_end_has_nothing_it_queued_handed_over() {
        let now = clock();
        let link = Memory::<Two>::default();
        let mut session = LinkSession::from_opened(Parting, link.opened());
        run(&mut session, &now);
        link.script().inbound.push_back(Recv::Closed(None));
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert!(link.script().sent.is_empty());
    }

    /// A one-socket protocol: control is the main lane, audio the other.
    struct One;

    impl Protocol for One {
        type Dial = ();
        type Up = u8;
        type Down = u8;
        type Lane = L;
        type Mode = crate::link::Ordered;
    }

    const APPEND: u8 = 1;
    const COMMIT: u8 = 100;
    const CREATE: u8 = 101;
    const CANCEL: u8 = 102;

    /// 0: an append on the audio lane. 1: end of speech. 2: a cut. 3 to 8: lane ends. 9: a close.
    struct Folds;

    impl Machine for Folds {
        type Link = One;
        type Command = u8;
        type Event = u8;

        fn step(
            &mut self,
            now: Duration,
            input: Input<u8, One>,
            out: &mut Tx<One, u8>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            match input {
                Input::Command(0) => out.send_until(L::B, APPEND, now + SEC)?,
                Input::Command(1) => {
                    out.send(L::B, COMMIT)?;
                    out.send(L::B, CREATE)?;
                }
                Input::Command(2) => out.send(L::A, CANCEL)?,
                // The wrong machine: the commit on the control lane, away from its appends.
                Input::Command(7) => {
                    out.send(L::A, COMMIT)?;
                    out.send(L::A, CREATE)?;
                }
                Input::Command(3) => out.stop(L::A, 1)?,
                Input::Command(4) => out.finish(L::B)?,
                Input::Command(5) => out.reset(L::B, 1)?,
                Input::Command(6) => out.reset(L::A, 1)?,
                Input::Command(8) => out.finish(L::A)?,
                Input::Command(_) => out.close(Some(Close::new(1000, "bye"))),
                Input::Frame(_, frame) => out.emit(frame)?,
                _ => {}
            }
            Ok(ControlFlow::Continue(()))
        }
    }

    #[test]
    fn on_a_folded_link_a_commit_follows_its_appends_and_a_cancel_passes_them() {
        let now = clock();
        let (mut session, link) = folded();
        run(&mut session, &now);
        link.script().blocked.push(L::A);
        for command in [0, 0, 0, 1, 2] {
            assert!(session.command(now.now(), command).is_ok());
        }
        run(&mut session, &now);
        assert!(link.script().sent.is_empty());
        // One frame leaves per flush: while the flush is pending nothing else is offered.
        link.script().blocked.clear();
        link.script().flushes = false;
        run(&mut session, &now);
        let sent = |link: &Memory<One>| -> Vec<u8> {
            link.script().sent.iter().map(|(_, frame)| *frame).collect()
        };
        assert_eq!(sent(&link), [CANCEL]);
        link.script().flushes = true;
        run(&mut session, &now);
        assert_eq!(
            sent(&link),
            [CANCEL, APPEND, APPEND, APPEND, COMMIT, CREATE]
        );

        // Appends that expire leave; the commit behind them does not wait for ever.
        link.script().blocked.push(L::A);
        for command in [0, 0, 1] {
            assert!(session.command(now.now(), command).is_ok());
        }
        now.advance(2 * SEC);
        link.script().blocked.clear();
        run(&mut session, &now);
        assert_eq!(sent(&link).get(6..), Some(&[COMMIT, CREATE][..]));
        assert_eq!(session.stats().expired, 2);
    }

    #[test]
    fn a_commit_sent_on_the_control_lane_passes_the_audio_it_commits() {
        let now = clock();
        let (mut session, link) = folded();
        run(&mut session, &now);
        link.script().blocked.push(L::A);
        for command in [0, 0, 0, 7] {
            assert!(session.command(now.now(), command).is_ok());
        }
        link.script().blocked.clear();
        run(&mut session, &now);
        let sent: Vec<u8> = link.script().sent.iter().map(|(_, frame)| *frame).collect();
        assert_eq!(sent, [COMMIT, CREATE, APPEND, APPEND, APPEND]);
    }

    #[test]
    fn a_folded_link_refuses_the_ends_it_cannot_do_and_sends_its_close_status() {
        let now = clock();
        for (command, what) in [
            (3, "stop on a folded lane"),
            (4, "finish on a folded lane"),
            (5, "reset on a folded lane"),
            (6, "reset of the main lane on a folded link"),
        ] {
            let (mut session, link) = folded();
            run(&mut session, &now);
            // The lane is in use: the end of a lane the session does not hold is nothing.
            assert!(session.command(now.now(), 0).is_ok());
            assert!(session.command(now.now(), command).is_ok());
            let refused = failed(run(&mut session, &now).1);
            assert!(
                matches!(&refused, Some(LinkError::Unsupported { what: got, .. }) if *got == what),
                "{refused:?}"
            );
            // An abort, told as one: the link is dropped with no close, and never read as an orderly end.
            assert_eq!((link.links(), link.script().closed.clone()), (0, None));
        }
        // A finish of the main lane closes the sink and goes on reading; a later send is refused.
        let (mut session, link) = folded();
        run(&mut session, &now);
        assert!(session.command(now.now(), 2).is_ok());
        assert!(session.command(now.now(), 8).is_ok());
        link.script().inbound.push_back(Recv::Frame(L::A, 5));
        let (events, last) = run(&mut session, &now);
        assert!(events == [5] && matches!(last, Last::More));
        assert_eq!(link.script().sent, [(L::A, CANCEL)]);
        assert_eq!(link.script().closed, Some(None));
        let ended = link_error(session.command(now.now(), 2));
        let (lane, by) = ("A".into(), EndedBy::Finished);
        assert_eq!(ended, Some(LinkError::Ended { lane, by }));
        let (mut session, link) = folded();
        run(&mut session, &now);
        assert!(session.command(now.now(), 9).is_ok());
        // The close settles when the peer's side ended too.
        assert!(matches!(run(&mut session, &now).1, Last::More));
        link.script().inbound.push_back(Recv::Closed(None));
        assert!(matches!(run(&mut session, &now).1, Last::Done));
        assert_eq!(link.script().closed, Some(Some(Close::new(1000, "bye"))));
    }

    #[test]
    fn a_close_status_the_sink_cannot_carry_fails_the_close_before_the_sink_is_closed() {
        let now = clock();
        let (mut session, link) = folded();
        link.script().refuses = true;
        run(&mut session, &now);
        assert!(session.command(now.now(), 2).is_ok());
        assert!(session.command(now.now(), 9).is_ok());
        let refused = failed(run(&mut session, &now).1);
        assert!(
            matches!(&refused, Some(LinkError::Unsupported { lane: None, .. })),
            "{refused:?}"
        );
        // The frame queued before the close left; the sink was never closed in order.
        assert_eq!(link.script().sent, [(L::A, CANCEL)]);
        assert_eq!(link.script().closed, None);
    }

    #[test]
    fn a_folded_link_refuses_a_close_status_once_its_main_lane_finished() {
        let now = clock();
        let what = "a close status after the main lane finished";
        // The sink closed for the finish, or is still closing: neither takes the status.
        for settles in [true, false] {
            let (mut session, link) = folded();
            run(&mut session, &now);
            link.script().settles = settles;
            assert!(session.command(now.now(), 8).is_ok());
            assert!(matches!(run(&mut session, &now).1, Last::More));
            assert_eq!(link.script().closed, settles.then_some(None));
            assert!(session.command(now.now(), 9).is_ok());
            // The peer's end would settle a close that had dropped the status in silence.
            link.script().inbound.push_back(Recv::Closed(None));
            let refused = failed(run(&mut session, &now).1);
            assert!(
                matches!(&refused, Some(LinkError::Unsupported { what: got, .. }) if *got == what),
                "{refused:?}"
            );
            assert_eq!(link.script().closed, settles.then_some(None));
            assert_eq!(link.links(), 0);
        }
    }

    #[test]
    fn a_folded_close_gives_the_poll_back_while_the_peer_never_stops_sending() {
        use futures::SinkExt;
        let now = clock();
        for by_machine in [true, false] {
            // Always ready with an ordinary frame; a close that reads it without end fails here.
            let reads = AtomicU64::new(0);
            let down = futures::stream::poll_fn(move |_| {
                let read = reads.fetch_add(1, Ordering::Relaxed);
                assert!(
                    read < 100_000,
                    "one poll of a folded close reads without end"
                );
                Poll::Ready(Some(Ok(Recv::Frame(L::A, 0))))
            });
            let up = futures::sink::drain().sink_map_err(|never| match never {});
            let mut session = LinkSession::from_opened(Folds, Opened::duplex(up, down));
            let wakes = Arc::new(Wakes(AtomicU64::new(0)));
            let waker = std::task::Waker::from(wakes.clone());
            let cx = &mut Context::from_waker(&waker);
            let timed_out = |closed: Poll<Result<ControlFlow<()>, ProviderError>>| match closed {
                Poll::Ready(turn) => link_error(turn) == Some(LinkError::CloseTimedOut(10 * SEC)),
                Poll::Pending => false,
            };
            if by_machine {
                assert!(session.command(now.now(), 9).is_ok());
                // The link opens, then the close is driven: it returns, and asks to be polled again.
                assert!(session.poll_turn(cx, &now).is_ready());
                assert!(session.poll_turn(cx, &now).is_pending());
                assert!(wakes.0.load(Ordering::Relaxed) > 0);
                now.advance(10 * SEC);
                assert!(timed_out(session.poll_turn(cx, &now)));
            } else {
                let mut closing = Box::pin(session.close(&now));
                assert!(closing.as_mut().poll(cx).is_pending());
                assert!(wakes.0.load(Ordering::Relaxed) > 0);
                now.advance(10 * SEC);
                let closed = closing.as_mut().poll(cx);
                assert!(timed_out(
                    closed.map(|closed| closed.map(|_| ControlFlow::Break(())))
                ));
            }
        }
    }

    /// Ends a reply when its lane finishes (right), or when a control frame says so (wrong).
    struct Replies {
        by_control: bool,
        audio: u32,
    }

    impl Machine for Replies {
        type Link = Two;
        type Command = u8;
        type Event = (u8, u32);

        fn step(
            &mut self,
            _now: Duration,
            input: Input<u8, Two>,
            out: &mut Tx<Two, (u8, u32)>,
        ) -> Result<ControlFlow<()>, ProviderError> {
            match input {
                Input::Command(frame) => {
                    out.send(L::N(u32::from(frame % 3)), frame)?;
                }
                Input::Frame(L::B, _) => self.audio += 1,
                Input::Lane(L::B, LaneEvent::Finished) if !self.by_control => {
                    out.emit((0, self.audio))?;
                }
                Input::Frame(L::A, done) if self.by_control => out.emit((done, self.audio))?,
                _ => {}
            }
            Ok(ControlFlow::Continue(()))
        }
    }

    /// The events and the per-lane sequences of one run under `seed`.
    fn replies(seed: u64, by_control: bool) -> (Vec<(u8, u32)>, Vec<Vec<u8>>) {
        let now = clock();
        let link = Memory::<Two>::default();
        let machine = Replies {
            by_control,
            audio: 0,
        };
        let mut session = LinkSession::from_opened(machine, link.opened());
        let audio = (0..20).map(|frame| Recv::Frame(L::B, frame));
        let audio = [Recv::Lane(L::B, LaneEvent::Opened)]
            .into_iter()
            .chain(audio)
            .chain([Recv::Lane(L::B, LaneEvent::Finished)])
            .collect();
        let control = vec![Recv::Frame(L::A, 0)];
        link.script().inbound = interleave(seed, vec![audio, control]).into();
        link.script().shuffle = Some(seed | 1);
        for frame in 0..30 {
            assert!(session.command(now.now(), frame).is_ok());
        }
        let (events, _) = run(&mut session, &now);
        let sent = link.script().sent.clone();
        let lanes = (0..3).map(|lane| {
            let of = sent.iter().filter(|(of, _)| *of == L::N(lane));
            of.map(|(_, frame)| *frame).collect()
        });
        (events, lanes.collect())
    }

    #[test]
    fn a_machine_that_relies_on_order_between_lanes_fails_under_permutation() {
        assert_eq!(permute(0..500, |seed| replies(seed, false)), Ok(()));
        let differs = permute(0..500, |seed| replies(seed, true));
        assert!(
            differs.is_err(),
            "the wrong machine passed every interleaving"
        );
        // The outbound hand-over order between lanes did vary, and no lane's own order did.
        let orders = (0..50).map(|seed| {
            let link = Memory::<Two>::default();
            let machine = Replies {
                by_control: false,
                audio: 0,
            };
            let mut session = LinkSession::from_opened(machine, link.opened());
            link.script().shuffle = Some(seed | 1);
            for frame in 0..30 {
                assert!(session.command(Duration::ZERO, frame).is_ok());
            }
            run(&mut session, &clock());
            link.script().sent.clone()
        });
        let orders: std::collections::HashSet<_> = orders.collect();
        assert!(orders.len() > 1, "the hand-over order never varied");
    }
}
