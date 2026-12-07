use std::sync::{Arc, Mutex};

use super::fold::{DISCARDS, Down, Drain};
use super::*;

/// What a call of the reading side is, for the loops below.
#[derive(Clone, Copy, Debug)]
enum Call {
    Reads,
    Drain,
    Discarded,
    Ended,
}

const CALLS: [Call; 4] = [Call::Reads, Call::Drain, Call::Discarded, Call::Ended];

/// Make `call` of `state`: the state after it, and whether it lets the stream be polled.
fn call(state: Down, call: Call) -> (Down, bool) {
    match call {
        Call::Reads => (state, state.reads().is_ok()),
        Call::Drain => {
            let (state, drain) = state.drain();
            (state, drain == Drain::Poll)
        }
        Call::Discarded => {
            let (state, drain) = state.discarded();
            (state, drain == Drain::Poll)
        }
        Call::Ended => (state.ended(), false),
    }
}

#[test]
fn every_state_of_the_reading_side_polls_nothing_after_its_end_and_a_drain_yields() {
    let mut states = vec![Down::Ended];
    states.extend((0..=u8::MAX).map(|discards| Down::Open { discards }));
    for state in states {
        for asked in CALLS {
            let (next, polls) = call(state, asked);
            let what = format!("{state:?} {asked:?}: {next:?}, {polls}");
            // A stream that ended is never polled, and stays ended.
            if state == Down::Ended {
                assert!(!polls && next == Down::Ended, "{what}");
            }
            // A drain that discarded its share polls no more in this poll.
            if let (Down::Open { discards }, Call::Discarded) = (state, asked) {
                assert_eq!(polls, discards < DISCARDS - 1, "{what}");
            }
        }
        // A drain counts from nothing, and settles on a stream that ended.
        let settled = state == Down::Ended;
        assert_eq!(state.drain().1 == Drain::Settled, settled, "{state:?}");
        assert_eq!(state.drain().0 == Down::OPEN, !settled, "{state:?}");
    }
}

#[test]
fn every_sequence_of_calls_of_the_reading_side_keeps_its_two_rules() {
    // Every sequence of 7 calls: 16,384 of them.
    let depth = 7;
    for sequence in 0..CALLS.len().pow(depth) {
        let (mut state, mut ended, mut polled) = (Down::OPEN, false, 0_usize);
        let mut digits = sequence;
        for _ in 0..depth {
            let Some(asked) = CALLS.get(digits % CALLS.len()).copied() else {
                continue;
            };
            digits /= CALLS.len();
            let (next, polls) = call(state, asked);
            assert!(
                !(ended && polls),
                "sequence {sequence}: polled after the end"
            );
            ended |= matches!(asked, Call::Ended);
            polled = match asked {
                Call::Drain => usize::from(polls),
                Call::Discarded => polled + usize::from(polls),
                Call::Reads | Call::Ended => polled,
            };
            assert!(polled <= usize::from(DISCARDS), "sequence {sequence}");
            state = next;
        }
    }
    // One poll of a close reads its share and no more, however long the peer sends.
    let (mut state, mut drain) = Down::OPEN.drain();
    let mut polled = 0;
    while drain == Drain::Poll && polled < 1_000 {
        polled += 1;
        (state, drain) = state.discarded();
    }
    assert_eq!((polled, drain), (usize::from(DISCARDS), Drain::Yield));
    assert_ne!(state, Down::Ended);
}

/// What a sink was asked for, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Asked {
    Ready,
    Frame,
    Flush,
}

#[derive(Default)]
struct Log {
    asked: Vec<Asked>,
    /// Whether a flush returns.
    flushes: bool,
    /// A frame was taken and no flush returned since.
    holds: bool,
    /// The sink was asked for room, or given a frame, while it held one.
    crowded: bool,
}

#[derive(Clone, Default)]
struct Spy(Arc<Mutex<Log>>);

impl Spy {
    fn log(&self) -> std::sync::MutexGuard<'_, Log> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl futures::Sink<Outgoing<u8>> for Spy {
    type Error = ProviderError;

    fn poll_ready(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut log = self.log();
        log.crowded |= log.holds;
        log.asked.push(Asked::Ready);
        Poll::Ready(Ok(()))
    }

    fn start_send(self: Pin<&mut Self>, _: Outgoing<u8>) -> Result<(), ProviderError> {
        let mut log = self.log();
        log.crowded |= log.holds;
        log.holds = true;
        log.asked.push(Asked::Frame);
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut log = self.log();
        log.asked.push(Asked::Flush);
        match log.flushes {
            true => {
                log.holds = false;
                Poll::Ready(Ok(()))
            }
            false => Poll::Pending,
        }
    }

    fn poll_close(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        Poll::Ready(Ok(()))
    }
}

#[test]
fn a_folded_link_is_not_ready_for_a_frame_while_its_sink_holds_one_unflushed() {
    let spy = Spy::default();
    let down = futures::stream::pending::<Result<Recv<u8, Sole>, ProviderError>>();
    let mut link = Folded::new(spy.clone(), down);
    let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
    let mut ready =
        |link: &mut Folded<_, _>| Link::<u8, u8, Sole>::poll_ready(Pin::new(link), cx, Sole);
    assert!(matches!(ready(&mut link), Poll::Ready(Ok(()))));
    assert!(Link::<u8, u8, Sole>::start_send(Pin::new(&mut link), Sole, 1).is_ok());
    // The sink's flush does not return: the link is not ready, and the sink is not asked for room.
    assert!(ready(&mut link).is_pending());
    assert_eq!(spy.log().asked, [Asked::Ready, Asked::Frame, Asked::Flush]);
    // Once it returns, the sink is asked, after the flush.
    spy.log().flushes = true;
    assert!(matches!(ready(&mut link), Poll::Ready(Ok(()))));
    let asked = spy.log().asked.clone();
    assert_eq!(
        asked.get(3..),
        Some([Asked::Flush, Asked::Ready].as_slice())
    );
    assert!(!spy.log().crowded);
}
