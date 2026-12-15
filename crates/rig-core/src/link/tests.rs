use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Wake, Waker};

use super::fold::{DISCARDS, Down};
use super::*;

#[derive(Default)]
struct Wakes(AtomicUsize);

impl Wake for Wakes {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug)]
enum Tail {
    Pending,
    Closed,
    Eof,
    Error,
}

struct Peer {
    frames: usize,
    tail: Tail,
    polls: usize,
}

impl futures::Stream for Peer {
    type Item = Result<Recv<u8, Sole>, ProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.polls += 1;
        if self.frames > 0 {
            self.frames -= 1;
            return Poll::Ready(Some(Ok(Recv::Frame(Sole, 1))));
        }
        match self.tail {
            Tail::Pending => Poll::Pending,
            Tail::Closed => Poll::Ready(Some(Ok(Recv::Closed(None)))),
            Tail::Eof => Poll::Ready(None),
            Tail::Error => {
                Poll::Ready(Some(Err(ProviderError::Stalled(std::time::Duration::ZERO))))
            }
        }
    }
}

fn folded(frames: usize, tail: Tail) -> Folded<Spy, Peer> {
    Folded::new(
        Spy::default(),
        Peer {
            frames,
            tail,
            polls: 0,
        },
    )
}

#[derive(Clone, Copy, Debug)]
enum Call {
    Reads,
    Drain,
    Discarded,
    Ended,
}

const CALLS: [Call; 4] = [Call::Reads, Call::Drain, Call::Discarded, Call::Ended];

/// Exercise the actual poll methods against an independent count of permitted stream polls.
fn call(link: &mut Folded<Spy, Peer>, asked: Call, ended: bool, frames: usize) {
    let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
    let before = link.down.polls;
    let expected = match asked {
        Call::Reads | Call::Ended => {
            link.down.frames = usize::from(matches!(asked, Call::Reads));
            link.down.tail = Tail::Closed;
            let read = Pin::new(&mut *link).poll_recv(cx);
            if ended {
                assert!(matches!(
                    read,
                    Poll::Ready(Err(ProviderError::Link(LinkError::Unsupported { .. })))
                ));
            } else if matches!(asked, Call::Reads) {
                assert!(matches!(read, Poll::Ready(Ok(Recv::Frame(..)))));
            } else {
                assert!(matches!(read, Poll::Ready(Ok(Recv::Closed(_)))));
            }
            1
        }
        Call::Drain | Call::Discarded => {
            link.down.frames = if matches!(asked, Call::Drain) {
                0
            } else {
                frames
            };
            link.down.tail = Tail::Pending;
            let count = (link.down.frames + 1).min(usize::from(DISCARDS));
            let close = Pin::new(&mut *link).poll_close(cx, None);
            if ended {
                assert!(matches!(close, Poll::Ready(Ok(()))));
            } else {
                assert!(close.is_pending());
            }
            count
        }
    };
    assert_eq!(link.down.polls - before, if ended { 0 } else { expected });
    assert_eq!(
        link.read == Down::Ended,
        ended || matches!(asked, Call::Ended)
    );
}

#[test]
fn every_state_of_the_reading_side_polls_nothing_after_its_end_and_a_drain_yields() {
    assert_eq!(DISCARDS, 64);
    for frames in 0..=u8::MAX {
        for asked in CALLS {
            for ended in [false, true] {
                let mut link = folded(0, Tail::Pending);
                if ended {
                    call(&mut link, Call::Ended, false, 0);
                }
                call(&mut link, asked, ended, usize::from(frames));
                // Even after a partial drain or a yield, the next poll gets a full share.
                call(
                    &mut link,
                    Call::Discarded,
                    ended || matches!(asked, Call::Ended),
                    1000,
                );
            }
        }
    }
}

#[test]
fn every_sequence_of_calls_of_the_reading_side_keeps_its_two_rules() {
    // Every sequence of 7 calls: 16,384 of them.
    let depth = 7;
    for sequence in 0..CALLS.len().pow(depth) {
        let mut link = folded(0, Tail::Pending);
        let mut ended = false;
        let mut digits = sequence;
        for _ in 0..depth {
            let Some(asked) = CALLS.get(digits % CALLS.len()).copied() else {
                continue;
            };
            digits /= CALLS.len();
            call(&mut link, asked, ended, 1000);
            ended |= matches!(asked, Call::Ended);
        }
    }
}

#[test]
fn a_close_wakes_only_on_exhaustion_and_never_repolls_a_terminal_stream() {
    for frames in 0..=u8::MAX {
        for tail in [Tail::Pending, Tail::Closed, Tail::Eof, Tail::Error] {
            let wakes = Arc::new(Wakes::default());
            let waker = Waker::from(wakes.clone());
            let cx = &mut Context::from_waker(&waker);
            let mut link = folded(usize::from(frames), tail);
            for n in 1..=frames / DISCARDS {
                assert!(Pin::new(&mut link).poll_close(cx, None).is_pending());
                assert_eq!(link.down.polls, usize::from(n * DISCARDS));
                assert_eq!(wakes.0.load(Ordering::Relaxed), usize::from(n));
            }
            let close = Pin::new(&mut link).poll_close(cx, None);
            match tail {
                Tail::Pending => assert!(close.is_pending()),
                Tail::Closed | Tail::Eof => assert!(matches!(close, Poll::Ready(Ok(())))),
                Tail::Error => {
                    assert!(matches!(close, Poll::Ready(Err(ProviderError::Stalled(_)))))
                }
            }
            assert_eq!(link.down.polls, usize::from(frames) + 1);
            assert_eq!(
                wakes.0.load(Ordering::Relaxed),
                usize::from(frames / DISCARDS)
            );
            for asked in CALLS {
                call(&mut link, asked, !matches!(tail, Tail::Pending), 1000);
            }
        }
    }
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
