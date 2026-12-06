use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::task::Waker;
use std::time::Duration;

use rig_core::kit::Manual;

use super::*;
use crate::native::peer::{Peer, Time};
use crate::native::stack::tests::answered;

/// The read track of a connection that answered an offer, on `time`.
fn track(time: impl Time + 'static) -> Subscribe {
    let (stack, ..) = answered();
    Subscribe::new(Shared::new(Peer::new(Box::new(time), |_| stack)))
}

/// A clock at zero until it is set, and then at the last time there is.
/// Its timers never fire.
#[derive(Clone, Default)]
struct Last(Arc<AtomicBool>);

impl Time for Last {
    fn now(&self) -> Duration {
        match self.0.load(Relaxed) {
            true => Duration::MAX,
            false => Duration::ZERO,
        }
    }

    fn wait(&self, _: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(std::future::pending())
    }
}

#[test]
fn a_clock_past_what_the_platform_can_represent_fails_the_connection_for_good() {
    let clock = Last::default();
    let mut track = track(clock.clone());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut track).poll_recv(&mut cx).is_pending());
    clock.0.store(true, Relaxed);
    for _ in 0..2 {
        let read = Pin::new(&mut track).poll_recv(&mut cx);
        assert!(matches!(read, Poll::Ready(Err(_))));
    }
}

#[test]
fn a_track_with_no_lane_left_refuses_the_stop_that_needs_the_next() {
    let mut track = track(Manual::default());
    track.lane = Heard(u64::MAX);
    let stopped = Pin::new(&mut track).end(Heard(u64::MAX), End::Stop(0));
    assert!(stopped.is_err(), "{stopped:?}");
    assert_eq!((track.lane, track.announced), (Heard(u64::MAX), true));
}
