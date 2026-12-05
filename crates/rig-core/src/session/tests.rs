use std::sync::{Arc, atomic::AtomicU64, atomic::Ordering};

use super::*;

const LIMIT: Duration = Duration::from_secs(5);
type Out = Tx<Infallible, u8>;
type Manual = Arc<AtomicU64>;

struct Idle(Duration); // Stalls at a tick past its deadline: one at the deadline itself is ignored.

impl Machine for Idle {
    type Command = Infallible;
    type Up = Infallible;
    type Down = u8;
    type Event = u8;

    fn step(&mut self, now: Duration, input: Input<Infallible, u8>, out: &mut Out) -> Turn {
        match input {
            Input::Frame(frame) => out.emit(frame)?,
            Input::Tick if now > self.0 => return Err(ProviderError::Stalled(self.0)),
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }

    fn deadline(&self) -> Option<Duration> {
        Some(self.0)
    }
}

impl Clock for Manual {
    fn now(&self) -> Duration {
        Duration::from_secs(self.load(Ordering::Relaxed))
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        let clock = self.clone();
        let due = move || clock.now() >= at;
        std::future::poll_fn(move |_| due().then_some(()).map_or(Poll::Pending, Poll::Ready))
    }
}

type Flow = Poll<Option<ControlFlow<()>>>; // `None` is the stall.
const MORE: Flow = Poll::Ready(Some(ControlFlow::Continue(())));
const DONE: Flow = Poll::Ready(Some(ControlFlow::Break(())));

fn turns<const N: usize>(session: &mut Session<Idle>, clock: &Manual) -> [Flow; N] {
    let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
    [(); N].map(|()| session.poll_turn(cx, clock).map(Result::ok))
}

#[test]
fn a_tick_comes_when_the_injected_clock_reaches_the_deadline_wherever_it_moved() {
    let now = Manual::default();
    let mut idle = Session::new(Idle(LIMIT), Opening::new(futures::future::pending()));
    assert_eq!(turns(&mut idle, &now), [Poll::Pending; 2]);
    // One timer, however often the pending link is polled: each holds a clone.
    assert_eq!(Arc::strong_count(&now), 2);
    // Moved later: the timer armed for the old deadline gives no tick at it.
    idle.machine.0 = 2 * LIMIT;
    now.store(LIMIT.as_secs(), Ordering::Relaxed);
    assert_eq!(turns(&mut idle, &now), [Poll::Pending]);
    // Moved earlier than the timer now armed: the tick comes at once, and only once.
    idle.machine.0 = LIMIT;
    assert_eq!(turns(&mut idle, &now), [MORE, Poll::Pending]);
}

#[test]
fn an_input_in_hand_comes_before_a_due_tick_that_ready_frames_do_not_starve() {
    let now = Arc::new(AtomicU64::new(LIMIT.as_secs()));
    let busy = Opened::new(futures::stream::repeat(Ok(7)));
    let mut fed = Session::new(Idle(LIMIT), Opening::ready(busy));
    // A frame stepped as the clock reads the deadline may have renewed it: no tick is forced.
    assert_eq!(turns(&mut fed, &now), [MORE; 4]);
    // A frame in hand still comes first. It left a deadline already past, so the tick is next.
    now.fetch_add(1, Ordering::Relaxed);
    assert_eq!(turns(&mut fed, &now), [MORE, Poll::Ready(None), DONE]);
    assert_eq!(std::iter::from_fn(|| fed.event()).count(), 4);
    assert_eq!(Arc::strong_count(&now), 1);
    // `Idle` goes on after a link's end or failure; a completed opening panics if polled.
    let mut ended = Session::new(Idle(2 * LIMIT), Opening::ready(Opened::once(Ok(7))));
    assert_eq!(turns(&mut ended, &now), [MORE, MORE, MORE, DONE]);
    let mut failed = Session::new(Idle(LIMIT), Opening::failed(ProviderError::Truncated));
    assert_eq!(turns(&mut failed, &now), [MORE, DONE]);
}
