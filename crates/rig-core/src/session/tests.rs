use std::sync::{Arc, atomic::AtomicU64, atomic::Ordering};

use super::*;

const LIMIT: Duration = Duration::from_secs(5);
type Out = Tx<Infallible, u8>;

struct Idle;

impl Machine for Idle {
    type Command = Infallible;
    type Up = Infallible;
    type Down = u8;
    type Event = u8;

    fn step(&mut self, now: Duration, input: Input<Infallible, u8>, out: &mut Out) -> Turn {
        match input {
            Input::Frame(frame) => out.emit(frame),
            Input::Tick if now >= LIMIT => return Err(ProviderError::Stalled(LIMIT)),
            Input::Eof => return Ok(ControlFlow::Break(())),
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }

    fn deadline(&self) -> Option<Duration> {
        Some(LIMIT)
    }
}

#[derive(Clone, Default)]
struct Manual(Arc<AtomicU64>);

impl Clock for Manual {
    fn now(&self) -> Duration {
        Duration::from_secs(self.0.load(Ordering::Relaxed))
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        let clock = self.clone();
        let due = move || clock.now() >= at;
        std::future::poll_fn(move |_| due().then_some(()).map_or(Poll::Pending, Poll::Ready))
    }
}

// `None` is the stall.
type Flow = Poll<Option<ControlFlow<()>>>;
const MORE: Flow = Poll::Ready(Some(ControlFlow::Continue(())));
const DONE: Flow = Poll::Ready(Some(ControlFlow::Break(())));

fn turn(session: &mut Session<Idle>, clock: &Manual) -> Flow {
    let cx = &mut Context::from_waker(futures::task::noop_waker_ref());
    session.poll_turn(cx, clock).map(Result::ok)
}

#[test]
fn a_tick_comes_when_the_injected_clock_is_due_and_after_an_input_in_hand() {
    let now = Manual::default();
    let mut idle = Session::new(Idle, Opening::new(futures::future::pending()));
    assert_eq!([(); 2].map(|()| turn(&mut idle, &now)), [Poll::Pending; 2]);
    // One timer, however often the pending link is polled: each holds a clone.
    assert_eq!(Arc::strong_count(&now.0), 2);
    now.0.store(LIMIT.as_secs(), Ordering::Relaxed);
    let stall = Poll::Ready(None);
    assert_eq!([(); 2].map(|()| turn(&mut idle, &now)), [stall, DONE]);

    // An input in hand comes before the tick that is due, and arms no timer.
    let mut fed = Session::new(Idle, Opening::ready(Opened::once(Ok(7))));
    assert_eq!([(); 3].map(|()| turn(&mut fed, &now)), [MORE, MORE, DONE]);
    assert_eq!((fed.event(), fed.event()), (Some(7), None));
    assert_eq!(Arc::strong_count(&now.0), 1);
}
