//! Move time inside one driver poll, between the loop check and synchronous send.

use super::*;
use crate::driver::{
    Backoff, Deadline, Exchange, Fallback, Hedge, Opened, Opening, PermitPool, RetryPolicy,
    StallPolicy,
};
use crate::error::FailureClass;
use crate::observer::AttemptMeta;
use crate::session::Clock;
use crate::wasm_compat::WasmBoxedFuture;
use std::cell::Cell;
use std::sync::{Arc, Mutex};
use std::task::Poll::{Pending, Ready};
use std::time::Duration;
use tracing_subscriber::prelude::*;

const MS: fn(u64) -> Duration = Duration::from_millis;
const TOTAL: Duration = Duration::from_millis(100);
thread_local! {
    pub(super) static ON_ENCODE: Cell<Option<Box<dyn FnOnce() -> Result<(), EncodeError>>>> = const { Cell::new(None) };
}

#[derive(Default)]
struct State {
    now: Duration,
    sends: Vec<(Duration, u32)>,
    held: Option<crate::driver::Permit>,
    primary: Option<Primary>,
}

#[derive(Clone)]
struct Case {
    window: Window,
    jump: Duration,
    state: Arc<Mutex<State>>,
}

impl Case {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("test state")
    }
}

impl Clock for Case {
    fn now(&self) -> Duration {
        self.state().now
    }

    fn wait_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        let case = self.clone();
        Box::pin(futures::future::poll_fn(move |_| {
            let mut state = case.state();
            // Release the queued permit just as the deadline timer returns Pending.
            if case.window == Permit && state.held.is_some() {
                state.now = case.jump;
                state.held = None;
                return Pending;
            }
            if case.window == Backoff && at == MS(50) {
                state.now = case.jump;
            }
            if state.now >= at { Ready(()) } else { Pending }
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Window {
    Permit,
    Backoff,
    Hedge,
    Encode,
    Fallback,
    Stall,
    Enter,
    BadHedge,
    BadRetry,
    Partial,
}
use Window::*;

impl Transport<Echo> for Case {
    fn send(&self, _: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        let attempt = exchange
            .extensions
            .get::<AttemptMeta>()
            .expect("ordinal")
            .attempt;
        let now = self.now();
        self.state().sends.push((now, attempt));
        if attempt == 1 {
            match self.window {
                Hedge | BadHedge => {
                    let this = self.clone();
                    return Opening::new(async move {
                        let primary = this.state().primary.take();
                        if let Some(primary) = &primary {
                            primary.queue_waiter();
                        }
                        this.state().now = this.jump;
                        std::future::pending().await
                    });
                }
                Partial => {
                    let delta = WireFrame::Text(r#"{"type":"delta","text":"once"}"#.into());
                    return Opening::ready(Opened::new(
                        futures::stream::iter([Ok(delta)]).chain(futures::stream::pending()),
                    ));
                }
                Stall => return Opening::failed(ProviderError::Stalled(MS(7))),
                BadRetry => {
                    return Opening::ready(
                        Opened::failed(ProviderError::TimedOut(MS(7)))
                            .with_request_id(Some("req-1".into())),
                    );
                }
                Backoff | Encode | Fallback => {
                    return Opening::failed(ProviderError::TimedOut(MS(7)));
                }
                Permit | Enter => {}
            }
        }
        Opening::ready(Opened::new(futures::stream::iter([Ok(WireFrame::Text(
            UNARY_BODY.into(),
        ))])))
    }
}

impl tracing_subscriber::Layer<tracing_subscriber::Registry> for Case {
    fn on_enter(
        &self,
        id: &tracing::Id,
        ctx: tracing_subscriber::layer::Context<'_, tracing_subscriber::Registry>,
    ) {
        if ctx
            .metadata(id)
            .is_some_and(|m| m.name() == "provider_request")
        {
            self.state().now = self.jump;
        }
    }
}

impl Case {
    fn new(window: Window, jump: Duration) -> Self {
        Self {
            window,
            jump,
            state: Arc::default(),
        }
    }

    fn stream(&self, pool: &PermitPool) -> Streamed<Completion> {
        let model = Model::new(Echo::streaming(), self.clone())
            .with_clock(Arc::new(self.clone()))
            .layer(pool.clone())
            .layer(Deadline::total(TOTAL));
        let model = match self.window {
            Hedge | BadHedge => model.layer(Hedge::after(MS(99))),
            Backoff => model.layer(RetryPolicy::new(1).with_backoff(Backoff::fixed(MS(50)))),
            Encode | BadRetry => {
                model.layer(RetryPolicy::new(1).with_backoff(Backoff::fixed(MS(0))))
            }
            Fallback => {
                let backup =
                    Model::new(Echo::streaming(), self.clone()).with_clock(Arc::new(self.clone()));
                model.layer(Fallback::to([backup]).on([FailureClass::Timeout]))
            }
            Stall => model.layer(StallPolicy::new(MS(7)).with_resend_before_output(1)),
            Partial => model.layer(Hedge::after(MS(50))).layer(RetryPolicy::new(1)),
            Permit | Enter => model,
        };
        model.stream(prompt()).expect("open")
    }
}

struct Order {
    pool: PermitPool,
    events: Mutex<Vec<(&'static str, usize)>>,
}

impl Order {
    fn record(&self, event: &'static str) {
        self.events
            .lock()
            .expect("order")
            .push((event, self.pool.available()));
    }
}

impl std::task::Wake for Order {
    fn wake(self: Arc<Self>) {
        self.record("wake");
    }
}

#[test]
fn cancelling_notified_front_passes_capacity_to_the_latest_waker() {
    use std::pin::Pin;
    use std::task::{Context, Waker};

    let pool = PermitPool::new(1);
    let held = pool.try_acquire();
    let mut first = pool.acquire();
    let mut next = pool.acquire();
    let order = Arc::new(Order {
        pool: pool.clone(),
        events: Mutex::default(),
    });
    let waker = Waker::from(order.clone());
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut first).poll(&mut cx).is_pending());
    let mut stale = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut next).poll(&mut stale).is_pending());
    drop(held);
    assert!(pool.try_acquire().is_none());
    assert!(Pin::new(&mut next).poll(&mut cx).is_pending());
    drop(first);
    assert_eq!(*crate::lock(&order.events), [("wake", 1); 2]);
    assert!(Pin::new(&mut next).poll(&mut cx).is_ready());
    assert_eq!(pool.available(), 1);
}

struct Primary {
    order: Arc<Order>,
    waiter: Arc<Mutex<crate::driver::AcquirePermit>>,
}

impl Primary {
    fn queue_waiter(&self) {
        let waker = std::task::Waker::from(self.order.clone());
        let mut cx = std::task::Context::from_waker(&waker);
        let mut waiter = self.waiter.lock().expect("waiter");
        assert!(std::pin::Pin::new(&mut *waiter).poll(&mut cx).is_pending());
    }
}

impl Drop for Primary {
    fn drop(&mut self) {
        self.order.record("drop");
    }
}

#[tokio::test]
async fn primary_drops_before_timeout_wakes_the_next_permit_waiter() {
    for jump in [MS(0), TOTAL] {
        let capture = TraceCapture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let pool = PermitPool::new(1);
        let case = Case::new(Hedge, jump);
        let order = Arc::new(Order {
            pool: pool.clone(),
            events: Mutex::default(),
        });
        let waiter = Arc::new(Mutex::new(pool.acquire()));
        case.state().primary = Some(Primary {
            order: order.clone(),
            waiter: waiter.clone(),
        });
        let mut stream = case.stream(&pool);
        if jump.is_zero() {
            assert!(futures::poll!(stream.next()).is_pending());
            case.state().now = TOTAL;
        }
        assert!(matches!(
            futures::poll!(stream.next()),
            Ready(Some(Err(ProviderError::TimedOut(TOTAL))))
        ));
        assert_eq!(case.state().sends, [(MS(0), 1)]);
        assert_eq!(capture.values_of("outcome"), [json!("timeout")]);
        assert_eq!(pool.available(), 1);
        assert_eq!(
            *order.events.lock().expect("order"),
            [("drop", 0), ("wake", 1)],
            "jump {jump:?}"
        );
    }
}

#[tokio::test]
async fn launch_requires_remaining_budget() {
    let mut failures = Vec::new();
    for window in [Permit, Backoff, Hedge, Encode, Fallback, Stall, Enter] {
        for jump in [MS(99), TOTAL, MS(101)] {
            let case = Case::new(window, jump);
            let pool = PermitPool::new(1);
            let capture = TraceCapture::default();
            let subscriber = tracing_subscriber::registry()
                .with((window == Enter).then(|| case.clone()))
                .with(capture.clone());
            let _guard = tracing::subscriber::set_default(subscriber);
            let held = (window == Permit).then(|| pool.try_acquire().expect("permit"));
            let mut done = Box::pin(case.stream(&pool).finish());
            if window == Permit {
                assert!(futures::poll!(&mut done).is_pending());
                case.state().held = held;
            } else if matches!(window, Encode | Fallback | Stall) {
                let clock = case.clone();
                ON_ENCODE.set(Some(Box::new(move || {
                    clock.state().now = jump;
                    Ok(())
                })));
            }
            let result = futures::poll!(&mut done).map(|r| r.map(|_| ()));
            let first = matches!(window, Permit | Enter);
            let mut expected = if first { vec![] } else { vec![(MS(0), 1)] };
            let outcomes = capture.values_of("outcome");
            let ok = if jump < TOTAL {
                expected.push((jump, if first { 1 } else { 2 }));
                matches!(result, Ready(Ok(())))
            } else {
                matches!(result, Ready(Err(ProviderError::TimedOut(TOTAL))))
                    && (window != Hedge
                        || (outcomes == [json!("timeout")]
                            && capture.values_of("duration_ms") == [json!(jump.as_millis())]))
            };
            let sent = &case.state().sends;
            let ordinals = capture.values_of("attempt");
            if !ok
                || *sent != expected
                || pool.available() != 1
                || ordinals != expected.iter().map(|(_, n)| json!(n)).collect::<Vec<_>>()
            {
                failures.push(format!(
                    "{window:?} {jump:?}: {result:?}, sent {sent:?}, attempts {ordinals:?}, outcomes {outcomes:?}, permits {}",
                    pool.available()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn encode_error_ends_a_retry_but_leaves_a_primary_live_until_drop() {
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
    // The retry goes first and asserts nothing of the trace. Another test can
    // have cached that nobody listens to the spans both of them open.
    for window in [BadRetry, BadHedge] {
        let capture = TraceCapture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        tracing::callsite::rebuild_interest_cache();
        let pool = PermitPool::new(1);
        let case = Case::new(window, MS(99));
        let mut stream = case.stream(&pool);
        ON_ENCODE.set(Some(Box::new(|| Err(EncodeError::request("bad replay")))));
        let item = futures::poll!(stream.next());
        assert!(ON_ENCODE.take().is_none());
        if window == BadHedge {
            assert!(item.is_pending());
            assert_eq!(pool.available(), 0);
            drop(stream);
            assert_eq!(capture.values_of("outcome"), [json!("cancelled")]);
        } else {
            assert!(matches!(item, Ready(Some(Err(ProviderError::Request(_))))));
            assert_eq!(stream.partial().provider_request_id, None);
        }
        assert_eq!(case.state().sends, [(MS(0), 1)]);
        assert_eq!(pool.available(), 1);
    }
}

#[tokio::test]
async fn timeout_preserves_published_text_without_replay() {
    let pool = PermitPool::new(1);
    let case = Case::new(Partial, TOTAL);
    let mut stream = case.stream(&pool);
    while let Ready(Some(Ok(_))) = futures::poll!(stream.next()) {}
    assert_eq!(stream.partial().text(), "once");
    case.state().now = TOTAL;
    assert!(matches!(
        futures::poll!(stream.next()),
        Ready(Some(Err(ProviderError::TimedOut(TOTAL))))
    ));
    assert_eq!(stream.partial().text(), "once");
    assert!(matches!(futures::poll!(stream.next()), Ready(None)));
    assert_eq!(case.state().sends, [(MS(0), 1)]);
    assert_eq!(pool.available(), 1);
}
