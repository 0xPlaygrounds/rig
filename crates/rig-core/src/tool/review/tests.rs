use super::*;
use crate::conversation::StopCause;
use crate::kit::Manual;
use crate::tool::CancelScope;
use crate::wasm_compat::WasmBoxedFuture;
use futures::FutureExt;

const AT: Duration = Duration::from_secs(1);

#[test]
fn deadline_is_exclusive_even_before_first_poll() {
    let clock = Manual::default();
    let scope = CancelScope::new();
    let (early, accepted) = Review::open(clock.clone(), AT, scope.token());
    let (late, expired) = Review::open(clock.clone(), AT, scope.token());
    clock.set(AT - Duration::from_micros(1));
    assert!(early.clone().decide(1).is_ok());
    clock.set(AT);
    assert_eq!(late.decide(2), Err(Arc::new(ReviewEnd::Expired)));
    assert!(scope.cancel(CancelReason::ParentEnded));
    assert_eq!(
        accepted.now_or_never().as_deref(),
        Some(&ReviewEnd::Decided(1))
    );
    assert_eq!(expired.now_or_never().as_deref(), Some(&ReviewEnd::Expired));
}

#[test]
fn cancellation_alone_wakes_and_settles_a_pending_review() {
    let scope = CancelScope::new();
    let clock = Manual::default();
    let (review, wait) = Review::open(clock.clone(), AT, scope.token());
    let mut task = tokio_test::task::spawn(wait);
    assert!(task.poll().is_pending());
    assert_eq!(clock.timers(), [AT]);
    assert!(!task.is_woken());

    let reason = CancelReason::Stopped(StopCause::User);
    assert!(scope.cancel(reason.clone()));
    assert!(task.is_woken());
    let end = Arc::new(ReviewEnd::Cancelled(reason));
    assert_eq!(task.poll(), Poll::Ready(end.clone()));
    assert!(clock.timers().is_empty());
    assert_eq!(review.decide(true), Err(end));
}

#[test]
fn cancellation_wakes_and_beats_unobserved_expiry() {
    let scope = CancelScope::new();
    let clock = Manual::default();
    let (review, wait) = Review::open(clock.clone(), AT, scope.token());
    let mut task = tokio_test::task::spawn(wait);
    assert!(task.poll().is_pending());
    assert_eq!(clock.timers(), [AT]);
    clock.set(AT);
    let reason = CancelReason::Stopped(StopCause::User);
    assert!(scope.cancel(reason.clone()));
    assert!(task.is_woken());
    let end = Arc::new(ReviewEnd::Cancelled(reason));
    assert_eq!(review.decide(true), Err(end.clone()));
    assert_eq!(task.poll(), Poll::Ready(end));
    assert!(clock.timers().is_empty());
}

#[test]
fn timer_alone_settles_a_pending_review() {
    #[derive(Clone, Default)]
    struct Alarm {
        clock: Manual,
        waker: Arc<AtomicWaker>,
    }

    impl Clock for Alarm {
        fn now(&self) -> Duration {
            self.clock.now()
        }

        fn wait_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
            let mut timer = self.clock.wait_until(at);
            let waker = self.waker.clone();
            Box::pin(std::future::poll_fn(move |cx| {
                waker.register(cx.waker());
                timer.as_mut().poll(cx)
            }))
        }
    }

    let alarm = Alarm::default();
    let (review, wait) = Review::open(alarm.clone(), AT, CancelScope::new().token());
    let mut task = tokio_test::task::spawn(wait);
    assert!(task.poll().is_pending());
    assert_eq!(alarm.clock.timers(), [AT]);
    assert!(!task.is_woken());
    alarm.clock.set(AT);
    alarm.waker.wake();
    assert!(task.is_woken());
    assert_eq!(task.poll(), Poll::Ready(Arc::new(ReviewEnd::Expired)));
    assert_eq!(review.decide(()), Err(Arc::new(ReviewEnd::Expired)));
}

#[test]
fn dropping_a_waiter_closes_only_its_own_review() {
    let scope = CancelScope::new();
    for polled in [false, true] {
        let (review, wait) = Review::open(Manual::default(), AT, scope.token());
        let mut task = tokio_test::task::spawn(wait);
        if polled {
            assert!(task.poll().is_pending());
        }
        drop(task);
        let end = ReviewEnd::Cancelled(CancelReason::ParentEnded);
        assert_eq!(review.decide(()), Err(Arc::new(end)));
        assert_eq!(scope.reason(), None);
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn concurrent_handles_wake_one_waiter_with_the_same_winner() {
    let (review, wait) = Review::open(Manual::default(), AT, CancelScope::new().token());
    let mut task = tokio_test::task::spawn(wait);
    assert!(task.poll().is_pending());
    let barrier = std::sync::Barrier::new(2);
    let decide = |value| {
        barrier.wait();
        review.decide(value)
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            let result = decide(true);
            assert_eq!(
                result.is_ok(),
                review.end().as_deref() == Some(&ReviewEnd::Decided(true))
            );
        });
        let result = decide(false);
        assert_eq!(
            result.is_ok(),
            review.end().as_deref() == Some(&ReviewEnd::Decided(false))
        );
    });
    assert!(task.is_woken());
    assert!(matches!(task.poll(), Poll::Ready(end) if Some(&end) == review.end().as_ref()));
}
