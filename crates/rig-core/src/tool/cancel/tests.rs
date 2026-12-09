use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use super::*;

/// Counts its wakes.
#[derive(Default)]
struct Counted(AtomicUsize);

impl Wake for Counted {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn poll(future: &mut Cancelled, waker: &Waker) -> Poll<CancelReason> {
    Pin::new(future).poll(&mut Context::from_waker(waker))
}

/// Slots that hold a waker.
fn waiting(token: &CancelToken) -> usize {
    let state = crate::lock(&token.0.state);
    state.wakers.iter().flatten().count()
}

#[test]
fn the_first_reason_wins_and_every_waiter_wakes_once() {
    let scope = CancelScope::new();
    let token = scope.token();
    let counts: Vec<Arc<Counted>> = (0..3).map(|_| Arc::default()).collect();
    let mut waiters: Vec<(Cancelled, Waker)> = counts
        .iter()
        .map(|count| (token.cancelled(), Waker::from(count.clone())))
        .collect();
    for (future, waker) in &mut waiters {
        assert_eq!(poll(future, waker), Poll::Pending);
        // A second poll with the same waker keeps one slot.
        assert_eq!(poll(future, waker), Poll::Pending);
    }
    assert_eq!(waiting(&token), 3);
    assert!(!token.is_cancelled());

    assert!(scope.cancel(CancelReason::UserStop));
    assert!(!scope.cancel(CancelReason::ParentEnded));
    let woken: Vec<usize> = counts
        .iter()
        .map(|count| count.0.load(Ordering::Relaxed))
        .collect();
    assert_eq!(woken, [1, 1, 1]);
    for (future, waker) in &mut waiters {
        assert_eq!(poll(future, waker), Poll::Ready(CancelReason::UserStop));
    }
    assert_eq!(token.reason(), Some(CancelReason::UserStop));
    assert_eq!(waiting(&token), 0);

    // Awaited after the cancel, it resolves at once.
    let mut late = token.cancelled();
    let waker = Waker::from(Arc::new(Counted::default()));
    assert_eq!(poll(&mut late, &waker), Poll::Ready(CancelReason::UserStop));
}

#[test]
fn a_dropped_wait_frees_its_slot() {
    let scope = CancelScope::new();
    let token = scope.token();
    let waker = Waker::from(Arc::new(Counted::default()));
    // As a `select!` loop does: a new wait each round, the last one dropped.
    for _ in 0..100 {
        let mut future = token.cancelled();
        assert_eq!(poll(&mut future, &waker), Poll::Pending);
    }
    assert_eq!(waiting(&token), 0);
    assert!(crate::lock(&token.0.state).wakers.len() <= 1);
}

#[test]
fn a_cleanup_guard_holds_the_grace_until_dropped_or_unwound() {
    let released = Arc::new(AtomicUsize::new(0));
    let counted = released.clone();
    let scope = CancelScope::notifying(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    });
    let token = scope.token();
    assert!(!scope.has_active_grace());

    let (first, second) = (token.cleanup_guard(), token.cleanup_guard());
    assert!(scope.has_active_grace());
    drop(first);
    assert!(scope.has_active_grace());
    assert_eq!(released.load(Ordering::Relaxed), 0);
    drop(second);
    assert!(!scope.has_active_grace());
    assert_eq!(released.load(Ordering::Relaxed), 1);

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = token.cleanup_guard();
        std::panic::resume_unwind(Box::new("cleanup failed"));
    }));
    assert!(unwound.is_err());
    assert!(!scope.has_active_grace());
    assert_eq!(released.load(Ordering::Relaxed), 2);
}
