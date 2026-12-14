use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::Duration;

use futures::task::AtomicWaker;

use super::{CancelReason, CancelToken};
use crate::session::Clock;
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};

/// A single local decision shared by all handles. The caller owns the proposal
/// and must still check authority before acting on the result.
///
/// ```
/// use rig_core::tool::{CancelScope, Review, ReviewEnd};
/// use std::time::Duration;
/// # async fn example() {
/// let scope = CancelScope::new();
/// let (review, wait) = Review::open(web_time::Instant::now(), Duration::from_secs(30), scope.token());
/// if review.decide(true).is_ok() {
///     assert_eq!(*wait.await, ReviewEnd::Decided(true));
/// }
/// # }
/// ```
pub struct Review<D, C>(Arc<Inner<D, C>>);

struct Inner<D, C> {
    clock: C,
    deadline: Duration,
    cancel: CancelToken,
    end: Mutex<Option<Arc<ReviewEnd<D>>>>,
    waiter: AtomicWaker,
}

/// The immutable outcome of a [`Review`].
#[derive(Debug, PartialEq, Eq)]
pub enum ReviewEnd<D> {
    /// Accepted locally before the deadline, not proof of delivery or execution.
    Decided(D),
    /// The clock reached the exclusive deadline.
    Expired,
    /// The parent cancelled or the waiter was dropped.
    Cancelled(CancelReason),
}

impl<D, C> Clone for Review<D, C> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<D, C: Clock> Review<D, C> {
    /// Return the outcome, observing cancellation and expiry even if the waiter
    /// has not run. Returns `None` while a decision is still possible.
    pub fn end(&self) -> Option<Arc<ReviewEnd<D>>> {
        self.settle(None)
    }

    /// Accept the first timely decision or return the outcome that prevented it.
    pub fn decide(&self, decision: D) -> Result<(), Arc<ReviewEnd<D>>> {
        self.settle(Some(ReviewEnd::Decided(decision)))
            .map_or(Ok(()), Err)
    }

    // Return the competing outcome, never the caller's own offer.
    fn settle(&self, offer: Option<ReviewEnd<D>>) -> Option<Arc<ReviewEnd<D>>> {
        let inner = &self.0;
        let mut slot = crate::lock(&inner.end);
        if slot.is_some() {
            return slot.clone();
        }
        let expired = inner.clock.now() >= inner.deadline;
        let blocked = inner
            .cancel
            .reason()
            .map(ReviewEnd::Cancelled)
            .or(expired.then_some(ReviewEnd::Expired))
            .map(Arc::new);
        *slot = Some(match &blocked {
            Some(end) => end.clone(),
            None => Arc::new(offer?),
        });
        drop(slot);
        inner.waiter.wake();
        blocked
    }
}

struct Waiter<D, C: Clock> {
    review: Review<D, C>,
}

impl<D, C: Clock> Drop for Waiter<D, C> {
    fn drop(&mut self) {
        self.review.0.waiter.take();
        self.review
            .settle(Some(ReviewEnd::Cancelled(CancelReason::ParentEnded)));
    }
}

impl<D, C> Review<D, C>
where
    D: WasmCompatSend + WasmCompatSync + 'static,
    C: Clock + WasmCompatSend + WasmCompatSync + 'static,
{
    /// Return a decision handle and its sole waiter. `deadline` is absolute on
    /// `clock`. Its `now` runs under the decision lock and must be fast, must
    /// not panic and must not re-enter this review.
    ///
    /// When settling a pending review, parent cancellation takes precedence
    /// over expiry, then the offered decision. Dropping the waiter, even before
    /// polling, offers `Cancelled(ParentEnded)` instead of a decision.
    #[must_use = "dropping the waiter cancels a pending review"]
    pub fn open(
        clock: C,
        deadline: Duration,
        cancel: CancelToken,
    ) -> (
        Self,
        impl Future<Output = Arc<ReviewEnd<D>>> + WasmCompatSend + 'static,
    ) {
        let review = Self(Arc::new(Inner {
            clock,
            deadline,
            cancel,
            end: Mutex::new(None),
            waiter: AtomicWaker::new(),
        }));
        let guard = Waiter {
            review: review.clone(),
        };
        (review, async move {
            if let Some(end) = guard.review.end() {
                return end;
            }
            let inner = &guard.review.0;
            let mut cancel = std::pin::pin!(inner.cancel.cancelled());
            let mut timer = std::pin::pin!(inner.clock.wait_until(deadline));
            std::future::poll_fn(|cx| {
                // Register all wake sources before checking the shared outcome.
                inner.waiter.register(cx.waker());
                let _ = cancel.as_mut().poll(cx);
                let _ = timer.as_mut().poll(cx);
                guard.review.end().map_or(Poll::Pending, Poll::Ready)
            })
            .await
        })
    }
}

#[cfg(test)]
mod tests;
