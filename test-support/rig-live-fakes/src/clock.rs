//! The virtual clock a test moves and fakes wait on.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

/// A virtual clock that starts at zero and moves only when the test calls
/// [`advance`](Clock::advance). Clones share one time, so several fakes in one test
/// keep one timeline.
#[derive(Clone, Debug)]
pub struct Clock(Arc<watch::Sender<Duration>>);

impl Clock {
    /// A clock at zero.
    pub fn new() -> Self {
        Self(Arc::new(watch::Sender::new(Duration::ZERO)))
    }

    /// The current virtual time since the clock was made.
    pub fn now(&self) -> Duration {
        *self.0.borrow()
    }

    /// Moves the clock on and wakes every step waiting for a time it has now reached.
    /// Call [`Fake::settled`](crate::Fake::settled) first to know which step that is.
    pub fn advance(&self, by: Duration) {
        self.0.send_modify(|now| *now = now.saturating_add(by));
    }

    /// Resolves once the clock reaches `at`.
    pub(crate) async fn reach(&self, at: Duration) {
        let mut now = self.0.subscribe();
        // The sender lives in `self`, so the wait cannot fail.
        let _ = now.wait_for(|now| *now >= at).await;
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}
