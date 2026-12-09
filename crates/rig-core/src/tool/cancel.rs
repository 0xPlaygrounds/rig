//! Cooperative cancellation of one effect's work. The driver owns a
//! [`CancelScope`] and fires it once, for a [`CancelReason`], before it drops
//! the work; the work observes the [`CancelToken`] the driver puts among its
//! [`ToolContext`](super::ToolContext) scopes. Work that must clean up after a
//! cancel, such as tearing down a remote sandbox, holds a [`CleanupGuard`]
//! taken before the cancel: while one lives, the driver may keep the work
//! running for a bounded time instead of dropping it at once.
//!
//! ```
//! use rig_core::tool::{CancelReason, CancelScope};
//!
//! let scope = CancelScope::new();
//! let token = scope.token();
//! assert!(scope.cancel(CancelReason::UserStop));
//! assert!(!scope.cancel(CancelReason::ParentEnded));
//! assert_eq!(token.reason(), Some(CancelReason::UserStop));
//! ```

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use serde::{Deserialize, Serialize};

use crate::conversation::StopCause;

/// Why an effect's work was cancelled. The first reason a scope is
/// cancelled for stands.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    /// The user stopped the turn.
    UserStop,
    /// The effect the work was done for ended first.
    ParentEnded,
    /// The app exited, for the reason given.
    Exit(String),
    /// A restart stopped the turn a crash left unfinished.
    Restarted,
    /// A plugin stopped it: `by` names the plugin, `why` says what for.
    Plugin {
        /// The plugin.
        by: String,
        /// What for.
        why: String,
    },
}

impl From<StopCause> for CancelReason {
    fn from(cause: StopCause) -> Self {
        match cause {
            StopCause::User => Self::UserStop,
            StopCause::Exit(why) => Self::Exit(why),
            StopCause::Restarted => Self::Restarted,
            StopCause::Plugin { by, why } => Self::Plugin { by, why },
        }
    }
}

impl fmt::Display for CancelReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UserStop => f.write_str("the user stopped the turn"),
            Self::ParentEnded => f.write_str("the call it was made for ended"),
            Self::Exit(why) | Self::Plugin { why, .. } => f.write_str(why),
            Self::Restarted => f.write_str("the session restarted"),
        }
    }
}

/// Called when the last [`CleanupGuard`] of a scope is dropped.
type Released = Box<dyn Fn() + Send + Sync>;

struct Inner {
    state: Mutex<State>,
    guards: AtomicUsize,
    released: Option<Released>,
}

#[derive(Default)]
struct State {
    reason: Option<CancelReason>,
    /// One slot per pending [`Cancelled`]; a dropped one frees its slot.
    wakers: Vec<Option<Waker>>,
    free: Vec<usize>,
}

impl State {
    /// Frees `slot`; the waker it held, for the caller to drop once the
    /// lock is released, as a waker's drop may read the scope.
    fn free(&mut self, slot: usize) -> Option<Waker> {
        let waker = self.wakers.get_mut(slot)?.take();
        self.free.push(slot);
        waker
    }
}

/// The owner's side of one effect's cancellation: only its holders, which
/// clones share it with, can cancel. Hand the work a [`CancelToken`] instead.
#[derive(Clone)]
pub struct CancelScope(Arc<Inner>);

impl CancelScope {
    /// A scope not cancelled yet.
    pub fn new() -> Self {
        Self::with(None)
    }

    /// A scope that calls `released` whenever its last [`CleanupGuard`] is
    /// dropped, such as to wake a loop that waits for the cleanup.
    pub fn notifying(released: impl Fn() + Send + Sync + 'static) -> Self {
        Self::with(Some(Box::new(released)))
    }

    fn with(released: Option<Released>) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State::default()),
            guards: AtomicUsize::new(0),
            released,
        }))
    }

    /// The observer's side, for the work.
    pub fn token(&self) -> CancelToken {
        CancelToken(self.0.clone())
    }

    /// Cancels for `reason` and wakes every waiter; whether this call
    /// cancelled it. A scope already cancelled keeps its first reason.
    pub fn cancel(&self, reason: CancelReason) -> bool {
        let wakers: Vec<Waker> = {
            let mut state = crate::lock(&self.0.state);
            if state.reason.is_some() {
                return false;
            }
            state.reason = Some(reason);
            state.wakers.iter_mut().filter_map(Option::take).collect()
        };
        for waker in wakers {
            waker.wake();
        }
        true
    }

    /// Whether the work holds a [`CleanupGuard`]: it asked to finish its
    /// cleanup before it is dropped.
    pub fn has_active_grace(&self) -> bool {
        self.0.guards.load(Ordering::Acquire) > 0
    }

    /// Why it was cancelled; `None` while it is not.
    pub fn reason(&self) -> Option<CancelReason> {
        crate::lock(&self.0.state).reason.clone()
    }
}

impl Default for CancelScope {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for CancelScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelScope")
            .field("reason", &self.reason())
            .field("guards", &self.0.guards.load(Ordering::Acquire))
            .finish()
    }
}

/// A read-only view of a [`CancelScope`], cloned freely: dropping one
/// neither cancels nor releases anything. A tool reads it with
/// `context.scope::<CancelToken>()`.
#[derive(Clone)]
pub struct CancelToken(Arc<Inner>);

impl CancelToken {
    /// Whether the scope was cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.reason().is_some()
    }

    /// Why the scope was cancelled; `None` while it is not.
    pub fn reason(&self) -> Option<CancelReason> {
        crate::lock(&self.0.state).reason.clone()
    }

    /// Resolves with the reason once the scope is cancelled, at once if it
    /// already is. Dropping it unresolved, as a `select!` loop does, frees
    /// its waker.
    pub fn cancelled(&self) -> Cancelled {
        Cancelled {
            inner: self.0.clone(),
            slot: None,
        }
    }

    /// Opts in to a bounded cleanup: while the guard lives, the driver may
    /// keep the work running after the cancel rather than drop it at once.
    /// Take it before the cancel; dropping it, by finishing or by a panic
    /// unwinding, releases the work.
    pub fn cleanup_guard(&self) -> CleanupGuard {
        self.0.guards.fetch_add(1, Ordering::AcqRel);
        CleanupGuard(self.0.clone())
    }
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken")
            .field("reason", &self.reason())
            .finish()
    }
}

/// The future [`CancelToken::cancelled`] returns.
pub struct Cancelled {
    inner: Arc<Inner>,
    slot: Option<usize>,
}

impl Future for Cancelled {
    type Output = CancelReason;

    // No waker is cloned or dropped under the lock: a waker's own code may
    // read the scope.
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<CancelReason> {
        let this = &mut *self;
        let waker = cx.waker().clone();
        let mut state = crate::lock(&this.inner.state);
        if let Some(reason) = state.reason.clone() {
            let freed = this.slot.take().and_then(|slot| state.free(slot));
            drop(state);
            drop(freed);
            return Poll::Ready(reason);
        }
        let stored = this.slot.and_then(|slot| state.wakers.get_mut(slot));
        let replaced = match stored {
            Some(stored) => stored.replace(waker),
            None => {
                let slot = state.free.pop().unwrap_or(state.wakers.len());
                match state.wakers.get_mut(slot) {
                    Some(free) => *free = Some(waker),
                    None => state.wakers.push(Some(waker)),
                }
                this.slot = Some(slot);
                None
            }
        };
        drop(state);
        drop(replaced);
        Poll::Pending
    }
}

impl Drop for Cancelled {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let freed = crate::lock(&self.inner.state).free(slot);
            drop(freed);
        }
    }
}

impl fmt::Debug for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cancelled").finish_non_exhaustive()
    }
}

/// Keeps its work's cleanup going after a cancel ([`CancelToken::cleanup_guard`]).
pub struct CleanupGuard(Arc<Inner>);

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if self.0.guards.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(released) = &self.0.released
        {
            released();
        }
    }
}

impl fmt::Debug for CleanupGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CleanupGuard").finish_non_exhaustive()
    }
}

// A token rides in `ToolContext`'s scopes, which need `Send + Sync` on every
// target, browser wasm included.
const _: fn() = || {
    fn assert_shared<T: Send + Sync + 'static>() {}
    assert_shared::<CancelScope>();
    assert_shared::<CancelToken>();
    assert_shared::<Cancelled>();
    assert_shared::<CleanupGuard>();
};

#[cfg(test)]
mod tests;
