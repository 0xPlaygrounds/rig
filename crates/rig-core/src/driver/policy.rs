//! Composable request layers, shared permit pools, deadlines, retries, hedges,
//! stall resends, fallbacks, and response size limits executed through one
//! canonical [`RequestPlan`].
//!
//! Layers compile into a single fixed nesting order:
//! `Deadline ⊃ Permits ⊃ Fallback ⊃ Retry / StallResend ⊃ Hedge ⊃ Attempt`.
//! Invalid layer orderings (such as retry outside permits or a hedge that
//! acquires a second permit from a pool of one) cannot be constructed.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker, ready};
use std::time::Duration;

use web_time::Instant;

use super::http_transport::MaxResponseBytes;
use super::{Exchange, LONGEST_TIMER, Reply, Transport};
use crate::error::{FailureClass, ProviderError};
use crate::observer::{AttemptMeta, CallId};
use crate::session::{Clock as SessionClock, LinkSession, Turn};
use crate::streaming::Reading;
use crate::telemetry::{ProviderRequestSpan, RequestTelemetry};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend, WasmCompatSync};
use crate::wire::reply::Items;
use crate::wire::{Call, Descriptor, Mode, Operation, Request, State, Wire};

/// Monotonic time source driving [`Deadline`], [`RetryPolicy`] backoff, [`Hedge`],
/// and [`StallPolicy`] timers on native and WASM targets.
pub trait PolicyClock: WasmCompatSend + WasmCompatSync + 'static {
    /// Elapsed duration since this clock's epoch.
    fn now(&self) -> Duration;

    /// Future completing once [`Self::now`] reaches `at`.
    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()>;

    /// Wall-clock timestamp used for parsing HTTP-date `Retry-After` headers.
    fn system_time(&self) -> std::time::SystemTime {
        let since_epoch = web_time::SystemTime::now()
            .duration_since(web_time::UNIX_EPOCH)
            .unwrap_or_default();
        std::time::UNIX_EPOCH + since_epoch
    }
}

/// Default wall-clock [`PolicyClock`] backed by `web_time::Instant` and
/// `rig_http::wasm_compat::sleep`.
#[derive(Clone, Debug)]
pub struct WallClock {
    origin: Instant,
}

impl Default for WallClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl PolicyClock for WallClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }

    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        let clock = self.clone();
        Box::pin(async move {
            loop {
                let remaining = at.saturating_sub(clock.now());
                if remaining.is_zero() {
                    break;
                }
                // Cap each native/WASM timer slice to `LONGEST_TIMER` so huge
                // deadlines or server-supplied `Retry-After` values never
                // overflow `Instant + dur` on native or fire early on WASM.
                crate::wasm_compat::sleep(remaining.min(LONGEST_TIMER)).await;
            }
        })
    }
}

#[derive(Clone)]
pub(crate) struct SharedClock(pub(crate) Arc<dyn PolicyClock>);

impl Default for SharedClock {
    fn default() -> Self {
        Self(Arc::new(WallClock::default()))
    }
}

impl PartialEq for SharedClock {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl fmt::Debug for SharedClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedClock")
    }
}

impl SessionClock for SharedClock {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        self.0.sleep_until(at)
    }
}

/// Shared concurrency permit pool usable across completions, Decisions, and
/// any other [`Model`](super::Model) operation on both native and WASM targets.
///
/// One permit is acquired before the first attempt and held across retries,
/// hedges, and streamed reading until the operation finishes or its stream is
/// dropped.
#[derive(Clone)]
pub struct PermitPool {
    inner: Arc<Mutex<PoolState>>,
}

struct PoolState {
    available: usize,
    next_waiter: u64,
    waiters: VecDeque<(u64, Waker)>,
}

impl fmt::Debug for PermitPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let available = self.available();
        f.debug_struct("PermitPool")
            .field("available", &available)
            .finish()
    }
}

impl PartialEq for PermitPool {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl PermitPool {
    /// Create a pool holding `capacity` concurrent permits.
    ///
    /// A pool with `capacity == 0` never issues permits, so [`Self::acquire`]
    /// waits until cancelled or timed out by a [`Deadline`].
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolState {
                available: capacity,
                next_waiter: 1,
                waiters: VecDeque::new(),
            })),
        }
    }

    /// Number of permits currently available.
    #[must_use]
    pub fn available(&self) -> usize {
        crate::lock(&self.inner).available
    }

    /// Acquire one RAII [`Permit`], waiting in FIFO order if none are free.
    #[must_use]
    pub fn acquire(&self) -> AcquirePermit {
        AcquirePermit {
            pool: self.clone(),
            waiter_id: None,
            acquired: false,
        }
    }

    /// Try to acquire one [`Permit`] immediately without waiting.
    #[must_use]
    pub fn try_acquire(&self) -> Option<Permit> {
        let mut state = crate::lock(&self.inner);
        if state.available > 0 && state.waiters.is_empty() {
            state.available = state.available.saturating_sub(1);
            Some(Permit { pool: self.clone() })
        } else {
            None
        }
    }

    fn release(&self) {
        let waker = {
            let mut state = crate::lock(&self.inner);
            state.available = state.available.saturating_add(1);
            state.waiters.front().map(|(_, waker)| waker.clone())
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// RAII permit checked out from a [`PermitPool`]. Dropping it releases the
/// permit immediately and wakes the next queued waiter.
pub struct Permit {
    pool: PermitPool,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.pool.release();
    }
}

/// Future resolving to an RAII [`Permit`] from a [`PermitPool`].
///
/// Cancellation-safe: dropping before readiness removes the waiter from the
/// queue and wakes the next waiter if a permit is available.
pub struct AcquirePermit {
    pool: PermitPool,
    waiter_id: Option<u64>,
    acquired: bool,
}

impl Future for AcquirePermit {
    type Output = Permit;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let (outcome, wake_next, dropped_waker) = {
            let mut state = crate::lock(&this.pool.inner);
            let at_front = match this.waiter_id {
                None => state.waiters.is_empty(),
                Some(id) => state.waiters.front().is_none_or(|(front, _)| *front == id),
            };
            if state.available > 0 && at_front {
                state.available = state.available.saturating_sub(1);
                let removed = this.waiter_id.take().and_then(|id| {
                    state
                        .waiters
                        .iter()
                        .position(|(w, _)| *w == id)
                        .and_then(|pos| state.waiters.remove(pos))
                        .map(|(_, waker)| waker)
                });
                this.acquired = true;
                // Pass wakeups along when multiple permits were released before
                // the front waiter polled, preventing lost wakeups for waiters
                // behind it.
                let next = if state.available > 0 {
                    state.waiters.front().map(|(_, waker)| waker.clone())
                } else {
                    None
                };
                (
                    Poll::Ready(Permit {
                        pool: this.pool.clone(),
                    }),
                    next,
                    removed,
                )
            } else {
                let replaced = match this.waiter_id {
                    Some(id) => {
                        if let Some((_, slot)) = state.waiters.iter_mut().find(|(w, _)| *w == id) {
                            Some(std::mem::replace(slot, cx.waker().clone()))
                        } else {
                            state.waiters.push_back((id, cx.waker().clone()));
                            None
                        }
                    }
                    None => {
                        let id = state.next_waiter;
                        state.next_waiter = state.next_waiter.saturating_add(1);
                        this.waiter_id = Some(id);
                        state.waiters.push_back((id, cx.waker().clone()));
                        None
                    }
                };
                (Poll::Pending, None, replaced)
            }
        };
        drop(dropped_waker);
        if let Some(waker) = wake_next {
            waker.wake();
        }
        outcome
    }
}

impl Drop for AcquirePermit {
    fn drop(&mut self) {
        if self.acquired {
            return;
        }
        let Some(id) = self.waiter_id.take() else {
            return;
        };
        let (next, removed) = {
            let mut state = crate::lock(&self.pool.inner);
            let removed = state
                .waiters
                .iter()
                .position(|(w, _)| *w == id)
                .and_then(|pos| state.waiters.remove(pos))
                .map(|(_, waker)| waker);
            let next = if state.available > 0 {
                state.waiters.front().map(|(_, waker)| waker.clone())
            } else {
                None
            };
            (next, removed)
        };
        drop(removed);
        if let Some(waker) = next {
            waker.wake();
        }
    }
}

/// Total wall-time budget covering permit acquisition, retries, hedges,
/// fallbacks, and decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline {
    /// Maximum total duration for the operation.
    pub total: Duration,
}

impl Deadline {
    /// Enforce a total deadline of `total`.
    #[must_use]
    pub const fn total(total: Duration) -> Self {
        Self { total }
    }
}

/// Backoff schedule between retry attempts.
#[derive(Clone, Debug, PartialEq)]
pub struct Backoff {
    /// Delay before the first retry (`retry_index == 0`).
    pub initial: Duration,
    /// Upper bound on computed delays.
    pub max: Duration,
    /// Multiplier applied per retry (`1.0` for fixed delay, `2.0` for exponential).
    pub multiplier: f64,
}

impl Default for Backoff {
    fn default() -> Self {
        Self::exponential(Duration::from_millis(200), Duration::from_secs(5))
    }
}

impl Backoff {
    /// Fixed delay between every retry attempt.
    #[must_use]
    pub const fn fixed(delay: Duration) -> Self {
        Self {
            initial: delay,
            max: delay,
            multiplier: 1.0,
        }
    }

    /// Exponential backoff starting at `initial`, doubling up to `max`.
    #[must_use]
    pub const fn exponential(initial: Duration, max: Duration) -> Self {
        Self {
            initial,
            max,
            multiplier: 2.0,
        }
    }

    /// Delay before retry `retry_index` (0-based: `0` is the first retry after
    /// the initial attempt failed).
    #[must_use]
    pub fn delay(&self, retry_index: u32) -> Duration {
        if self.initial.is_zero() || self.max.is_zero() {
            return Duration::ZERO;
        }
        let base = self.initial.as_secs_f64();
        let factor = if self.multiplier.is_finite() && self.multiplier > 0.0 {
            self.multiplier
        } else {
            1.0
        };
        let exponent = i32::try_from(retry_index).unwrap_or(i32::MAX);
        let scaled = base * factor.powi(exponent);
        let capped = scaled.min(self.max.as_secs_f64()).max(0.0);
        Duration::try_from_secs_f64(capped).unwrap_or(self.max)
    }
}

/// Retry policy specifying how many retries follow the initial send, which
/// [`FailureClass`]es qualify, and the backoff between retries.
///
/// For streamed replies, automatic retry, stall resend, hedge, and fallback
/// commit to an attempt as soon as it queues its first successful stream item
/// (including non-text parts and [`Item::Unknown`](crate::streaming::Item::Unknown))
/// or completes cleanly. Once any output has been published to the stream,
/// automatic layers never switch attempts because published output cannot be
/// retracted. Callers that need a stricter domain-level commit boundary (for
/// example, retrying until the first visible answer text) should run an outer
/// loop using [`Self::allows`], [`Self::delay_for`], and a [`PolicyClock`]
/// with a fresh stream and owned request, never retrying after forwarding any
/// external side effect.
#[derive(Clone, Debug, PartialEq)]
pub struct RetryPolicy {
    /// Number of retries *after* the initial attempt (`0` sends once, `3` sends
    /// up to four times).
    pub retries: u32,
    /// Failure classes eligible for retry. Defaults to transient classes
    /// (`RateLimited`, `Overloaded`, `Transport`, `Timeout`) — never `Final`
    /// (such as `insufficient_quota`), `Refusal`, or `Auth`.
    pub on: Vec<FailureClass>,
    /// Delay schedule when the provider does not supply a `Retry-After` hint.
    pub backoff: Backoff,
}

impl RetryPolicy {
    /// Default retryable failure classes: all transient classes.
    #[must_use]
    pub fn default_classes() -> Vec<FailureClass> {
        vec![
            FailureClass::RateLimited,
            FailureClass::Overloaded,
            FailureClass::Transport,
            FailureClass::Timeout,
        ]
    }

    /// Build a retry policy allowing `retries` retries after the initial send
    /// on transient failure classes with default exponential backoff.
    #[must_use]
    pub fn new(retries: u32) -> Self {
        Self {
            retries,
            on: Self::default_classes(),
            backoff: Backoff::default(),
        }
    }

    /// Override the failure classes eligible for retry.
    #[must_use]
    pub fn on(mut self, classes: impl IntoIterator<Item = FailureClass>) -> Self {
        self.on = classes.into_iter().collect();
        self
    }

    /// Override the backoff schedule.
    #[must_use]
    pub fn with_backoff(mut self, backoff: Backoff) -> Self {
        self.backoff = backoff;
        self
    }

    /// Whether `class` is eligible for retry under this policy.
    #[must_use]
    pub fn allows(&self, class: FailureClass) -> bool {
        self.on.contains(&class)
    }

    /// Delay before retry attempt `retry_index` (`0` for the first retry) for
    /// a [`ProviderError`], honoring a provider `Retry-After` hint when present
    /// (capped at `LONGEST_TIMER`) and falling back to [`Self::backoff`].
    #[must_use]
    pub fn delay_for(
        &self,
        error: &ProviderError,
        retry_index: u32,
        system_time: std::time::SystemTime,
    ) -> Duration {
        self.delay_for_report(&error.report(), retry_index, system_time)
    }

    /// Delay before retry attempt `retry_index` (`0` for the first retry) for
    /// an [`ErrorReport`](crate::error::ErrorReport), honoring a provider
    /// `Retry-After` hint when present and falling back to [`Self::backoff`],
    /// capped at `LONGEST_TIMER`.
    #[must_use]
    pub fn delay_for_report(
        &self,
        report: &crate::error::ErrorReport,
        retry_index: u32,
        system_time: std::time::SystemTime,
    ) -> Duration {
        report
            .retry_after(system_time)
            .unwrap_or_else(|| self.backoff.delay(retry_index))
            .min(LONGEST_TIMER)
    }

    /// Sleep for `duration` using the same bounded timer slicing as
    /// [`WallClock`] so large waits never overflow native `Instant` or fire
    /// early on WASM.
    pub async fn sleep_bounded(duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let clock = WallClock::default();
        let target = clock.now().saturating_add(duration);
        clock.sleep_until(target).await;
    }

    /// Wall-clock `SystemTime` usable on both native and WASM targets.
    #[must_use]
    pub fn wall_system_time() -> std::time::SystemTime {
        let since_epoch = web_time::SystemTime::now()
            .duration_since(web_time::SystemTime::UNIX_EPOCH)
            .unwrap_or_default();
        std::time::UNIX_EPOCH + since_epoch
    }
}

/// Stream stall bound with optional early resend before the first output item.
///
/// Only decoded wire frames reset `idle`; SSE comments and keepalive whitespace
/// do not. Once the first item has been delivered to the caller, no resend
/// occurs and a subsequent stall returns [`ProviderError::Stalled`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StallPolicy {
    /// Maximum silence between frames before failing as [`ProviderError::Stalled`].
    pub idle: Duration,
    /// Number of times to resend the identical request if it stalls before
    /// emitting any output item. Default `0`.
    pub resend_before_output: u8,
}

impl StallPolicy {
    /// Stall bound with `idle` timeout and `resend_before_output = 0`.
    #[must_use]
    pub const fn new(idle: Duration) -> Self {
        Self {
            idle,
            resend_before_output: 0,
        }
    }

    /// Configure how many pre-output stall resends are allowed.
    #[must_use]
    pub const fn with_resend_before_output(mut self, count: u8) -> Self {
        self.resend_before_output = count;
        self
    }
}

/// Hedging layer launching one identical backup request after `after` if the
/// first attempt has not yet delivered output.
///
/// Runs inline on the caller's task under the same [`Permit`] (so a 1-permit
/// pool never deadlocks) and stays WASM-safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hedge {
    /// Delay after starting the first attempt before sending the hedge.
    pub after: Duration,
    /// Optional total time cap for the hedged operation (tightened by any
    /// outer [`Deadline`]).
    pub total: Option<Duration>,
}

impl Hedge {
    /// Send one hedge after `after`, with no separate total cap.
    #[must_use]
    pub const fn after(after: Duration) -> Self {
        Self { after, total: None }
    }

    /// Cap total operation wall time at `total` (tightened by any outer
    /// [`Deadline`]).
    #[must_use]
    pub const fn with_total(mut self, total: Duration) -> Self {
        self.total = Some(total);
        self
    }
}

/// Fallback layer that replays the identical request with only its model field
/// changed when the primary model fails on a matching failure class or HTTP
/// status before output is committed (that is, before the first successful
/// queued stream item, including non-text and [`Item::Unknown`](crate::streaming::Item::Unknown)
/// items, or terminal completion).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fallback {
    /// Ordered fallback model identifiers tried once each after the primary.
    pub models: Vec<String>,
    /// Failure classes that trigger fallback.
    pub on: Vec<FailureClass>,
    /// Optional HTTP status codes (such as `404`) that also trigger fallback.
    pub on_status: Vec<u16>,
}

impl Fallback {
    /// Fall back to `models` in order on transient transport, overload, and
    /// rate-limit failures.
    #[must_use]
    pub fn to(models: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            models: models.into_iter().map(Into::into).collect(),
            on: vec![
                FailureClass::Transport,
                FailureClass::Overloaded,
                FailureClass::RateLimited,
            ],
            on_status: Vec::new(),
        }
    }

    /// Replace the failure classes eligible for fallback.
    #[must_use]
    pub fn on(mut self, classes: impl IntoIterator<Item = FailureClass>) -> Self {
        self.on = classes.into_iter().collect();
        self
    }

    /// Also fall back on specific HTTP status codes (for example `404`).
    #[must_use]
    pub fn on_status(mut self, statuses: impl IntoIterator<Item = u16>) -> Self {
        self.on_status = statuses.into_iter().collect();
        self
    }

    /// Whether the error's failure class or HTTP status matches this policy.
    /// A match alone does not authorize replay. The driver also requires
    /// uncommitted output and an available model the request can switch to.
    #[must_use]
    pub fn matches(&self, error: &ProviderError) -> bool {
        if self.on.contains(&error.failure_class()) {
            return true;
        }
        error
            .provider_response_status()
            .is_some_and(|status| self.on_status.contains(&status.as_u16()))
    }
}

/// Response and transport limits enforced by the driver for every operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// Maximum response body size in bytes, enforced incrementally for both
    /// unary and streamed replies. Exceeding it fails with
    /// [`ProviderError::TooLarge`].
    pub max_response_bytes: Option<usize>,
}

impl Limits {
    /// Enforce a maximum response body size of `bytes`.
    #[must_use]
    pub const fn max_response_bytes(bytes: usize) -> Self {
        Self {
            max_response_bytes: Some(bytes),
        }
    }
}

/// Canonical product of all request layers attached to a [`Model`](super::Model).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RequestPlan {
    /// Shared concurrency permit pool.
    pub permits: Option<PermitPool>,
    /// Total deadline covering permit wait through decoding.
    pub deadline: Option<Duration>,
    /// Pre-commit retry policy.
    pub retry: Option<RetryPolicy>,
    /// Stream idle timeout and pre-output stall resend policy.
    pub stall: Option<StallPolicy>,
    /// Optional single hedge launched after a delay.
    pub hedge: Option<Hedge>,
    /// Ordered fallback models tried on matching pre-commit failures.
    pub fallback: Option<Fallback>,
    /// Response byte limits.
    pub limits: Limits,
}

impl RequestPlan {
    fn effective_deadline(&self) -> Option<Duration> {
        match (self.deadline, self.hedge.and_then(|h| h.total)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    pub(crate) fn needs_request_clone(&self) -> bool {
        self.retry.as_ref().is_some_and(|r| r.retries > 0)
            || self.hedge.is_some()
            || self.fallback.is_some()
            || self.stall.is_some_and(|s| s.resend_before_output > 0)
    }
}

/// A request policy layer composable onto any [`Model`](super::Model) via
/// [`Model::layer`](super::Model::layer) without changing its type.
pub trait RequestLayer {
    /// Apply this layer to `plan`.
    fn apply(self, plan: &mut RequestPlan);
}

impl RequestLayer for PermitPool {
    fn apply(self, plan: &mut RequestPlan) {
        plan.permits = Some(self);
    }
}

impl RequestLayer for Deadline {
    fn apply(self, plan: &mut RequestPlan) {
        plan.deadline = Some(match plan.deadline {
            Some(existing) => existing.min(self.total),
            None => self.total,
        });
    }
}

impl RequestLayer for RetryPolicy {
    fn apply(self, plan: &mut RequestPlan) {
        plan.retry = Some(self);
    }
}

impl RequestLayer for StallPolicy {
    fn apply(self, plan: &mut RequestPlan) {
        plan.stall = Some(self);
    }
}

impl RequestLayer for Hedge {
    fn apply(self, plan: &mut RequestPlan) {
        plan.hedge = Some(self);
    }
}

impl RequestLayer for Fallback {
    fn apply(self, plan: &mut RequestPlan) {
        plan.fallback = Some(self);
    }
}

impl RequestLayer for Limits {
    fn apply(self, plan: &mut RequestPlan) {
        if let Some(limit) = self.max_response_bytes {
            plan.limits.max_response_bytes = Some(match plan.limits.max_response_bytes {
                Some(existing) => existing.min(limit),
                None => limit,
            });
        }
    }
}

#[cfg(not(target_family = "wasm"))]
type MakeCodec<W> = Box<
    dyn FnOnce(
            bool,
        ) -> (
            Option<<W as Wire>::Reassembler>,
            Option<<W as Wire>::Decoder>,
        ) + Send,
>;

#[cfg(target_family = "wasm")]
type MakeCodec<W> = Box<
    dyn FnOnce(
        bool,
    ) -> (
        Option<<W as Wire>::Reassembler>,
        Option<<W as Wire>::Decoder>,
    ),
>;

type WireReply<W> = Reply<
    <W as Wire>::Op,
    <W as Wire>::Frame,
    <W as Wire>::Decoder,
    <W as Wire>::Reassembler,
    MakeCodec<W>,
>;

struct AttemptSpanGuard {
    telemetry: ProviderRequestSpan,
    started_at: Duration,
    clock: SharedClock,
}

impl Drop for AttemptSpanGuard {
    fn drop(&mut self) {
        let now = self.clock.0.now();
        let empty = crate::telemetry::ResponseTelemetry::default();
        self.telemetry.finish(
            now.saturating_sub(self.started_at),
            None,
            &empty,
            FailureClass::Cancelled.as_str(),
        );
    }
}

struct ActiveAttempt<W: Wire> {
    session: LinkSession<WireReply<W>>,
    guard: AttemptSpanGuard,
}

impl<W: Wire> ActiveAttempt<W> {
    fn finish_ok(&mut self, now: Duration) {
        let state = &self.session.machine.state;
        let resp = <W::Op as Operation>::response_telemetry(state);
        self.guard.telemetry.finish(
            now.saturating_sub(self.guard.started_at),
            state.status,
            &resp,
            "ok",
        );
    }

    fn finish_err(&mut self, now: Duration, error: &ProviderError) {
        let state = &self.session.machine.state;
        let status = state
            .status
            .or_else(|| error.provider_response_status().map(|s| s.as_u16()));
        let resp = <W::Op as Operation>::response_telemetry(state);
        self.guard.telemetry.finish(
            now.saturating_sub(self.guard.started_at),
            status,
            &resp,
            error.failure_class().as_str(),
        );
    }

    fn finish_cancelled(&mut self, now: Duration) {
        let state = &self.session.machine.state;
        let resp = <W::Op as Operation>::response_telemetry(state);
        self.guard.telemetry.finish(
            now.saturating_sub(self.guard.started_at),
            state.status,
            &resp,
            FailureClass::Cancelled.as_str(),
        );
    }
}

enum AttemptOutcome {
    Pending,
    Committed(ControlFlow<()>),
    Failed(ProviderError),
}

enum Stage<W: Wire> {
    Init,
    WaitingPermit(AcquirePermit),
    Racing {
        primary: Option<ActiveAttempt<W>>,
        hedge: Option<ActiveAttempt<W>>,
        hedge_due: Option<Duration>,
        hedge_timer: Option<WasmBoxedFuture<'static, ()>>,
        last_error: Option<ProviderError>,
    },
    Backoff {
        due: Duration,
        timer: WasmBoxedFuture<'static, ()>,
    },
    Committed(ActiveAttempt<W>),
    Done,
}

/// Configuration for building a [`PlannedReading`] from `Model::open`.
pub(crate) struct PlanLaunch<W: Wire, T> {
    pub(crate) wire: W,
    pub(crate) transport: T,
    pub(crate) mode: Mode,
    pub(crate) base_extensions: http::Extensions,
    pub(crate) plan: RequestPlan,
    pub(crate) idle_timeout: Option<Duration>,
    pub(crate) clock: SharedClock,
    pub(crate) prepared: crate::wire::Prepared,
    pub(crate) call_span: tracing::Span,
    pub(crate) first_payload: Option<W::Payload>,
    pub(crate) first_state: Option<State<W::Op>>,
    pub(crate) placeholder_state: State<W::Op>,
    pub(crate) raw_request: Option<Request<W>>,
    pub(crate) prepared_request: Option<Request<W>>,
    pub(crate) request_telemetry: RequestTelemetry,
    pub(crate) provider: String,
    pub(crate) primary_model: String,
}

/// Unified [`Reading`] executing a [`RequestPlan`] with canonical nesting:
/// `Deadline ⊃ Permits ⊃ Fallback ⊃ Retry / StallResend ⊃ Hedge ⊃ Attempt`.
pub(crate) struct PlannedReading<W: Wire, T: Transport<W>> {
    wire: W,
    transport: T,
    mode: Mode,
    base_extensions: http::Extensions,
    plan: RequestPlan,
    idle_timeout: Option<Duration>,
    clock: SharedClock,
    prepared: crate::wire::Prepared,
    call_span: tracing::Span,
    call_id: CallId,
    next_attempt: u32,
    first_payload: Option<W::Payload>,
    first_state: Option<State<W::Op>>,
    raw_request: Option<Request<W>>,
    prepared_request: Option<Request<W>>,
    request_telemetry: RequestTelemetry,
    provider: String,
    primary_model: String,
    /// `0` = primary model; `1..=fallback.models.len()` = fallback index + 1.
    model_index: usize,
    retries_used: u32,
    omitted_retry_delay: Option<Duration>,
    stall_resends_used: u8,
    started_at: Option<Duration>,
    total_deadline_at: Option<Duration>,
    deadline_timer: Option<WasmBoxedFuture<'static, ()>>,
    permit: Option<Permit>,
    stage: Stage<W>,
    placeholder_state: State<W::Op>,
    placeholder_items: Items<W::Op>,
}

impl<W: Wire, T: Transport<W>> PlannedReading<W, T> {
    pub(crate) fn new(launch: PlanLaunch<W, T>) -> Self {
        Self {
            wire: launch.wire,
            transport: launch.transport,
            mode: launch.mode,
            base_extensions: launch.base_extensions,
            plan: launch.plan,
            idle_timeout: launch.idle_timeout,
            clock: launch.clock,
            prepared: launch.prepared,
            call_span: launch.call_span,
            call_id: CallId::next(),
            next_attempt: 1,
            first_payload: launch.first_payload,
            first_state: launch.first_state,
            raw_request: launch.raw_request,
            prepared_request: launch.prepared_request,
            request_telemetry: launch.request_telemetry,
            provider: launch.provider,
            primary_model: launch.primary_model,
            model_index: 0,
            retries_used: 0,
            omitted_retry_delay: None,
            stall_resends_used: 0,
            started_at: None,
            total_deadline_at: None,
            deadline_timer: None,
            permit: None,
            stage: Stage::Init,
            placeholder_state: launch.placeholder_state,
            placeholder_items: Items::<W::Op>::default(),
        }
    }

    fn current_model_name(&self) -> String {
        if self.model_index == 0 {
            self.primary_model.clone()
        } else {
            self.plan
                .fallback
                .as_ref()
                .and_then(|fb| fb.models.get(self.model_index.saturating_sub(1)))
                .cloned()
                .unwrap_or_else(|| self.primary_model.clone())
        }
    }

    fn can_fallback_to(&self, model: &str) -> bool {
        let Some(base) = self.raw_request.as_ref().or(self.prepared_request.as_ref()) else {
            return false;
        };
        <W::Op as Operation>::with_model_override(base, model).is_some()
            || self.wire.with_model(model).is_some()
    }

    fn effective_idle(&self) -> Option<Duration> {
        let raw = self
            .plan
            .stall
            .map(|stall| stall.idle)
            .or(self.idle_timeout);
        raw.filter(|idle| *idle <= LONGEST_TIMER)
    }

    fn expired(&self) -> Option<ProviderError> {
        let deadline = self.total_deadline_at?;
        let total = self.plan.effective_deadline()?;
        (self.clock.0.now() >= deadline).then_some(ProviderError::TimedOut(total))
    }

    fn build_attempt(&mut self, now: Duration) -> Result<ActiveAttempt<W>, ProviderError> {
        let model_name = self.current_model_name();

        let (wire, payload, state) = if self.model_index == 0
            && let (Some(payload), Some(state)) =
                (self.first_payload.take(), self.first_state.take())
        {
            (self.wire.clone(), payload, state)
        } else {
            let (wire, request) = if self.model_index == 0 {
                let Some(base_request) = self.prepared_request.as_ref() else {
                    return Err(ProviderError::request(
                        "this operation does not support cloning requests for retry, hedge, or fallback",
                    ));
                };
                let req = <W::Op as Operation>::clone_request(base_request).ok_or_else(|| {
                    ProviderError::request("request cannot be cloned for retry or hedge")
                })?;
                (self.wire.clone(), req)
            } else {
                let source = self
                    .raw_request
                    .as_ref()
                    .or(self.prepared_request.as_ref())
                    .ok_or_else(|| {
                        ProviderError::request(
                            "this operation does not support cloning requests for fallback",
                        )
                    })?;
                let (wire, req) = if let Some(overridden) =
                    <W::Op as Operation>::with_model_override(source, &model_name)
                {
                    (self.wire.clone(), overridden)
                } else if let Some(retargeted) = self.wire.with_model(&model_name) {
                    let req = <W::Op as Operation>::clone_request(source).ok_or_else(|| {
                        ProviderError::request("request cannot be cloned for fallback")
                    })?;
                    (retargeted, req)
                } else {
                    return Err(ProviderError::request(format!(
                        "model fallback to `{model_name}` is not supported by this operation or wire"
                    )));
                };
                let describe = Descriptor {
                    prepared: Some(&self.prepared),
                    ..wire.describe()
                };
                let prepared_req = if self.raw_request.is_some() {
                    <W::Op as Operation>::prepare(req, &describe)?
                } else {
                    req
                };
                (wire, prepared_req)
            };
            let describe = Descriptor {
                prepared: Some(&self.prepared),
                ..wire.describe()
            };
            let mut call = Call::with_span(&describe, self.mode, self.call_span.clone());
            let fold = <W::Op as Operation>::fold(&request, &mut call);
            let payload = wire.encode(request, self.mode)?;
            (wire, payload, State::new(fold))
        };

        let attempt_num = self.next_attempt;
        let mut extensions = self.base_extensions.clone();
        extensions.insert(AttemptMeta {
            call: self.call_id,
            attempt: attempt_num,
        });
        if let Some(limit) = self.plan.limits.max_response_bytes {
            extensions.insert(MaxResponseBytes(limit));
        }

        if let Some(timeout) = self.expired() {
            return Err(timeout);
        }
        let telemetry =
            ProviderRequestSpan::open(&self.provider, &model_name, &self.request_telemetry);
        let exchange = Exchange {
            mode: self.mode,
            extensions,
        };
        let opening = {
            let _entered = telemetry.span().enter();
            // Even entering the span can run synchronous subscriber code.
            if let Some(timeout) = self.expired() {
                return Err(timeout);
            }
            self.transport.send(payload, exchange)
        };
        self.next_attempt = attempt_num.saturating_add(1);
        telemetry.span().record("attempt", attempt_num);
        let wire_for_make = wire;
        let make: MakeCodec<W> = Box::new(move |whole: bool| {
            (
                (!whole).then(|| wire_for_make.reassembler()),
                Some(wire_for_make.decoder()),
            )
        });
        let mut reply = Reply::with_state(state, Some(make), None, None, now);
        match self.mode {
            Mode::Streaming => reply.idle = self.effective_idle(),
            Mode::Unary => reply.http = Some(Default::default()),
        }
        let session = LinkSession::new(reply, opening);
        Ok(ActiveAttempt {
            session,
            guard: AttemptSpanGuard {
                telemetry,
                started_at: now,
                clock: self.clock.clone(),
            },
        })
    }

    fn start_racing(&mut self, now: Duration) -> Result<(), ProviderError> {
        let primary = self.build_attempt(now)?;
        let (hedge_due, hedge_timer) = match self.plan.hedge {
            Some(hedge) if self.prepared_request.is_some() => {
                let due = now.saturating_add(hedge.after);
                let timer = self.clock.0.sleep_until(due);
                (Some(due), Some(timer))
            }
            _ => (None, None),
        };
        self.stage = Stage::Racing {
            primary: Some(primary),
            hedge: None,
            hedge_due,
            hedge_timer,
            last_error: None,
        };
        Ok(())
    }

    fn poll_attempt(
        attempt: &mut ActiveAttempt<W>,
        cx: &mut Context<'_>,
        clock: &SharedClock,
    ) -> AttemptOutcome {
        /// Maximum consecutive synchronous non-emitting turns before yielding
        /// so total deadlines and sibling hedged attempts stay responsive.
        const MAX_EMPTY_TURNS: usize = 64;

        let mut empty_turns = 0usize;
        loop {
            let poll = {
                let _entered = attempt.guard.telemetry.span().enter();
                attempt.session.poll_turn(cx, clock)
            };
            let now = clock.0.now();
            if attempt.session.machine.state.status.is_some()
                || !attempt.session.tx.events.is_empty()
            {
                attempt.guard.telemetry.record_first_byte(
                    attempt.session.machine.state.status,
                    now.saturating_sub(attempt.guard.started_at),
                );
            }
            match poll {
                Poll::Pending => return AttemptOutcome::Pending,
                Poll::Ready(Err(err)) => return AttemptOutcome::Failed(err),
                Poll::Ready(Ok(ControlFlow::Continue(()))) => {
                    if let Some(front) = attempt.session.tx.events.front() {
                        return match front {
                            Ok(_) => AttemptOutcome::Committed(ControlFlow::Continue(())),
                            Err(err) => AttemptOutcome::Failed(err.clone()),
                        };
                    }
                    empty_turns = empty_turns.saturating_add(1);
                    if empty_turns >= MAX_EMPTY_TURNS {
                        cx.waker().wake_by_ref();
                        return AttemptOutcome::Pending;
                    }
                }
                Poll::Ready(Ok(ControlFlow::Break(()))) => {
                    if let Some(Err(err)) = attempt.session.tx.events.iter().find(|i| i.is_err()) {
                        return AttemptOutcome::Failed(err.clone());
                    }
                    return AttemptOutcome::Committed(ControlFlow::Break(()));
                }
            }
        }
    }

    /// Commit a winning attempt from `Stage::Racing`.
    ///
    /// For unary operations that emit no stream items (`Event = Infallible` or
    /// empty items on `Break(())`), validates `State::conclude` *before*
    /// cancelling the sibling attempt or settling telemetry as `"ok"`. If
    /// `conclude` fails (for example mismatched Decisions answer count), this
    /// returns `Err(err)` so a pending hedge can still win and retry/fallback
    /// sees the real error.
    fn commit_racing_winner(
        &mut self,
        mut attempt: ActiveAttempt<W>,
        flow: ControlFlow<()>,
        mut loser: Option<ActiveAttempt<W>>,
        now: Duration,
    ) -> Result<ControlFlow<()>, (ProviderError, Option<ActiveAttempt<W>>)> {
        if self.mode == Mode::Unary
            && matches!(flow, ControlFlow::Break(()))
            && attempt.session.tx.events.is_empty()
        {
            let ActiveAttempt { session, mut guard } = attempt;
            let state = session.into_machine().state;
            let status = state.status;
            let route = state.route.clone();
            let request_id = state.request_id.clone();
            let document = state.document.clone();
            let raw = state.raw.clone();
            let resp_telemetry = <W::Op as Operation>::response_telemetry(&state);
            match state.conclude(&self.provider) {
                Ok(response) => {
                    if let Some(mut loser) = loser.take() {
                        loser.finish_cancelled(now);
                    }
                    guard.telemetry.finish(
                        now.saturating_sub(guard.started_at),
                        status,
                        &resp_telemetry,
                        "ok",
                    );
                    self.placeholder_state.response = Some(response);
                    self.placeholder_state.status = status;
                    self.placeholder_state.route = route;
                    self.placeholder_state.request_id = request_id;
                    self.placeholder_state.document = document;
                    self.placeholder_state.raw = raw;
                    self.stage = Stage::Done;
                    self.permit = None;
                    return Ok(ControlFlow::Break(()));
                }
                Err(err) => {
                    let err_status =
                        status.or_else(|| err.provider_response_status().map(|s| s.as_u16()));
                    guard.telemetry.finish(
                        now.saturating_sub(guard.started_at),
                        err_status,
                        &resp_telemetry,
                        err.failure_class().as_str(),
                    );
                    self.placeholder_state.status = status;
                    self.placeholder_state.route = route;
                    self.placeholder_state.request_id = request_id;
                    return Err((err, loser));
                }
            }
        }
        if let Some(mut loser) = loser.take() {
            loser.finish_cancelled(now);
        }
        if matches!(flow, ControlFlow::Break(())) {
            if attempt.session.machine.state.end.is_none()
                && attempt.session.machine.state.response.is_none()
            {
                attempt.finish_err(now, &ProviderError::Truncated);
            } else {
                attempt.finish_ok(now);
            }
            self.permit = None;
        }
        self.stage = Stage::Committed(attempt);
        Ok(flow)
    }

    fn check_total_deadline(&mut self, cx: &mut Context<'_>) -> Option<ProviderError> {
        let total = self.plan.effective_deadline()?;
        let deadline_at = self.total_deadline_at?;
        if self.clock.0.now() >= deadline_at {
            return Some(ProviderError::TimedOut(total));
        }
        const MAX_REARMS_PER_POLL: usize = 4;
        let mut rearms = 0usize;
        let mut prev_now = None;
        loop {
            let timer = self
                .deadline_timer
                .get_or_insert_with(|| self.clock.0.sleep_until(deadline_at));
            if timer.as_mut().poll(cx).is_pending() {
                return None;
            }
            let now = self.clock.0.now();
            if now >= deadline_at {
                return Some(ProviderError::TimedOut(total));
            }
            // Spurious or sliced timer wake before `deadline_at`: re-arm and
            // re-poll so a waker is always registered; yield after a bounded
            // number of re-arms or if time did not advance.
            self.deadline_timer = None;
            rearms = rearms.saturating_add(1);
            if prev_now == Some(now) || rearms >= MAX_REARMS_PER_POLL {
                cx.waker().wake_by_ref();
                return None;
            }
            prev_now = Some(now);
        }
    }

    fn cancel_in_flight(&mut self, now: Duration) {
        match &mut self.stage {
            Stage::Racing { primary, hedge, .. } => {
                if let Some(a) = primary.as_mut() {
                    a.finish_cancelled(now);
                }
                if let Some(a) = hedge.as_mut() {
                    a.finish_cancelled(now);
                }
            }
            Stage::Committed(a) => a.finish_cancelled(now),
            Stage::Init | Stage::WaitingPermit(_) | Stage::Backoff { .. } | Stage::Done => {}
        }
    }

    fn fail_all(&mut self, now: Duration, error: ProviderError) -> Poll<Turn> {
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Racing {
                mut primary,
                mut hedge,
                ..
            } => {
                if let Some(a) = primary.as_mut() {
                    a.finish_err(now, &error);
                }
                if let Some(a) = hedge.as_mut() {
                    a.finish_err(now, &error);
                }
            }
            Stage::Committed(mut attempt) => {
                attempt.finish_err(now, &error);
                // Preserve already-delivered items, request_id, status, and
                // route so `Streamed::partial()` and metadata remain intact
                // after a post-commit deadline timeout.
                self.placeholder_state = attempt.session.into_machine().state;
            }
            Stage::Init | Stage::WaitingPermit(_) | Stage::Backoff { .. } | Stage::Done => {}
        }
        self.permit = None;
        Poll::Ready(Err(error))
    }

    /// Handle a pre-commit failure after all concurrent attempts in the current
    /// race have failed. Decides stall-resend → retry → fallback → terminal.
    fn handle_pre_commit_failure(
        &mut self,
        now: Duration,
        error: ProviderError,
    ) -> Result<(), ProviderError> {
        // 1. Pre-output stall resend (`T3`).
        if self.prepared_request.is_some()
            && matches!(error, ProviderError::Stalled(_))
            && let Some(stall) = self.plan.stall
            && self.stall_resends_used < stall.resend_before_output
        {
            self.stall_resends_used = self.stall_resends_used.saturating_add(1);
            return self.start_racing(now);
        }

        // 2. Typed retry policy (`X2`).
        if self.prepared_request.is_some()
            && let Some(retry) = &self.plan.retry
            && self.retries_used < retry.retries
            && retry.allows(error.failure_class())
        {
            let retry_idx = self.retries_used;
            self.retries_used = self.retries_used.saturating_add(1);
            let wait = retry.delay_for(&error, retry_idx, self.clock.0.system_time());
            if let Some(deadline_at) = self.total_deadline_at
                && now.saturating_add(wait) >= deadline_at
            {
                self.omitted_retry_delay = Some(wait);
                return Err(error);
            }
            if wait.is_zero() {
                return self.start_racing(now);
            }
            let due = now.saturating_add(wait);
            let timer = self.clock.0.sleep_until(due);
            self.stage = Stage::Backoff { due, timer };
            return Ok(());
        }

        // 3. Fallback model (`T8`).
        if let Some(fallback) = &self.plan.fallback
            && let Some(next_model) = fallback.models.get(self.model_index)
            && fallback.matches(&error)
            && self.can_fallback_to(next_model)
        {
            self.model_index = self.model_index.saturating_add(1);
            self.retries_used = 0;
            self.stall_resends_used = 0;
            return self.start_racing(now);
        }

        Err(error)
    }
}

impl<W: Wire, T: Transport<W>> Reading<W::Op> for PlannedReading<W, T> {
    fn poll_turn(&mut self, cx: &mut Context<'_>, _clock: &Instant) -> Poll<Turn> {
        let now = self.clock.0.now();
        if self.started_at.is_none() {
            self.started_at = Some(now);
            if let Some(total) = self.plan.effective_deadline() {
                self.total_deadline_at = Some(now.saturating_add(total));
            }
        }

        loop {
            if let Some(timeout_err) = self.check_total_deadline(cx) {
                let now = self.clock.0.now();
                return self.fail_all(now, timeout_err);
            }

            let now = self.clock.0.now();
            match &mut self.stage {
                Stage::Init => {
                    if let Some(pool) = self.plan.permits.clone() {
                        self.stage = Stage::WaitingPermit(pool.acquire());
                    } else if let Err(err) = self.start_racing(now) {
                        return self.fail_all(now, err);
                    }
                }
                Stage::WaitingPermit(acquire) => {
                    let permit = ready!(Pin::new(acquire).poll(cx));
                    self.permit = Some(permit);
                    let now = self.clock.0.now();
                    if let Err(err) = self.start_racing(now) {
                        return self.fail_all(now, err);
                    }
                }
                Stage::Backoff { due, timer } => {
                    if now < *due {
                        ready!(timer.as_mut().poll(cx));
                        let after = self.clock.0.now();
                        if after < *due {
                            *timer = self.clock.0.sleep_until(*due);
                            continue;
                        }
                    }
                    let now = self.clock.0.now();
                    if let Err(err) = self.start_racing(now) {
                        return self.fail_all(now, err);
                    }
                }
                Stage::Racing { .. } => {
                    // Temporarily take stage so we can mutate `self` cleanly on transitions.
                    let Stage::Racing {
                        mut primary,
                        mut hedge,
                        mut hedge_due,
                        mut hedge_timer,
                        mut last_error,
                    } = std::mem::replace(&mut self.stage, Stage::Done)
                    else {
                        return Poll::Ready(Ok(ControlFlow::Break(())));
                    };

                    // 1. Poll primary if still running.
                    let mut failed_state: Option<State<W::Op>> = None;
                    if let Some(mut attempt) = primary.take() {
                        match Self::poll_attempt(&mut attempt, cx, &self.clock) {
                            AttemptOutcome::Pending => primary = Some(attempt),
                            AttemptOutcome::Committed(flow) => {
                                let now = self.clock.0.now();
                                match self.commit_racing_winner(attempt, flow, hedge.take(), now) {
                                    Ok(flow) => return Poll::Ready(Ok(flow)),
                                    Err((err, kept_hedge)) => {
                                        hedge = kept_hedge;
                                        last_error = Some(err);
                                    }
                                }
                            }
                            AttemptOutcome::Failed(err) => {
                                let now = self.clock.0.now();
                                attempt.finish_err(now, &err);
                                failed_state = Some(attempt.session.into_machine().state);
                                last_error = Some(err);
                            }
                        }
                    }

                    // 2. Launch hedge if due (and primary hasn't committed yet).
                    if hedge.is_none()
                        && let Some(live) = primary.as_mut()
                        && let Some(due) = hedge_due
                    {
                        const MAX_REARMS_PER_POLL: usize = 4;
                        let mut timer_fired = self.clock.0.now() >= due;
                        let mut rearms = 0usize;
                        let mut prev_now = None;
                        while !timer_fired {
                            let Some(timer) = hedge_timer.as_mut() else {
                                break;
                            };
                            if timer.as_mut().poll(cx).is_pending() {
                                break;
                            }
                            let now = self.clock.0.now();
                            if now >= due {
                                timer_fired = true;
                            } else {
                                hedge_timer = Some(self.clock.0.sleep_until(due));
                                rearms = rearms.saturating_add(1);
                                if prev_now == Some(now) || rearms >= MAX_REARMS_PER_POLL {
                                    cx.waker().wake_by_ref();
                                    break;
                                }
                                prev_now = Some(now);
                            }
                        }
                        if timer_fired {
                            hedge_due = None;
                            hedge_timer = None;
                            let now = self.clock.0.now();
                            match self.build_attempt(now) {
                                Ok(h) => hedge = Some(h),
                                Err(err) => {
                                    // Only total expiry ends the still-live primary.
                                    if let Some(timeout) = self.expired() {
                                        let now = self.clock.0.now();
                                        live.finish_err(now, &timeout);
                                        // End the opening before fail_all wakes a permit waiter.
                                        drop(primary);
                                        return self.fail_all(now, timeout);
                                    }
                                    last_error = Some(err);
                                }
                            }
                        }
                    }

                    // 3. Poll hedge if running.
                    if let Some(mut attempt) = hedge.take() {
                        match Self::poll_attempt(&mut attempt, cx, &self.clock) {
                            AttemptOutcome::Pending => hedge = Some(attempt),
                            AttemptOutcome::Committed(flow) => {
                                let now = self.clock.0.now();
                                match self.commit_racing_winner(attempt, flow, primary.take(), now)
                                {
                                    Ok(flow) => return Poll::Ready(Ok(flow)),
                                    Err((err, kept_primary)) => {
                                        primary = kept_primary;
                                        last_error = Some(err);
                                    }
                                }
                            }
                            AttemptOutcome::Failed(err) => {
                                let now = self.clock.0.now();
                                attempt.finish_err(now, &err);
                                failed_state = Some(attempt.session.into_machine().state);
                                last_error = Some(err);
                            }
                        }
                    }

                    // 4. If either attempt is still pending, stay in Racing.
                    if primary.is_some() || hedge.is_some() {
                        self.stage = Stage::Racing {
                            primary,
                            hedge,
                            hedge_due,
                            hedge_timer,
                            last_error,
                        };
                        return Poll::Pending;
                    }

                    // 5. All concurrent attempts failed before commit -> decide retry/fallback.
                    let err = last_error.unwrap_or(ProviderError::Truncated);
                    let now = self.clock.0.now();
                    if let Err(terminal) = self.handle_pre_commit_failure(now, err) {
                        if let Some(state) = failed_state {
                            self.placeholder_state = state;
                        }
                        self.stage = Stage::Done;
                        self.permit = None;
                        return Poll::Ready(Err(terminal));
                    }
                }
                Stage::Committed(attempt) => {
                    let poll = {
                        let _entered = attempt.guard.telemetry.span().enter();
                        attempt.session.poll_turn(cx, &self.clock)
                    };
                    let now = self.clock.0.now();
                    if attempt.session.machine.state.status.is_some()
                        || !attempt.session.tx.events.is_empty()
                    {
                        attempt.guard.telemetry.record_first_byte(
                            attempt.session.machine.state.status,
                            now.saturating_sub(attempt.guard.started_at),
                        );
                    }
                    let in_band_error = attempt
                        .session
                        .tx
                        .events
                        .iter()
                        .find_map(|item| item.as_ref().err())
                        .cloned();
                    match poll {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Ok(ControlFlow::Continue(()))) => {
                            if let Some(err) = in_band_error {
                                attempt.finish_err(now, &err);
                                self.permit = None;
                            }
                            return Poll::Ready(Ok(ControlFlow::Continue(())));
                        }
                        Poll::Ready(Ok(ControlFlow::Break(()))) => {
                            if let Some(err) = in_band_error {
                                attempt.finish_err(now, &err);
                            } else if attempt.session.machine.state.end.is_none()
                                && attempt.session.machine.state.response.is_none()
                            {
                                attempt.finish_err(now, &ProviderError::Truncated);
                            } else {
                                attempt.finish_ok(now);
                            }
                            self.permit = None;
                            return Poll::Ready(Ok(ControlFlow::Break(())));
                        }
                        Poll::Ready(Err(err)) => {
                            attempt.finish_err(now, &err);
                            self.permit = None;
                            return Poll::Ready(Err(err));
                        }
                    }
                }
                Stage::Done => return Poll::Ready(Ok(ControlFlow::Break(()))),
            }
        }
    }

    fn reply(&mut self) -> (&mut State<W::Op>, &mut Items<W::Op>) {
        match &mut self.stage {
            Stage::Committed(attempt) => (
                &mut attempt.session.machine.state,
                &mut attempt.session.tx.events,
            ),
            _ => (&mut self.placeholder_state, &mut self.placeholder_items),
        }
    }

    fn state(&self) -> &State<W::Op> {
        match &self.stage {
            Stage::Committed(attempt) => &attempt.session.machine.state,
            _ => &self.placeholder_state,
        }
    }

    fn omitted_retry_delay(&self) -> Option<Duration> {
        self.omitted_retry_delay
    }

    fn abort(&mut self) {
        let now = self.clock.0.now();
        match &mut self.stage {
            Stage::Committed(attempt) => {
                attempt.finish_cancelled(now);
                LinkSession::abort(&mut attempt.session);
                attempt.session.tx.events.clear();
                (
                    attempt.session.machine.decoder,
                    attempt.session.machine.reassembler,
                ) = (None, None);
            }
            _ => {
                self.cancel_in_flight(now);
                self.placeholder_items.clear();
                self.stage = Stage::Done;
            }
        }
        self.permit = None;
    }

    fn into_state(self: Box<Self>) -> State<W::Op> {
        let PlannedReading {
            stage,
            placeholder_state,
            ..
        } = *self;
        match stage {
            Stage::Committed(mut attempt) => {
                let now = attempt.guard.clock.0.now();
                attempt.finish_ok(now);
                attempt.session.into_machine().state
            }
            _ => placeholder_state,
        }
    }
}
