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
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker, ready};
use std::time::Duration;

use web_time::Instant;

use super::http_transport::MaxResponseBytes;
use super::{Exchange, LONGEST_TIMER, Model, Reply, Transport};
use crate::error::{FailureClass, ProviderError};
use crate::observer::{AttemptMeta, CallId};
use crate::session::{Clock as SessionClock, LinkSession};
use crate::streaming::{Reading, Streamed, Taken};
use crate::telemetry::{ProviderRequestSpan, RequestTelemetry, ResponseTelemetry};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend, WasmCompatSync};
use crate::wire::{Call, Mode, Operation, State, Wire};

/// Monotonic time source driving [`Deadline`], [`RetryPolicy`] backoff, [`Hedge`],
/// and [`StallPolicy`] timers on native and WASM targets.
pub trait PolicyClock: WasmCompatSend + WasmCompatSync + 'static {
    /// Elapsed duration since this clock's epoch.
    fn now(&self) -> Duration;

    /// Future completing once [`Self::now`] reaches `at`.
    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()>;

    /// Wall time at the retry decision, including for scrubbed HTTP dates.
    /// Override this as well as [`Self::now`] to simulate absolute retry dates.
    /// The default reads the system clock.
    fn system_time(&self) -> std::time::SystemTime {
        RetryPolicy::wall_system_time()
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
    waiters: VecDeque<(u64, Option<Waker>)>,
}

impl PoolState {
    fn take_permit(&mut self, waiter_id: Option<u64>) -> bool {
        if self.available == 0 || self.waiters.front().map(|(id, _)| *id) != waiter_id {
            return false;
        }
        self.available -= 1;
        true
    }

    fn remove(mut state: MutexGuard<'_, Self>, position: usize) {
        let removed = state.waiters.remove(position);
        Self::wake_front(state);
        drop(removed);
    }

    // A notified waiter keeps its place until it acquires or cancels. Either
    // way it passes any remaining capacity to the next waiter.
    fn wake_front(mut state: MutexGuard<'_, Self>) {
        if state.available > 0
            && let Some(waker) = state.waiters.front_mut().and_then(|(_, slot)| slot.take())
        {
            drop(state);
            waker.wake();
        }
    }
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
        }
    }

    /// Try to acquire one [`Permit`] immediately. Returns `None` if a waiter
    /// is queued, even when [`Self::available`] is positive.
    #[must_use]
    pub fn try_acquire(&self) -> Option<Permit> {
        crate::lock(&self.inner)
            .take_permit(None)
            .then(|| Permit { pool: self.clone() })
    }

    fn release(&self) {
        let mut state = crate::lock(&self.inner);
        state.available = state.available.saturating_add(1);
        PoolState::wake_front(state);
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
}

impl Future for AcquirePermit {
    type Output = Permit;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        // Waker clone, drop and wake can all re-enter the pool.
        let waker = cx.waker().clone();
        let mut state = crate::lock(&this.pool.inner);
        if state.take_permit(this.waiter_id) {
            let permit = Permit {
                pool: this.pool.clone(),
            };
            if this.waiter_id.take().is_some() {
                PoolState::remove(state, 0);
            }
            return Poll::Ready(permit);
        }
        if let Some(id) = this.waiter_id
            && let Some((_, slot)) = state.waiters.iter_mut().find(|(w, _)| *w == id)
        {
            let old = slot.replace(waker);
            drop(state);
            drop(old);
        } else {
            let id = state.next_waiter;
            state.next_waiter = state.next_waiter.saturating_add(1);
            this.waiter_id = Some(id);
            state.waiters.push_back((id, Some(waker)));
        }
        Poll::Pending
    }
}

impl Drop for AcquirePermit {
    fn drop(&mut self) {
        if let Some(id) = self.waiter_id {
            let state = crate::lock(&self.pool.inner);
            if let Some(pos) = state.waiters.iter().position(|(w, _)| *w == id) {
                PoolState::remove(state, pos);
            }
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
/// A non-success HTTP head rules out stall resend. If its body stalls, the
/// status and headers alone determine the failure, subject to the wire's
/// privacy settings. If a hedged sibling stalls too, the HTTP failure takes
/// precedence regardless of which attempt finished first. Retry and fallback
/// still apply to that failure.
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

    fn needs_request_clone(&self) -> bool {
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

struct AttemptSpanGuard {
    telemetry: ProviderRequestSpan,
    started_at: Duration,
    clock: SharedClock,
}

impl AttemptSpanGuard {
    fn finish(
        &mut self,
        now: Duration,
        status: Option<u16>,
        response: &ResponseTelemetry,
        outcome: Result<&str, &ProviderError>,
    ) {
        self.telemetry.finish(
            now.saturating_sub(self.started_at),
            status.or_else(|| {
                outcome
                    .err()?
                    .provider_response_status()
                    .map(|s| s.as_u16())
            }),
            response,
            outcome.unwrap_or_else(|error| error.failure_class().as_str()),
        );
    }
}

impl Drop for AttemptSpanGuard {
    fn drop(&mut self) {
        self.finish(
            self.clock.0.now(),
            None,
            &ResponseTelemetry::default(),
            Ok(FailureClass::Cancelled.as_str()),
        );
    }
}

struct ActiveAttempt<W: Wire> {
    session: LinkSession<Reply<W::Op, W::Frame, W::Decoder, W::Reassembler>>,
    guard: AttemptSpanGuard,
}

impl<W: Wire> ActiveAttempt<W> {
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let poll = {
            let _entered = self.guard.telemetry.span().enter();
            self.session.poll_turn(cx, &self.guard.clock)
        };
        let status = self.session.machine.state.status;
        if status.is_some() || !self.session.tx.events.is_empty() {
            self.guard.telemetry.record_first_byte(
                status,
                self.guard.clock.now().saturating_sub(self.guard.started_at),
            );
        }
        poll
    }

    fn poll_candidate(
        &mut self,
        cx: &mut Context<'_>,
        mode: Mode,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        // Bound synchronous work so a busy decoder cannot starve its sibling or the deadline.
        for _ in 0..64 {
            let turn = ready!(self.poll_turn(cx));
            let items = &mut self.session.tx.events;
            if mode == Mode::Unary {
                // Unary events are private to this fold, not published output.
                self.session.machine.state.drain(items, drop)?;
            }
            if !items.is_empty() || !matches!(turn, Ok(ControlFlow::Continue(()))) {
                return Poll::Ready(turn);
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }

    fn finish(&mut self, now: Duration, outcome: Result<&str, &ProviderError>) {
        let state = &self.session.machine.state;
        self.guard.finish(
            now,
            state.status,
            &<W::Op as Operation>::response_telemetry(state),
            outcome,
        );
    }

    fn finish_cancelled(&mut self, now: Duration) {
        self.finish(now, Ok(FailureClass::Cancelled.as_str()));
    }

    fn finish_stream_turn(
        &mut self,
        now: Duration,
        turn: &Result<ControlFlow<()>, ProviderError>,
    ) -> bool {
        let state = &self.session.machine.state;
        let truncated = ProviderError::Truncated;
        let events = &self.session.tx.events;
        let queued = || events.iter().find_map(|item| item.as_ref().err());
        let outcome = if let Some(error) = turn.as_ref().err().or_else(queued) {
            Err(error)
        } else if matches!(turn, Ok(ControlFlow::Continue(()))) {
            return false;
        } else if state.end.is_none() && state.response.is_none() {
            Err(&truncated)
        } else {
            Ok("ok")
        };
        self.guard.finish(
            now,
            state.status,
            &<W::Op as Operation>::response_telemetry(state),
            outcome,
        );
        true
    }
}

struct Timer {
    due: Duration,
    sleep: WasmBoxedFuture<'static, ()>,
}

impl Timer {
    fn new(clock: &SharedClock, due: Duration) -> Self {
        Self {
            due,
            sleep: clock.0.sleep_until(due),
        }
    }

    fn poll(&mut self, cx: &mut Context<'_>, clock: &SharedClock) -> Poll<()> {
        if clock.now() >= self.due {
            return Poll::Ready(());
        }
        // Sliced or spurious wakes need a fresh waker, but must not spin in one poll.
        let mut previous = None;
        for _ in 0..4 {
            ready!(self.sleep.as_mut().poll(cx));
            let now = clock.now();
            if now >= self.due {
                return Poll::Ready(());
            }
            self.sleep = clock.0.sleep_until(self.due);
            if previous == Some(now) {
                break;
            }
            previous = Some(now);
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

enum Stage<W: Wire> {
    Init,
    WaitingPermit(AcquirePermit),
    Racing {
        primary: Option<ActiveAttempt<W>>,
        hedge: Option<ActiveAttempt<W>>,
        launch: Option<Timer>,
        // The stream stamps errors with the selected attempt's request ID.
        refusal: Option<Box<(ProviderError, State<W::Op>)>>,
    },
    Backoff(Timer),
    Committed(ActiveAttempt<W>),
    Done,
}

/// Unified [`Reading`] executing a [`RequestPlan`] with canonical nesting:
/// `Deadline ⊃ Permits ⊃ Fallback ⊃ Retry / StallResend ⊃ Hedge ⊃ Attempt`.
struct PlannedReading<W: Wire, T: Transport<W>, Save> {
    save_rejection: Save,
    model: Model<W, T>,
    exchange: Exchange,
    call_span: tracing::Span,
    call_id: CallId,
    next_attempt: u32,
    first: Option<(W::Payload, State<W::Op>)>,
    raw_request: Option<<W::Op as Operation>::Request>,
    prepared_request: Option<<W::Op as Operation>::Request>,
    request_telemetry: RequestTelemetry,
    provider: String,
    primary_model: String,
    /// `0` = primary model; `1..=fallback.models.len()` = fallback index + 1.
    model_index: usize,
    retries_used: u32,
    omitted_retry_delay: Option<Duration>,
    stall_resends_used: u8,
    deadline: Option<Timer>,
    permit: Option<Permit>,
    stage: Stage<W>,
    placeholder_state: State<W::Op>,
}

impl<W: Wire, T: Transport<W>> Model<W, T> {
    /// Prepare and encode the first attempt now. Sending waits for the first poll.
    pub(super) fn open(
        &self,
        request: <W::Op as Operation>::Request,
        exchange: Exchange,
    ) -> Result<Streamed<W::Op>, ProviderError> {
        self.open_with(request, exchange, |_| {
            |_: &mut <W::Op as Operation>::Fold| {}
        })
    }

    pub(crate) fn open_with<F>(
        &self,
        request: <W::Op as Operation>::Request,
        exchange: Exchange,
        save_rejection: impl Fn(&<W::Op as Operation>::Fold) -> F + WasmCompatSend + 'static,
    ) -> Result<Streamed<W::Op>, ProviderError>
    where
        F: FnOnce(&mut <W::Op as Operation>::Fold),
    {
        let mode = exchange.mode;
        let describe = self.descriptor(&self.wire);
        let raw_request = if self.plan.fallback.is_some() {
            <W::Op as Operation>::clone_request(&request)
        } else {
            None
        };
        let request = <W::Op as Operation>::prepare(request, &describe)?;
        let provider = describe.name.to_owned();
        let primary_model = <W::Op as Operation>::request_model(&request)
            .or(describe.model)
            .unwrap_or_default()
            .to_owned();
        let request_telemetry = <W::Op as Operation>::request_telemetry(&request);
        let prepared_request = if self.plan.needs_request_clone() {
            <W::Op as Operation>::clone_request(&request)
        } else {
            None
        };
        let mut call = Call::new(&describe, mode);
        let fold = <W::Op as Operation>::fold(&request, &mut call);
        let span = call.span;
        // The caller needs pristine state while attempts race and after a unary
        // attempt consumes its own fold to produce the response.
        let mut placeholder_call = Call::with_span(&describe, mode, span.clone());
        let placeholder_fold = <W::Op as Operation>::fold(&request, &mut placeholder_call);
        let payload = self.wire.encode(request, mode)?;
        let reading = Box::new(PlannedReading {
            save_rejection,
            model: self.clone(),
            exchange,
            call_span: span.clone(),
            call_id: CallId::next(),
            next_attempt: 1,
            first: Some((payload, State::new(fold))),
            raw_request,
            prepared_request,
            request_telemetry,
            provider: provider.clone(),
            primary_model,
            model_index: 0,
            retries_used: 0,
            omitted_retry_delay: None,
            stall_resends_used: 0,
            deadline: None,
            permit: None,
            stage: Stage::Init,
            placeholder_state: State::new(placeholder_fold),
        });
        Ok(Streamed::new(reading, span, provider))
    }
}

impl<W, T, Save, F> PlannedReading<W, T, Save>
where
    W: Wire,
    T: Transport<W>,
    Save: Fn(&<W::Op as Operation>::Fold) -> F,
    F: FnOnce(&mut <W::Op as Operation>::Fold),
{
    fn current_model_name(&self) -> String {
        if self.model_index == 0 {
            self.primary_model.clone()
        } else {
            self.model
                .plan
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
            || self.model.wire.with_model(model).is_some()
    }

    fn effective_idle(&self) -> Option<Duration> {
        let raw = self
            .model
            .plan
            .stall
            .map(|stall| stall.idle)
            .or(self.model.idle_timeout);
        raw.filter(|idle| *idle <= LONGEST_TIMER)
    }

    fn expired(&self) -> Option<ProviderError> {
        let deadline = self.deadline.as_ref()?.due;
        let total = self.model.plan.effective_deadline()?;
        (self.model.clock.0.now() >= deadline).then_some(ProviderError::TimedOut(total))
    }

    fn build_attempt(&mut self, now: Duration) -> Result<ActiveAttempt<W>, ProviderError> {
        let model_name = self.current_model_name();

        let (wire, payload, state) = if let Some((payload, state)) = self.first.take() {
            (self.model.wire.clone(), payload, state)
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
                (self.model.wire.clone(), req)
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
                    (self.model.wire.clone(), overridden)
                } else if let Some(retargeted) = self.model.wire.with_model(&model_name) {
                    let req = <W::Op as Operation>::clone_request(source).ok_or_else(|| {
                        ProviderError::request("request cannot be cloned for fallback")
                    })?;
                    (retargeted, req)
                } else {
                    return Err(ProviderError::request(format!(
                        "model fallback to `{model_name}` is not supported by this operation or wire"
                    )));
                };
                let describe = self.model.descriptor(&wire);
                let prepared_req = if self.raw_request.is_some() {
                    <W::Op as Operation>::prepare(req, &describe)?
                } else {
                    req
                };
                (wire, prepared_req)
            };
            let describe = self.model.descriptor(&wire);
            let mut call = Call::with_span(&describe, self.exchange.mode, self.call_span.clone());
            let fold = <W::Op as Operation>::fold(&request, &mut call);
            let payload = wire.encode(request, self.exchange.mode)?;
            (wire, payload, State::new(fold))
        };

        let attempt_num = self.next_attempt;
        let mut exchange = self.exchange.clone();
        exchange.extensions.insert(AttemptMeta {
            call: self.call_id,
            attempt: attempt_num,
        });
        if let Some(limit) = self.model.plan.limits.max_response_bytes {
            exchange.extensions.insert(MaxResponseBytes(limit));
        }

        if let Some(timeout) = self.expired() {
            return Err(timeout);
        }
        let telemetry =
            ProviderRequestSpan::open(&self.provider, &model_name, &self.request_telemetry);
        let idle = self
            .effective_idle()
            .filter(|_| exchange.mode == Mode::Streaming);
        let provisional = idle.map(|_| Arc::default());
        exchange.provisional = provisional.clone();
        let opening = {
            let _entered = telemetry.span().enter();
            // Even entering the span can run synchronous subscriber code.
            if let Some(timeout) = self.expired() {
                return Err(timeout);
            }
            self.model.transport.send(payload, exchange)
        };
        self.next_attempt = attempt_num.saturating_add(1);
        telemetry.span().record("attempt", attempt_num);
        let mut reply = Reply::<W::Op, W::Frame, W::Decoder, W::Reassembler>::with_state(
            state, None, None, now,
        );
        reply.make = Some(Box::new(move |whole| {
            ((!whole).then(|| wire.reassembler()), Some(wire.decoder()))
        }));
        reply.provisional = provisional;
        match self.exchange.mode {
            Mode::Streaming => reply.idle = idle,
            Mode::Unary => reply.http = Some(Default::default()),
        }
        let session = LinkSession::new(reply, opening);
        Ok(ActiveAttempt {
            session,
            guard: AttemptSpanGuard {
                telemetry,
                started_at: now,
                clock: self.model.clock.clone(),
            },
        })
    }

    fn start_racing(&mut self, now: Duration) -> Result<(), ProviderError> {
        let primary = self.build_attempt(now)?;
        let launch = self
            .model
            .plan
            .hedge
            .filter(|_| self.prepared_request.is_some())
            .map(|hedge| Timer::new(&self.model.clock, now.saturating_add(hedge.after)));
        self.stage = Stage::Racing {
            primary: Some(primary),
            hedge: None,
            launch,
            refusal: None,
        };
        Ok(())
    }

    // Pending leaves the race open. Ready(None) scheduled a replay. Only a
    // published turn or the last failure can leave the race as Ready(Some).
    fn poll_racer(
        &mut self,
        cx: &mut Context<'_>,
        slot: &mut Option<ActiveAttempt<W>>,
        sibling: &mut Option<ActiveAttempt<W>>,
        refusal: &mut Option<Box<(ProviderError, State<W::Op>)>>,
    ) -> Poll<Option<Result<ControlFlow<()>, ProviderError>>> {
        let Some(mut attempt) = slot.take() else {
            return Poll::Pending;
        };
        let turn = match attempt.poll_candidate(cx, self.exchange.mode) {
            Poll::Pending => {
                *slot = Some(attempt);
                return Poll::Pending;
            }
            Poll::Ready(turn) => turn,
        };
        let now = self.model.clock.now();
        // Even a failing turn can have queued successful items before the error.
        let (visible, turn) = match attempt.session.tx.events.front() {
            Some(Ok(_)) => (true, turn),
            Some(Err(error)) => (false, Err(error.clone())),
            None => (false, turn),
        };
        let (winner, turn) = match turn {
            Err(error) if !visible => {
                attempt.finish(now, Err(&error));
                let state = attempt.session.into_machine().state;
                if sibling.is_some() {
                    if error
                        .provider_response_status()
                        .is_some_and(|s| !s.is_success())
                    {
                        *refusal = Some(Box::new((error, state)));
                    }
                    return Poll::Pending;
                }
                let (error, state) = match (error, refusal.take()) {
                    (ProviderError::Stalled(_), Some(saved)) => *saved,
                    (error, _) => (error, state),
                };
                return self.reject(error, |output| *output = state);
            }
            Ok(flow) if self.exchange.mode == Mode::Unary => {
                let ActiveAttempt { session, mut guard } = attempt;
                let mut state = session.into_machine().state;
                let response = <W::Op as Operation>::response_telemetry(&state);
                let status = state.status;
                let route = std::mem::take(&mut state.route);
                let request_id = state.request_id.clone();
                let metadata = |output: &mut State<W::Op>| {
                    output.status = status;
                    output.route = route;
                    output.request_id = request_id;
                };
                // Finalization consumes the fold. Publish its evidence only if
                // policy selects this error, never from a losing attempt.
                let save = (self.save_rejection)(&state.fold);
                let result = state.conclude(&self.provider);
                guard.finish(
                    self.model.clock.now(),
                    status,
                    &response,
                    result.as_ref().map(|_| "ok"),
                );
                let response = match result {
                    Ok(response) => response,
                    Err(_) if sibling.is_some() => return Poll::Pending,
                    Err(error) => {
                        return self.reject(error, |output| {
                            metadata(output);
                            save(&mut output.fold);
                        });
                    }
                };
                metadata(&mut self.placeholder_state);
                self.placeholder_state.response = Some(response);
                (Stage::Done, Ok(flow))
            }
            turn => (Stage::Committed(attempt), turn),
        };
        if let Some(mut loser) = sibling.take() {
            loser.finish_cancelled(now);
        }
        self.stage = winner;
        self.publish(turn).map(Some)
    }

    // Keep failed metadata private unless this is the error the caller receives.
    fn reject(
        &mut self,
        error: ProviderError,
        save: impl FnOnce(&mut State<W::Op>),
    ) -> Poll<Option<Result<ControlFlow<()>, ProviderError>>> {
        let now = self.model.clock.now();
        let Some(wait) = self.replay_delay(now, &error) else {
            save(&mut self.placeholder_state);
            return self.fail_all(now, error).map(Some);
        };
        if wait.is_zero() {
            if let Err(error) = self.start_racing(now) {
                return self.fail_all(now, error).map(Some);
            }
        } else {
            self.stage = Stage::Backoff(Timer::new(&self.model.clock, now.saturating_add(wait)));
        }
        Poll::Ready(None)
    }

    fn publish(
        &mut self,
        turn: Result<ControlFlow<()>, ProviderError>,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        if let Stage::Committed(attempt) = &mut self.stage
            && !attempt.finish_stream_turn(self.model.clock.now(), &turn)
        {
            return Poll::Ready(turn);
        }
        self.permit = None;
        Poll::Ready(turn)
    }

    fn fail_all(
        &mut self,
        now: Duration,
        error: ProviderError,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Racing { primary, hedge, .. } => {
                for mut attempt in primary.into_iter().chain(hedge) {
                    attempt.finish(now, Err(&error));
                }
            }
            Stage::Committed(mut attempt) => {
                attempt.finish(now, Err(&error));
                // Preserve already-delivered items, request_id, status, and
                // route so `Streamed::partial()` and metadata remain intact
                // after a post-commit deadline timeout.
                self.placeholder_state = attempt.session.into_machine().state;
            }
            Stage::Init | Stage::WaitingPermit(_) | Stage::Backoff(_) | Stage::Done => {}
        }
        self.permit = None;
        Poll::Ready(Err(error))
    }

    /// Select a replay and its delay, or return `None` to surface the original failure.
    fn replay_delay(&mut self, now: Duration, error: &ProviderError) -> Option<Duration> {
        // 1. Pre-output stall resend (`T3`).
        if self.prepared_request.is_some()
            && matches!(error, ProviderError::Stalled(_))
            && let Some(stall) = self.model.plan.stall
            && self.stall_resends_used < stall.resend_before_output
        {
            self.stall_resends_used = self.stall_resends_used.saturating_add(1);
            return Some(Duration::ZERO);
        }

        // 2. Typed retry policy (`X2`).
        if self.prepared_request.is_some()
            && let Some(retry) = &self.model.plan.retry
            && self.retries_used < retry.retries
            && retry.allows(error.failure_class())
        {
            let retry_idx = self.retries_used;
            self.retries_used = self.retries_used.saturating_add(1);
            let wait = retry.delay_for(error, retry_idx, self.model.clock.0.system_time());
            if let Some(deadline) = &self.deadline
                && now.saturating_add(wait) >= deadline.due
            {
                self.omitted_retry_delay = Some(wait);
                return None;
            }
            return Some(wait);
        }

        // 3. Fallback model (`T8`).
        if let Some(fallback) = &self.model.plan.fallback
            && let Some(next_model) = fallback.models.get(self.model_index)
            && fallback.matches(error)
            && self.can_fallback_to(next_model)
        {
            self.model_index = self.model_index.saturating_add(1);
            self.retries_used = 0;
            self.stall_resends_used = 0;
            return Some(Duration::ZERO);
        }

        None
    }
}

impl<W, T, Save, F> Reading<W::Op> for PlannedReading<W, T, Save>
where
    W: Wire,
    T: Transport<W>,
    Save: Fn(&<W::Op as Operation>::Fold) -> F + WasmCompatSend,
    F: FnOnce(&mut <W::Op as Operation>::Fold),
{
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        _clock: &Instant,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        if matches!(self.stage, Stage::Init)
            && let Some(total) = self.model.plan.effective_deadline()
        {
            self.deadline = Some(Timer::new(
                &self.model.clock,
                self.model.clock.now().saturating_add(total),
            ));
        }

        loop {
            if let Some(deadline) = &mut self.deadline
                && deadline.poll(cx, &self.model.clock).is_ready()
                && let Some(error) = self.expired()
            {
                return self.fail_all(self.model.clock.now(), error);
            }

            match &mut self.stage {
                Stage::Init => {
                    if let Some(pool) = &self.model.plan.permits {
                        self.stage = Stage::WaitingPermit(pool.acquire());
                        continue;
                    }
                }
                Stage::WaitingPermit(acquire) => {
                    self.permit = Some(ready!(Pin::new(acquire).poll(cx)));
                }
                Stage::Backoff(timer) => ready!(timer.poll(cx, &self.model.clock)),
                Stage::Racing {
                    primary,
                    hedge,
                    launch,
                    refusal,
                } => {
                    let mut primary = primary.take();
                    let mut hedge = hedge.take();
                    let mut launch = launch.take();
                    let mut refusal = refusal.take();
                    let mut race = self.poll_racer(cx, &mut primary, &mut hedge, &mut refusal);
                    if race.is_pending() {
                        if let Some(timer) = &mut launch
                            && timer.poll(cx, &self.model.clock).is_ready()
                        {
                            launch = None;
                            // A failed hedge launch does not displace a live primary.
                            hedge = self.build_attempt(self.model.clock.now()).ok();
                            if hedge.is_none()
                                && let Some(timeout) = self.expired()
                            {
                                self.stage = Stage::Racing {
                                    primary,
                                    hedge,
                                    launch,
                                    refusal,
                                };
                                return self.fail_all(self.model.clock.now(), timeout);
                            }
                        }
                        race = self.poll_racer(cx, &mut hedge, &mut primary, &mut refusal);
                    }
                    match race {
                        Poll::Pending => {
                            self.stage = Stage::Racing {
                                primary,
                                hedge,
                                launch,
                                refusal,
                            };
                            return Poll::Pending;
                        }
                        Poll::Ready(None) => continue,
                        Poll::Ready(Some(turn)) => return Poll::Ready(turn),
                    }
                }
                Stage::Committed(attempt) => {
                    let turn = ready!(attempt.poll_turn(cx));
                    return self.publish(turn);
                }
                Stage::Done => return Poll::Ready(Ok(ControlFlow::Break(()))),
            }
            let now = self.model.clock.now();
            if let Err(error) = self.start_racing(now) {
                return self.fail_all(now, error);
            }
        }
    }

    fn take(&mut self, usage: bool) -> Option<Taken<<W::Op as Operation>::Event>> {
        match &mut self.stage {
            Stage::Committed(attempt) => Reading::take(&mut attempt.session, usage),
            _ => self.placeholder_state.take_next(usage, || None),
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
        let now = self.model.clock.0.now();
        match &mut self.stage {
            Stage::Committed(attempt) => {
                attempt.finish_cancelled(now);
                Reading::abort(&mut attempt.session);
            }
            _ => {
                if let Stage::Racing { primary, hedge, .. } = &mut self.stage {
                    for attempt in primary.iter_mut().chain(hedge) {
                        attempt.finish_cancelled(now);
                    }
                }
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
                attempt.finish(now, Ok("ok"));
                attempt.session.into_machine().state
            }
            _ => placeholder_state,
        }
    }
}
