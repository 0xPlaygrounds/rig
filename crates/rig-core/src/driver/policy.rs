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

use super::dyn_model::{DynModel, ErasedModel};
use super::http_transport::MaxResponseBytes;
use super::{Exchange, LONGEST_TIMER, Model, Reply, Transport};
use crate::error::{FailureClass, ProviderError};
use crate::observer::{AttemptMeta, CallId};
use crate::session::{Clock as SessionClock, LinkSession};
use crate::streaming::{Item, Reading, Streamed, Taken};
use crate::telemetry::{ProviderRequestSpan, RequestTelemetry, ResponseTelemetry};
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend, WasmCompatSync};
use crate::wire::{
    Call, Decoder, Descriptor, Mode, Operation, State, Wire, document::Reassemble,
    reply::Disposition,
};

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
        let origin = self.origin;
        Box::pin(async move {
            while let Some(remaining) = at.checked_sub(origin.elapsed()).filter(|d| !d.is_zero()) {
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
        self.delay(error.retry_after(system_time), retry_index)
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
        self.delay(report.retry_after(system_time), retry_index)
    }

    fn delay(&self, hint: Option<Duration>, retry_index: u32) -> Duration {
        hint.unwrap_or_else(|| self.backoff.delay(retry_index))
            .min(LONGEST_TIMER)
    }

    /// Sleep for `duration` using the same bounded timer slicing as
    /// [`WallClock`] so large waits never overflow native `Instant` or fire
    /// early on WASM.
    pub async fn sleep_bounded(duration: Duration) {
        if duration.is_zero() {
            return;
        }
        WallClock::default().sleep_until(duration).await;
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
#[non_exhaustive]
pub struct StallPolicy {
    /// Maximum silence between frames before failing as [`ProviderError::Stalled`].
    pub idle: Duration,
    /// Number of times to resend the identical request if it stalls before
    /// emitting any output item. Default `0`.
    pub resend_before_output: u8,
    /// Maximum time the caller waits for the first item of a stream, or for
    /// the next, whatever else arrives, before the reply fails as
    /// [`ProviderError::Stalled`]. Default `None`. The first wait starts when
    /// the request is sent. Time the caller spends elsewhere does not count.
    ///
    /// What reaches the caller as no item does not end the wait: a heartbeat
    /// such as Claude's `ping`, which resets `idle`, and work that is told
    /// only once it is done, such as thinking that is not shown, a hosted
    /// tool's input or an image. An event Rig does not model does not end it
    /// either, though it is delivered and so rules out a resend. Claude can
    /// think for minutes at a high effort and send only pings, so set this
    /// only where a late answer is worth less than none.
    ///
    /// As `idle`, it bounds streams only, and a wait longer than about 24
    /// days is no bound. A stall is a [`FailureClass::Timeout`], which a
    /// [`Fallback`] switches models on only when its [`on`](Fallback::on) names it.
    pub output: Option<Duration>,
}

impl StallPolicy {
    /// Stall bound with `idle` timeout and `resend_before_output = 0`.
    #[must_use]
    pub const fn new(idle: Duration) -> Self {
        Self {
            idle,
            resend_before_output: 0,
            output: None,
        }
    }

    /// Also fail a reply whose next item takes longer than `wait`: see
    /// [`output`](Self::output).
    #[must_use]
    pub const fn with_output_within(mut self, wait: Duration) -> Self {
        self.output = Some(wait);
        self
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

/// Diagnostic context handed to [`Fallback::on_fallback`] immediately before
/// switching from a failed candidate to the next model.
#[derive(Debug)]
pub struct FallbackEvent<'a> {
    /// Provider descriptor name of the candidate that failed.
    pub from_provider: &'a str,
    /// Model id of the candidate that failed, if the wire names one.
    pub from_model: Option<&'a str>,
    /// Provider descriptor name of the fallback candidate being tried next.
    pub to_provider: &'a str,
    /// Model id of the fallback candidate being tried next, if the wire names one.
    pub to_model: Option<&'a str>,
    /// The pre-commit failure that triggered the switch.
    pub error: &'a ProviderError,
}

/// Fallback layer composing ordered [`DynModel`] candidates tried once each
/// when the primary fails on a matching failure class or HTTP status before
/// output is committed (before the first successful queued stream item or
/// terminal unary completion).
///
/// Each fallback candidate owns its own wire, endpoint URL encoding,
/// credentials, provider, catalog facts, and inner per-candidate layers
/// (`RetryPolicy`, `StallPolicy`, `Hedge`, `Limits`); outer `Deadline`,
/// `PermitPool`, and `Fallback` are governed by the outer [`RequestPlan`].
/// Works across completions, image and audio generation, embeddings,
/// transcription, reranking, and decisions.
pub struct Fallback<Op: Operation> {
    /// Ordered fallback models tried once each after the primary.
    pub models: Vec<DynModel<Op>>,
    /// Failure classes that trigger fallback.
    pub on: Vec<FailureClass>,
    /// Optional HTTP status codes (such as `404`) that also trigger fallback.
    pub on_status: Vec<u16>,
    /// Whether to adapt cloned requests to each fallback model's catalog
    /// capabilities via [`Operation::fit_for_fallback`]. Enabled by default.
    pub fit_options: bool,
    #[cfg(not(target_family = "wasm"))]
    on_fallback: Option<Arc<dyn Fn(&FallbackEvent<'_>) + Send + Sync>>,
    #[cfg(target_family = "wasm")]
    on_fallback: Option<Arc<dyn Fn(&FallbackEvent<'_>)>>,
}

impl<Op: Operation> Clone for Fallback<Op> {
    fn clone(&self) -> Self {
        Self {
            models: self.models.clone(),
            on: self.on.clone(),
            on_status: self.on_status.clone(),
            fit_options: self.fit_options,
            on_fallback: self.on_fallback.clone(),
        }
    }
}

impl<Op: Operation> fmt::Debug for Fallback<Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fallback")
            .field("models", &self.models)
            .field("on", &self.on)
            .field("on_status", &self.on_status)
            .field("fit_options", &self.fit_options)
            .field("on_fallback", &self.on_fallback.is_some())
            .finish()
    }
}

impl<Op: Operation> PartialEq for Fallback<Op> {
    fn eq(&self, other: &Self) -> bool {
        self.models == other.models
            && self.on == other.on
            && self.on_status == other.on_status
            && self.fit_options == other.fit_options
    }
}

impl<Op: Operation> Fallback<Op> {
    /// Fall back to `models` in order on unavailable-model, transport,
    /// overload, and rate-limit failures.
    #[must_use]
    pub fn to(models: impl IntoIterator<Item = impl Into<DynModel<Op>>>) -> Self {
        Self {
            models: models.into_iter().map(Into::into).collect(),
            on: vec![
                FailureClass::ModelUnavailable,
                FailureClass::Transport,
                FailureClass::Overloaded,
                FailureClass::RateLimited,
            ],
            on_status: Vec::new(),
            fit_options: true,
            on_fallback: None,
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

    /// Whether to adapt cloned requests to each fallback model's catalog
    /// capabilities via [`Operation::fit_for_fallback`]. Enabled by default.
    #[must_use]
    pub fn fit_options(mut self, fit: bool) -> Self {
        self.fit_options = fit;
        self
    }

    /// Register a callback invoked whenever fallback switches from a failed
    /// candidate to the next model (for example to log a `warn!`).
    #[must_use]
    pub fn on_fallback(
        mut self,
        hook: impl Fn(&FallbackEvent<'_>) + WasmCompatSend + WasmCompatSync + 'static,
    ) -> Self {
        self.on_fallback = Some(Arc::new(hook));
        self
    }

    /// Whether the error's failure class or HTTP status matches this policy.
    /// A match alone does not authorize replay. The driver also requires
    /// uncommitted output and a cloneable request.
    #[must_use]
    pub fn matches(&self, error: &ProviderError) -> bool {
        self.on.contains(&error.failure_class())
            || error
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

/// Canonical product of all request layers attached to a [`DynModel`].
pub struct RequestPlan<Op: Operation> {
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
    pub fallback: Option<Fallback<Op>>,
    /// Response byte limits.
    pub limits: Limits,
}

impl<Op: Operation> Default for RequestPlan<Op> {
    fn default() -> Self {
        Self {
            permits: None,
            deadline: None,
            retry: None,
            stall: None,
            hedge: None,
            fallback: None,
            limits: Limits::default(),
        }
    }
}

impl<Op: Operation> Clone for RequestPlan<Op> {
    fn clone(&self) -> Self {
        Self {
            permits: self.permits.clone(),
            deadline: self.deadline,
            retry: self.retry.clone(),
            stall: self.stall,
            hedge: self.hedge,
            fallback: self.fallback.clone(),
            limits: self.limits,
        }
    }
}

impl<Op: Operation> fmt::Debug for RequestPlan<Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestPlan")
            .field("permits", &self.permits)
            .field("deadline", &self.deadline)
            .field("retry", &self.retry)
            .field("stall", &self.stall)
            .field("hedge", &self.hedge)
            .field("fallback", &self.fallback)
            .field("limits", &self.limits)
            .finish()
    }
}

impl<Op: Operation> PartialEq for RequestPlan<Op> {
    fn eq(&self, other: &Self) -> bool {
        self.permits == other.permits
            && self.deadline == other.deadline
            && self.retry == other.retry
            && self.stall == other.stall
            && self.hedge == other.hedge
            && self.fallback == other.fallback
            && self.limits == other.limits
    }
}

impl<Op: Operation> RequestPlan<Op> {
    fn effective_deadline(&self) -> Option<Duration> {
        self.deadline
            .into_iter()
            .chain(self.hedge.and_then(|h| h.total))
            .min()
    }
}

/// A request policy layer composable onto any [`Model`](super::Model) or
/// [`DynModel`] via `layer`.
pub trait RequestLayer<Op: Operation> {
    /// Apply this layer to `plan`.
    fn apply(self, plan: &mut RequestPlan<Op>);
}

macro_rules! request_layers {
    ($($ty:ty => |$layer:ident, $plan:ident| $body:expr),* $(,)?) => {
        $(
            impl<Op: Operation> RequestLayer<Op> for $ty {
                fn apply($layer, $plan: &mut RequestPlan<Op>) {
                    $body
                }
            }
        )*
    };
}

request_layers! {
    PermitPool => |self, plan| plan.permits = Some(self),
    Deadline => |self, plan| plan.deadline = plan.deadline.into_iter().chain([self.total]).min(),
    RetryPolicy => |self, plan| plan.retry = Some(self),
    StallPolicy => |self, plan| plan.stall = Some(self),
    Hedge => |self, plan| plan.hedge = Some(self),
    Fallback<Op> => |self, plan| plan.fallback = Some(self),
    Limits => |self, plan| {
        plan.limits.max_response_bytes = plan
            .limits
            .max_response_bytes
            .into_iter()
            .chain(self.max_response_bytes)
            .min();
    },
}

pub(super) struct AttemptSpanGuard {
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

struct StartAttempt<Op: Operation>(
    #[cfg(not(target_family = "wasm"))]
    Box<dyn FnOnce(StartContext) -> Result<ActiveAttempt<Op>, ProviderError> + Send>,
    #[cfg(target_family = "wasm")]
    Box<dyn FnOnce(StartContext) -> Result<ActiveAttempt<Op>, ProviderError>>,
);

struct StartContext {
    exchange: Exchange,
    now: Duration,
    idle: Option<Duration>,
    output: Option<Duration>,
    deadline: Option<(Duration, Duration)>,
    telemetry: ProviderRequestSpan,
    clock: SharedClock,
}

pub(super) struct PreparedCall<Op: Operation> {
    attempt: StartAttempt<Op>,
    prepared_request: Option<Op::Request>,
    request_telemetry: RequestTelemetry,
    span: tracing::Span,
    placeholder: Option<Op::Fold>,
}

trait Session<Op: Operation>: WasmCompatSend {
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        clock: &SharedClock,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>>;
    fn parts_mut(
        &mut self,
    ) -> (
        &mut State<Op>,
        &mut VecDeque<Result<crate::streaming::Item<Op::Event>, ProviderError>>,
    );
    fn state(&self) -> &State<Op>;
    fn into_state(self: Box<Self>) -> State<Op>;
}

impl<Op, F, D, R> Session<Op> for LinkSession<Reply<Op, F, D, R>>
where
    Op: Operation,
    F: WasmCompatSend + 'static,
    D: Decoder<Op, F> + WasmCompatSend + 'static,
    R: Reassemble<D::Event> + WasmCompatSend + 'static,
{
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        clock: &SharedClock,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        LinkSession::poll_turn(self, cx, clock)
    }

    fn parts_mut(
        &mut self,
    ) -> (
        &mut State<Op>,
        &mut VecDeque<Result<crate::streaming::Item<Op::Event>, ProviderError>>,
    ) {
        (&mut self.machine.state, &mut self.tx.events)
    }

    fn state(&self) -> &State<Op> {
        &self.machine.state
    }

    fn into_state(self: Box<Self>) -> State<Op> {
        self.into_machine().state
    }
}

fn start_encoded<W: Wire, T: Transport<W>>(
    wire: W,
    transport: T,
    payload: W::Payload,
    fold: <W::Op as Operation>::Fold,
    mut ctx: StartContext,
) -> Result<ActiveAttempt<W::Op>, ProviderError> {
    let unary = ctx.exchange.mode == Mode::Unary;
    let provisional = ctx.idle.or(ctx.output).map(|_| Arc::default());
    ctx.exchange.provisional = provisional.clone();
    let opening = {
        let _entered = ctx.telemetry.span().enter();
        // Even entering the span can run synchronous subscriber code.
        if let Some((due, total)) = ctx.deadline
            && ctx.clock.0.now() >= due
        {
            return Err(ProviderError::TimedOut(total));
        }
        transport.send(payload, ctx.exchange)
    };
    let mut reply = Reply::<W::Op, W::Frame, W::Decoder, W::Reassembler>::with_state(
        State::new(fold),
        None,
        None,
        ctx.now,
    );
    reply.make = Some(Box::new(move |whole| {
        ((!whole).then(|| wire.reassembler()), Some(wire.decoder()))
    }));
    reply.provisional = provisional;
    (reply.idle, reply.output) = (ctx.idle, ctx.output);
    reply.http = unary.then(Default::default);
    Ok(ActiveAttempt {
        session: Box::new(LinkSession::new(reply, opening)),
        guard: AttemptSpanGuard {
            telemetry: ctx.telemetry,
            started_at: ctx.now,
            clock: ctx.clock,
        },
        away_since: None,
    })
}

pub(super) struct ActiveAttempt<Op: Operation> {
    session: Box<dyn Session<Op>>,
    guard: AttemptSpanGuard,
    /// When the caller was handed something, until it asks for more.
    away_since: Option<Duration>,
}

impl<Op: Operation> ActiveAttempt<Op> {
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        if let Some(left) = self.away_since.take() {
            let away = self.guard.clock.now().saturating_sub(left);
            self.session.parts_mut().0.waiting_since += away;
        }
        let poll = {
            let _entered = self.guard.telemetry.span().enter();
            self.session.poll_turn(cx, &self.guard.clock)
        };
        let (state, events) = self.session.parts_mut();
        if state.status.is_some() || !events.is_empty() {
            self.guard.telemetry.record_first_byte(
                state.status,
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
            let (state, items) = self.session.parts_mut();
            if mode == Mode::Unary {
                // Unary events are private to this fold, not published output.
                state.drain(items, None)?;
            }
            if !items.is_empty() || !matches!(turn, Ok(ControlFlow::Continue(()))) {
                return Poll::Ready(turn);
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }

    fn take(&mut self, how: Disposition) -> Option<Taken<Op::Event>> {
        let (state, items) = self.session.parts_mut();
        let mut output = false;
        let taken = state.take_next(how, || {
            let item = items.pop_front();
            output = matches!(item, Some(Ok(Item::Event(_))));
            item
        })?;
        let now = self.guard.clock.now();
        if output {
            (state.waiting_since, self.away_since) = (now, Some(now));
        }
        self.away_since.get_or_insert(now);
        Some(taken)
    }

    fn finish(&mut self, now: Duration, outcome: Result<&str, &ProviderError>) {
        let state = self.session.state();
        self.guard
            .finish(now, state.status, &Op::response_telemetry(state), outcome);
    }

    fn finish_stream_turn(&mut self, turn: &Result<ControlFlow<()>, ProviderError>) -> bool {
        let (state, events) = self.session.parts_mut();
        let truncated = ProviderError::Truncated;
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
            self.guard.clock.now(),
            state.status,
            &Op::response_telemetry(state),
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
    fn after(clock: &SharedClock, now: Duration, delay: Duration) -> Self {
        let due = now.saturating_add(delay);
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

enum Stage<Op: Operation> {
    Init,
    WaitingPermit(AcquirePermit),
    Racing {
        slots: [Option<ActiveAttempt<Op>>; 2],
        launch: Option<Timer>,
        // The stream stamps errors with the selected attempt's request ID.
        refusal: Option<Box<(ProviderError, State<Op>)>>,
    },
    Backoff(Timer),
    Committed(ActiveAttempt<Op>),
    Done,
}

enum Decision<Op: Operation> {
    Replay {
        now: Duration,
        wait: Duration,
    },
    Publish(
        Option<ActiveAttempt<Op>>,
        Result<ControlFlow<()>, ProviderError>,
    ),
}

/// Unified [`Reading`] executing a [`RequestPlan`] with canonical nesting:
/// `Deadline ⊃ Permits ⊃ Fallback ⊃ Retry / StallResend ⊃ Hedge ⊃ Attempt`.
struct PlannedReading<Op: Operation> {
    dispatch: Dispatch<Op>,
    stage: Stage<Op>,
    permit: Option<Permit>,
    output: State<Op>,
}

/// The inputs and budgets shared by all attempts. No live links or published state.
struct Dispatch<Op: Operation> {
    primary: Arc<dyn ErasedModel<Op>>,
    plan: RequestPlan<Op>,
    clock: SharedClock,
    exchange: Exchange,
    call_span: tracing::Span,
    next: AttemptMeta,
    first: Option<StartAttempt<Op>>,
    raw_request: Option<Op::Request>,
    prepared_request: Option<Op::Request>,
    request_telemetry: RequestTelemetry,
    /// `0` = primary leaf; `1..=fallback.models.len()` = fallback candidate index + 1.
    model_index: usize,
    retries_used: u32,
    omitted_retry_delay: Option<Duration>,
    stall_resends_used: u8,
    deadline: Option<Timer>,
}

impl<W: Wire, T: Transport<W>> ErasedModel<W::Op> for Model<W, T> {
    fn describe(&self) -> Descriptor<'_> {
        self.wire.describe()
    }

    fn idle_timeout(&self) -> Option<Duration> {
        self.idle_timeout
    }

    fn request_fit(
        &self,
        request: &<W::Op as Operation>::Request,
        projection: crate::serve::Projection,
    ) -> crate::serve::RequestFit {
        self.wire.request_fit(request, projection)
    }

    fn prepare_attempt(
        &self,
        request: <W::Op as Operation>::Request,
        mode: Mode,
        call_span: Option<tracing::Span>,
        needs_prepare: bool,
        keep_prepared: bool,
    ) -> Result<PreparedCall<W::Op>, ProviderError> {
        let describe = self.descriptor(&self.wire);
        let request = if needs_prepare {
            W::Op::prepare(request, &describe)?
        } else {
            request
        };
        let request_telemetry = W::Op::request_telemetry(&request);
        let prepared_request = keep_prepared
            .then(|| W::Op::clone_request(&request))
            .flatten();
        let initial = call_span.is_none();
        let mut call = match call_span {
            Some(span) => Call::with_span(&describe, mode, span),
            None => Call::new(&describe, mode),
        };
        let fold = W::Op::fold(&request, &mut call);
        let span = call.span;
        // The caller needs pristine state while attempts race and after a unary
        // attempt consumes its own fold to produce the response.
        let placeholder = initial.then(|| {
            let mut placeholder_call = Call::with_span(&describe, mode, span.clone());
            W::Op::fold(&request, &mut placeholder_call)
        });
        let payload = self.wire.encode(request, mode)?;
        let (wire, transport) = (self.wire.clone(), self.transport.clone());
        Ok(PreparedCall {
            attempt: StartAttempt(Box::new(move |ctx| {
                start_encoded(wire, transport, payload, fold, ctx)
            })),
            prepared_request,
            request_telemetry,
            span,
            placeholder,
        })
    }
}

/// Prepare and encode the first attempt now. Sending waits for the first poll.
pub(super) fn open_planned<Op: Operation>(
    primary: Arc<dyn ErasedModel<Op>>,
    plan: &RequestPlan<Op>,
    clock: &SharedClock,
    request: Op::Request,
    exchange: Exchange,
) -> Result<Streamed<Op>, ProviderError> {
    let has_fallback = plan.fallback.as_ref().is_some_and(|f| !f.models.is_empty());
    let raw_request = has_fallback.then(|| Op::clone_request(&request)).flatten();
    let mut plan = plan.clone();
    plan.deadline = plan.effective_deadline();
    let next = exchange
        .extensions
        .get::<AttemptMeta>()
        .copied()
        .unwrap_or_else(|| AttemptMeta {
            call: CallId::next(),
            attempt: 1,
        });
    let mut dispatch = Dispatch {
        primary,
        plan,
        clock: clock.clone(),
        exchange,
        call_span: tracing::Span::none(),
        next,
        first: None,
        raw_request,
        prepared_request: None,
        request_telemetry: RequestTelemetry::default(),
        model_index: 0,
        retries_used: 0,
        omitted_retry_delay: None,
        stall_resends_used: 0,
        deadline: None,
    };
    let call = dispatch.prepare_candidate(Some(request))?;
    let span = call.span;
    dispatch.call_span = span.clone();
    dispatch.first = Some(call.attempt);
    dispatch.prepared_request = call.prepared_request;
    dispatch.request_telemetry = call.request_telemetry;
    let output = State::new(
        call.placeholder
            .ok_or_else(|| ProviderError::request("missing initial reply fold"))?,
    );
    let provider = dispatch.active().0.describe().name.to_owned();
    let reading = Box::new(PlannedReading {
        dispatch,
        stage: Stage::Init,
        permit: None,
        output,
    });
    let mut stream = Streamed::new(reading, span, provider);
    if has_fallback {
        stream.await_origin();
    }
    Ok(stream)
}

impl<Op: Operation> Dispatch<Op> {
    fn active(&self) -> (&dyn ErasedModel<Op>, Option<&RequestPlan<Op>>) {
        match self
            .model_index
            .checked_sub(1)
            .and_then(|idx| self.plan.fallback.as_ref()?.models.get(idx))
        {
            Some(cand) => (cand.inner.as_ref(), Some(&cand.plan)),
            None => (self.primary.as_ref(), None),
        }
    }

    fn pick<'a, T>(&'a self, f: impl Fn(&'a RequestPlan<Op>) -> Option<T>) -> Option<T> {
        self.active().1.and_then(&f).or_else(|| f(&self.plan))
    }

    fn repeats_active(&self) -> bool {
        self.pick(|p| p.retry.as_ref())
            .is_some_and(|r| r.retries > 0)
            || self.pick(|p| p.hedge).is_some()
            || self
                .pick(|p| p.stall)
                .is_some_and(|s| s.resend_before_output > 0)
    }

    fn deadline_pair(&self) -> Option<(Duration, Duration)> {
        Some((self.deadline.as_ref()?.due, self.plan.deadline?))
    }

    fn expired(&self) -> Option<ProviderError> {
        let (due, total) = self.deadline_pair()?;
        (self.clock.0.now() >= due).then_some(ProviderError::TimedOut(total))
    }

    fn advance_fallback(&mut self, error: &ProviderError) -> bool {
        let Some(fallback) = self.plan.fallback.as_ref() else {
            return false;
        };
        let Some(next) = fallback.models.get(self.model_index) else {
            return false;
        };
        if !fallback.matches(error) || self.raw_request.is_none() {
            return false;
        }
        let from = self.active().0.describe();
        if let Some(hook) = &fallback.on_fallback {
            hook(&FallbackEvent {
                from_provider: from.name,
                from_model: from.model,
                to_provider: next.name(),
                to_model: next.id(),
                error,
            });
        }
        self.model_index += 1;
        self.prepared_request = None;
        self.retries_used = 0;
        self.stall_resends_used = 0;
        self.omitted_retry_delay = None;
        true
    }

    /// Prepare the active candidate, stepping through matching fallbacks on
    /// synchronous prepare/encode errors.
    fn prepare_candidate(
        &mut self,
        mut initial: Option<Op::Request>,
    ) -> Result<PreparedCall<Op>, ProviderError> {
        let is_open = initial.is_some();
        let mode = self.exchange.mode;
        loop {
            let repeats = self.repeats_active();
            let (request, leaf) = if let Some(req) = initial.take() {
                (req, self.primary.as_ref())
            } else {
                let leaf = self.active().0;
                let mut req = self
                    .raw_request
                    .as_ref()
                    .and_then(Op::clone_request)
                    .ok_or_else(|| {
                        ProviderError::request("request cannot be cloned for fallback")
                    })?;
                if self.plan.fallback.as_ref().is_some_and(|f| f.fit_options) {
                    Op::fit_for_fallback(&mut req, leaf.describe().spec());
                }
                (req, leaf)
            };
            let span = (!is_open).then(|| self.call_span.clone());
            match leaf.prepare_attempt(request, mode, span, true, repeats) {
                Ok(call) => return Ok(call),
                Err(err) if self.advance_fallback(&err) => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn build_attempt(&mut self, now: Duration) -> Result<ActiveAttempt<Op>, ProviderError> {
        let start = if let Some(first) = self.first.take() {
            first
        } else if let Some(source) = self.prepared_request.as_ref() {
            let request = Op::clone_request(source).ok_or_else(|| {
                ProviderError::request("request cannot be cloned for retry or hedge")
            })?;
            self.active()
                .0
                .prepare_attempt(
                    request,
                    self.exchange.mode,
                    Some(self.call_span.clone()),
                    false,
                    false,
                )?
                .attempt
        } else {
            let call = self.prepare_candidate(None)?;
            self.prepared_request = call.prepared_request;
            self.request_telemetry = call.request_telemetry;
            call.attempt
        };

        let (leaf, cand_plan) = self.active();
        let describe = leaf.describe();
        let stall = self.pick(|p| p.stall);
        let streamed =
            |wait: &Duration| self.exchange.mode == Mode::Streaming && *wait <= LONGEST_TIMER;
        let idle = stall
            .map(|stall| stall.idle)
            .or_else(|| leaf.idle_timeout())
            .filter(streamed);
        let output = stall.and_then(|stall| stall.output).filter(streamed);
        let max_bytes = self
            .plan
            .limits
            .max_response_bytes
            .into_iter()
            .chain(cand_plan.and_then(|p| p.limits.max_response_bytes))
            .min();

        let mut exchange = self.exchange.clone();
        exchange.extensions.insert(self.next);
        if let Some(limit) = max_bytes {
            exchange.extensions.insert(MaxResponseBytes(limit));
        }
        if let Some(timeout) = self.expired() {
            return Err(timeout);
        }
        let telemetry = ProviderRequestSpan::open(
            describe.name,
            describe.model.unwrap_or_default(),
            &self.request_telemetry,
        );
        let active = (start.0)(StartContext {
            exchange,
            now,
            idle,
            output,
            deadline: self.deadline_pair(),
            telemetry,
            clock: self.clock.clone(),
        })?;
        active
            .guard
            .telemetry
            .span()
            .record("attempt", self.next.attempt);
        self.next.attempt = self.next.attempt.saturating_add(1);
        Ok(active)
    }

    // None retires this attempt in favor of its sibling.
    fn resolve(
        &mut self,
        mut attempt: ActiveAttempt<Op>,
        turn: Result<ControlFlow<()>, ProviderError>,
        sibling: Option<&mut ActiveAttempt<Op>>,
        refusal: &mut Option<Box<(ProviderError, State<Op>)>>,
        output: &mut State<Op>,
    ) -> Option<Decision<Op>> {
        let now = self.clock.now();
        let (_, items) = attempt.session.parts_mut();
        let visible = items.front().is_some_and(Result::is_ok);
        let turn = if visible {
            turn
        } else {
            items.pop_front().transpose().and(turn)
        };
        let racing = sibling.is_some();
        let winner = match turn {
            Err(error) if !visible => {
                attempt.finish(now, Err(&error));
                let state = attempt.session.into_state();
                if racing {
                    if error
                        .provider_response_status()
                        .is_some_and(|s| !s.is_success())
                    {
                        *refusal = Some(Box::new((error, state)));
                    }
                    return None;
                }
                let (error, state) = match (error, refusal.take()) {
                    (ProviderError::Stalled(_), Some(saved)) => *saved,
                    (error, _) => (error, state),
                };
                return self.reject(error, false, || *output = state);
            }
            Ok(_) if self.exchange.mode == Mode::Unary => {
                let ActiveAttempt {
                    session, mut guard, ..
                } = attempt;
                let mut state = session.into_state();
                let response = Op::response_telemetry(&state);
                let status = state.status;
                let route = std::mem::take(&mut state.route);
                let request_id = state.request_id.clone();
                let publish = |response| {
                    output.status = status;
                    output.route = route;
                    output.request_id = request_id;
                    output.response = response;
                };
                let result = state.conclude(self.active().0.describe().name, Ok(()));
                guard.finish(
                    self.clock.now(),
                    status,
                    &response,
                    result.as_ref().map(|_| "ok"),
                );
                match result {
                    Ok(response) => publish(Some(response)),
                    Err(error) => return self.reject(error, racing, || publish(None)),
                }
                None
            }
            _ => Some(attempt),
        };
        if let Some(loser) = sibling {
            loser.finish(now, Ok(FailureClass::Cancelled.as_str()));
        }
        Some(Decision::Publish(winner, turn))
    }

    fn launch(&mut self, now: Duration, wait: Duration) -> Result<Stage<Op>, ProviderError> {
        if !wait.is_zero() {
            return Ok(Stage::Backoff(Timer::after(&self.clock, now, wait)));
        }
        let primary = self.build_attempt(now)?;
        let launch = self
            .pick(|p| p.hedge)
            .filter(|_| self.prepared_request.is_some())
            .map(|hedge| Timer::after(&self.clock, now, hedge.after));
        Ok(Stage::Racing {
            slots: [Some(primary), None],
            launch,
            refusal: None,
        })
    }

    // Publish the failure's evidence only once its sibling and replay are ruled out.
    fn reject(
        &mut self,
        error: ProviderError,
        racing: bool,
        publish: impl FnOnce(),
    ) -> Option<Decision<Op>> {
        if racing {
            return None;
        }
        Some(self.replay(&error).unwrap_or_else(|| {
            publish();
            Decision::Publish(None, Err(error))
        }))
    }

    /// Select a replay and its delay, or return `None` to surface the original failure.
    fn replay(&mut self, error: &ProviderError) -> Option<Decision<Op>> {
        let now = self.clock.now();
        let replay = |wait| Some(Decision::Replay { now, wait });
        if self.prepared_request.is_some() {
            if matches!(error, ProviderError::Stalled(_))
                && let Some(stall) = self.pick(|p| p.stall)
                && self.stall_resends_used < stall.resend_before_output
            {
                self.stall_resends_used += 1;
                return replay(Duration::ZERO);
            }
            if let Some(retry) = self.pick(|p| p.retry.as_ref())
                && self.retries_used < retry.retries
                && retry.allows(error.failure_class())
            {
                let wait = retry.delay_for(error, self.retries_used, self.clock.0.system_time());
                self.retries_used += 1;
                if self
                    .deadline
                    .as_ref()
                    .is_some_and(|deadline| now.saturating_add(wait) >= deadline.due)
                {
                    self.omitted_retry_delay = Some(wait);
                } else {
                    return replay(wait);
                }
            }
        }

        if self
            .plan
            .fallback
            .as_ref()
            .is_some_and(|f| f.matches(error) && self.model_index < f.models.len())
            && self.raw_request.is_some()
        {
            if let Some(timeout) = self.expired() {
                return Some(Decision::Publish(None, Err(timeout)));
            }
            if self.advance_fallback(error) {
                return replay(Duration::ZERO);
            }
        }
        None
    }
}

impl<Op: Operation> PlannedReading<Op> {
    // Discard the links before returning capacity. Only committed state survives.
    fn stop(&mut self, outcome: Result<&str, &ProviderError>) {
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Racing { slots, .. } => {
                let now = self.dispatch.clock.now();
                for mut attempt in slots.into_iter().flatten() {
                    attempt.finish(now, outcome);
                }
            }
            Stage::Committed(mut attempt) => {
                attempt.finish(self.dispatch.clock.now(), outcome);
                self.output = attempt.session.into_state();
            }
            _ => {}
        }
        self.permit = None;
    }

    fn advance(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let call = &mut self.dispatch;
        if matches!(self.stage, Stage::Init) {
            call.deadline = call
                .plan
                .deadline
                .map(|total| Timer::after(&call.clock, call.clock.now(), total));
            if let Some(pool) = &call.plan.permits {
                self.stage = Stage::WaitingPermit(pool.acquire());
            }
        }
        'drive: loop {
            if let Some(deadline) = &mut call.deadline
                && deadline.poll(cx, &call.clock).is_ready()
                && let Some(total) = call.plan.deadline
            {
                let error = ProviderError::TimedOut(total);
                self.stop(Err(&error));
                return Poll::Ready(Err(error));
            }
            match &mut self.stage {
                Stage::Init => {}
                Stage::WaitingPermit(acquire) => {
                    self.permit = Some(ready!(Pin::new(acquire).poll(cx)))
                }
                Stage::Backoff(timer) => ready!(timer.poll(cx, &call.clock)),
                Stage::Committed(attempt) => return attempt.poll_turn(cx),
                Stage::Done => return Poll::Ready(Ok(ControlFlow::Break(()))),
                Stage::Racing {
                    slots,
                    launch,
                    refusal,
                } => {
                    // A hedge cannot rescue a primary that failed before launch.
                    let [first, second] = slots;
                    for backup in [false, true] {
                        if backup
                            && let Some(timer) = launch.as_mut()
                            && timer.poll(cx, &call.clock).is_ready()
                        {
                            *launch = None;
                            *second = call.build_attempt(call.clock.now()).ok();
                            if second.is_none()
                                && let Some(timeout) = call.expired()
                            {
                                return Poll::Ready(Err(timeout));
                            }
                        }
                        let (slot, other) = if backup {
                            (&mut *second, &mut *first)
                        } else {
                            (&mut *first, &mut *second)
                        };
                        let Some(candidate) = slot.as_mut() else {
                            continue;
                        };
                        let Poll::Ready(turn) = candidate.poll_candidate(cx, call.exchange.mode)
                        else {
                            continue;
                        };
                        let Some(attempt) = slot.take() else {
                            continue;
                        };
                        let sibling = other.as_mut();
                        match call.resolve(attempt, turn, sibling, refusal, &mut self.output) {
                            None => continue,
                            Some(Decision::Replay { now, wait }) => {
                                self.stage = call.launch(now, wait)?;
                                continue 'drive;
                            }
                            Some(Decision::Publish(winner, turn)) => {
                                self.stage = winner.map_or(Stage::Done, Stage::Committed);
                                return Poll::Ready(turn);
                            }
                        }
                    }
                    return Poll::Pending;
                }
            }
            self.stage = call.launch(call.clock.now(), Duration::ZERO)?;
        }
    }
}

impl<Op: Operation> Reading<Op> for PlannedReading<Op> {
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let turn = ready!(self.advance(cx));
        if let Stage::Committed(attempt) = &mut self.stage {
            if !attempt.finish_stream_turn(&turn) {
                return Poll::Ready(turn);
            }
        } else if let Err(error) = &turn
            && !matches!(self.stage, Stage::Done)
        {
            self.stop(Err(error));
        }
        self.permit = None;
        Poll::Ready(turn)
    }

    fn take(&mut self, how: Disposition) -> Option<Taken<Op::Event>> {
        match &mut self.stage {
            Stage::Committed(attempt) => attempt.take(how),
            _ => self.output.take_next(how, || None),
        }
    }

    fn state(&self) -> &State<Op> {
        match &self.stage {
            Stage::Committed(attempt) => attempt.session.state(),
            _ => &self.output,
        }
    }

    fn provider(&self) -> Option<&str> {
        Some(self.dispatch.active().0.describe().name)
    }

    fn abort(&mut self) {
        if !matches!(self.stage, Stage::Done) {
            self.stop(Ok(FailureClass::Cancelled.as_str()));
        }
    }

    fn into_state(self: Box<Self>) -> (State<Op>, Option<Duration>) {
        // The drain has already detached any committed session in `abort`.
        (self.output, self.dispatch.omitted_retry_delay)
    }
}
