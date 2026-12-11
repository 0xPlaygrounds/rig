//! Scoped, header-free transport observation for HTTP and WebSocket clients.
//!
//! Wrap any [`HttpClientExt`] or [`WebSocketClientExt`] in [`Observed`] and
//! bind an [`Observer`] to an async call with [`observing`]. Observations
//! carry request bodies, status codes, response chunks (including raw error
//! response bodies), completion, and interruption, never headers, URIs, or
//! credentials.
//!
//! ```
//! use std::sync::Arc;
//! use rig_http::observer::{Observation, Observer, observing};
//!
//! struct Noop;
//! impl Observer for Noop {
//!     fn observe(&self, _event: Observation<'_>) {}
//! }
//!
//! # let _ = observing(Arc::new(Noop), async { 42 });
//! ```

use std::cell::RefCell;
use std::fmt;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};

use futures::{Sink, Stream};
use http::{Request, Response};

use crate::http_client::{BoxedStream, Error, HttpClientExt, NoBody, RequestBody, Result};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::ws_client::{ConnectOptions, Frame, FrameSink, WebSocket, WebSocketClientExt};

/// Unique identifier for one logical provider call across retries, hedges, and
/// fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CallId(NonZeroU64);

static NEXT_CALL_ID: AtomicU64 = AtomicU64::new(1);

impl CallId {
    /// Wrap a non-zero call identifier.
    #[must_use]
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Mint the next monotonic call identifier.
    #[must_use]
    pub fn next() -> Self {
        let raw = NEXT_CALL_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .unwrap_or(u64::MAX);
        let non_zero = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MAX);
        Self(non_zero)
    }

    /// Underlying non-zero sequence number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for CallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Logical call identity and 1-based attempt ordinal attached to a request's
/// [`http::Extensions`] by a request policy layer (retries, hedges, fallbacks).
///
/// When absent from a request's extensions, [`Observed`] mints a fresh
/// [`CallId`] with `attempt: 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttemptMeta {
    /// Logical call shared by all retries and hedges of one request.
    pub call: CallId,
    /// 1-based physical attempt ordinal within `call`.
    pub attempt: u32,
}

/// One transport-level observation emitted by [`Observed`].
///
/// Never carries request or response headers, URIs, query strings, or
/// credentials.
#[derive(Debug)]
pub enum Observation<'a> {
    /// Outbound request body (or outbound WebSocket frame payload).
    Request {
        /// Logical call id.
        call: CallId,
        /// 1-based physical attempt ordinal.
        attempt: u32,
        /// Raw body bytes (`&[]` for bodyless requests or multipart forms).
        body: &'a [u8],
    },
    /// HTTP status code of the response or WebSocket handshake.
    Status {
        /// Logical call id.
        call: CallId,
        /// 1-based physical attempt ordinal.
        attempt: u32,
        /// Numeric HTTP status code.
        status: u16,
    },
    /// One chunk of response body bytes (or inbound WebSocket frame payload).
    Chunk {
        /// Logical call id.
        call: CallId,
        /// 1-based physical attempt ordinal.
        attempt: u32,
        /// Chunk bytes as delivered by the transport.
        bytes: &'a [u8],
    },
    /// The response body or WebSocket stream ended cleanly.
    Completed {
        /// Logical call id.
        call: CallId,
        /// 1-based physical attempt ordinal.
        attempt: u32,
    },
    /// The request failed or its response stream was dropped before completion.
    Interrupted {
        /// Logical call id.
        call: CallId,
        /// 1-based physical attempt ordinal.
        attempt: u32,
    },
}

/// Sink receiving [`Observation`]s for requests executed inside [`observing`].
pub trait Observer: WasmCompatSend + WasmCompatSync + 'static {
    /// Record one observation.
    fn observe(&self, event: Observation<'_>);
}

thread_local! {
    static CURRENT_OBSERVER: RefCell<Option<Arc<dyn Observer>>> = const { RefCell::new(None) };
}

/// Return the [`Observer`] bound to the current poll frame, if any.
#[must_use]
pub fn current_observer() -> Option<Arc<dyn Observer>> {
    CURRENT_OBSERVER.with(|slot| slot.borrow().clone())
}

struct ScopeReset {
    previous: Option<Arc<dyn Observer>>,
}

impl Drop for ScopeReset {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CURRENT_OBSERVER.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

/// Future returned by [`observing`], binding an [`Observer`] to every poll of
/// its inner future on any executor (native or WASM).
pub struct Observing<F> {
    observer: Arc<dyn Observer>,
    future: F,
}

impl<F: Future> Future for Observing<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `observer` is never pinned; `future` is structurally pinned.
        let (observer, future) = unsafe {
            let this = self.get_unchecked_mut();
            (
                Arc::clone(&this.observer),
                Pin::new_unchecked(&mut this.future),
            )
        };
        let previous = CURRENT_OBSERVER.with(|slot| slot.borrow_mut().replace(observer));
        let _reset = ScopeReset { previous };
        future.poll(cx)
    }
}

/// Run `call` with `observer` bound to its poll scope.
///
/// Requests sent through an [`Observed`] transport while `call` is polled
/// report to `observer`. Spawned tasks start without an observer and must
/// install their own `observing` scope if desired. Nested `observing` calls
/// temporarily replace the outer observer for the inner future.
pub fn observing<F: Future>(observer: Arc<dyn Observer>, call: F) -> Observing<F> {
    Observing {
        observer,
        future: call,
    }
}

/// Transport wrapper that reports HTTP and WebSocket exchanges to the active
/// [`observing`] scope, emitting nothing when no scope is active.
#[derive(Clone)]
pub struct Observed<T> {
    inner: T,
}

impl<T> Observed<T> {
    /// Wrap `inner` in an observed transport.
    #[must_use]
    pub fn new(inner: T) -> Self {
        Self { inner }
    }

    /// Borrow the wrapped transport.
    #[must_use]
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// Unwrap and return the inner transport.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T> fmt::Debug for Observed<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Observed")
    }
}

struct ObservationGuard {
    observer: Arc<dyn Observer>,
    call: CallId,
    attempt: u32,
    finished: bool,
}

impl ObservationGuard {
    fn new(observer: Arc<dyn Observer>, call: CallId, attempt: u32) -> Self {
        Self {
            observer,
            call,
            attempt,
            finished: false,
        }
    }

    fn complete(&mut self) {
        if !self.finished {
            self.finished = true;
            self.observer.observe(Observation::Completed {
                call: self.call,
                attempt: self.attempt,
            });
        }
    }

    fn interrupt(&mut self) {
        if !self.finished {
            self.finished = true;
            self.observer.observe(Observation::Interrupted {
                call: self.call,
                attempt: self.attempt,
            });
        }
    }
}

impl Drop for ObservationGuard {
    fn drop(&mut self) {
        self.interrupt();
    }
}

struct ObservedStream {
    inner: BoxedStream,
    guard: ObservationGuard,
}

impl Stream for ObservedStream {
    type Item = Result<bytes::Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match ready!(this.inner.as_mut().poll_next(cx)) {
            Some(Ok(chunk)) => {
                this.guard.observer.observe(Observation::Chunk {
                    call: this.guard.call,
                    attempt: this.guard.attempt,
                    bytes: &chunk,
                });
                Poll::Ready(Some(Ok(chunk)))
            }
            Some(Err(err)) => {
                this.guard.interrupt();
                Poll::Ready(Some(Err(err)))
            }
            None => {
                this.guard.complete();
                Poll::Ready(None)
            }
        }
    }
}

fn attempt_for(extensions: &http::Extensions) -> (CallId, u32) {
    extensions
        .get::<AttemptMeta>()
        .copied()
        .map_or_else(|| (CallId::next(), 1), |meta| (meta.call, meta.attempt))
}

impl<T> HttpClientExt for Observed<T>
where
    T: HttpClientExt + Clone + 'static,
{
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<BoxedStream>>> + WasmCompatSend + 'static {
        let inner = self.inner.clone();
        async move {
            let Some(observer) = current_observer() else {
                return inner.send(req).await;
            };
            let (call, attempt) = attempt_for(req.extensions());
            let body_slice: &[u8] = match req.body() {
                RequestBody::Bytes(bytes) => bytes.as_ref(),
                RequestBody::Multipart(_) => &[],
            };
            observer.observe(Observation::Request {
                call,
                attempt,
                body: body_slice,
            });
            let mut guard = ObservationGuard::new(Arc::clone(&observer), call, attempt);
            match inner.send(req).await {
                Ok(response) => {
                    let (parts, body) = response.into_parts();
                    observer.observe(Observation::Status {
                        call,
                        attempt,
                        status: parts.status.as_u16(),
                    });
                    let observed_body: BoxedStream =
                        Box::pin(ObservedStream { inner: body, guard });
                    Ok(Response::from_parts(parts, observed_body))
                }
                Err(err) => {
                    guard.interrupt();
                    Err(err)
                }
            }
        }
    }
}

#[derive(Clone)]
struct SharedGuard(Arc<Mutex<ObservationGuard>>);

impl SharedGuard {
    fn new(guard: ObservationGuard) -> Self {
        Self(Arc::new(Mutex::new(guard)))
    }

    fn observe_request(&self, body: &[u8]) {
        let target = {
            let guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (!guard.finished).then(|| (Arc::clone(&guard.observer), guard.call, guard.attempt))
        };
        if let Some((observer, call, attempt)) = target {
            observer.observe(Observation::Request {
                call,
                attempt,
                body,
            });
        }
    }

    fn observe_chunk(&self, bytes: &[u8]) {
        let target = {
            let guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (!guard.finished).then(|| (Arc::clone(&guard.observer), guard.call, guard.attempt))
        };
        if let Some((observer, call, attempt)) = target {
            observer.observe(Observation::Chunk {
                call,
                attempt,
                bytes,
            });
        }
    }

    fn complete(&self) {
        let target = {
            let mut guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.finished {
                None
            } else {
                guard.finished = true;
                Some((Arc::clone(&guard.observer), guard.call, guard.attempt))
            }
        };
        if let Some((observer, call, attempt)) = target {
            observer.observe(Observation::Completed { call, attempt });
        }
    }

    fn interrupt(&self) {
        let target = {
            let mut guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.finished {
                None
            } else {
                guard.finished = true;
                Some((Arc::clone(&guard.observer), guard.call, guard.attempt))
            }
        };
        if let Some((observer, call, attempt)) = target {
            observer.observe(Observation::Interrupted { call, attempt });
        }
    }
}

struct ObservedWsSink {
    inner: FrameSink,
    guard: SharedGuard,
}

impl Sink<Frame> for ObservedWsSink {
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let this = self.get_mut();
        let res = ready!(this.inner.as_mut().poll_ready(cx));
        if res.is_err() {
            this.guard.interrupt();
        }
        Poll::Ready(res)
    }

    fn start_send(self: Pin<&mut Self>, item: Frame) -> Result<()> {
        let this = self.get_mut();
        let observed = match &item {
            Frame::Text(text) => Some(bytes::Bytes::copy_from_slice(text.as_bytes())),
            Frame::Binary(bytes) => Some(bytes.clone()),
            Frame::Ping(_) | Frame::Pong(_) | Frame::Close(_) => None,
        };
        if let Err(err) = this.inner.as_mut().start_send(item) {
            this.guard.interrupt();
            return Err(err);
        }
        if let Some(body) = observed {
            this.guard.observe_request(body.as_ref());
        }
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let this = self.get_mut();
        let res = ready!(this.inner.as_mut().poll_flush(cx));
        if res.is_err() {
            this.guard.interrupt();
        }
        Poll::Ready(res)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let this = self.get_mut();
        let res = ready!(this.inner.as_mut().poll_close(cx));
        if res.is_err() {
            this.guard.interrupt();
        }
        Poll::Ready(res)
    }
}

struct ObservedWsStream {
    inner: crate::wasm_compat::WasmBoxedStream<'static, Result<Frame>>,
    guard: SharedGuard,
    saw_close: bool,
}

impl Stream for ObservedWsStream {
    type Item = Result<Frame>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match ready!(this.inner.as_mut().poll_next(cx)) {
            Some(Ok(frame)) => {
                match &frame {
                    Frame::Text(text) => this.guard.observe_chunk(text.as_bytes()),
                    Frame::Binary(bytes) => this.guard.observe_chunk(bytes.as_ref()),
                    Frame::Close(close) => {
                        this.saw_close = true;
                        if close.as_ref().is_none_or(|c| c.code == 1000) {
                            this.guard.complete();
                        } else {
                            this.guard.interrupt();
                        }
                    }
                    Frame::Ping(_) | Frame::Pong(_) => {}
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Some(Err(err)) => {
                this.guard.interrupt();
                Poll::Ready(Some(Err(err)))
            }
            None => {
                if this.saw_close {
                    this.guard.complete();
                } else {
                    this.guard.interrupt();
                }
                Poll::Ready(None)
            }
        }
    }
}

impl<T> WebSocketClientExt for Observed<T>
where
    T: WebSocketClientExt + 'static,
{
    fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> impl Future<Output = Result<WebSocket>> + WasmCompatSend {
        let inner = self.inner.clone();
        async move {
            let Some(observer) = current_observer() else {
                return inner.connect(request, options).await;
            };
            let (call, attempt) = attempt_for(request.extensions());
            observer.observe(Observation::Request {
                call,
                attempt,
                body: &[],
            });
            let mut guard = ObservationGuard::new(Arc::clone(&observer), call, attempt);
            match inner.connect(request, options).await {
                Ok(ws) => {
                    observer.observe(Observation::Status {
                        call,
                        attempt,
                        status: ws.status.as_u16(),
                    });
                    let shared = SharedGuard::new(guard);
                    let sink: FrameSink = Box::pin(ObservedWsSink {
                        inner: ws.sink,
                        guard: shared.clone(),
                    });
                    let stream = Box::pin(ObservedWsStream {
                        inner: ws.stream,
                        guard: shared,
                        saw_close: false,
                    });
                    Ok(WebSocket {
                        status: ws.status,
                        headers: ws.headers,
                        sink,
                        stream,
                    })
                }
                Err(err) => {
                    guard.interrupt();
                    Err(err)
                }
            }
        }
    }
}
