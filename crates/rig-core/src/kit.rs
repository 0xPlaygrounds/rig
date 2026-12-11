//! The test kit of the link contract: a memory link with real lanes and
//! scripted per-lane readiness, the same as a folded link, a manual clock,
//! and seeded interleavings to show a machine does not depend on order
//! between lanes. [`model`] holds the lane lifecycle as a model to compare
//! a session on any edge with.
//!
//! ```
//! use rig_core::kit::interleave;
//!
//! let merged = interleave(7, vec![vec![1, 2], vec![10, 20]]);
//! assert_eq!(merged.len(), 4);
//! ```

#[cfg(test)]
mod ending;
pub mod model;

use std::collections::VecDeque;
use std::fmt::Debug;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use crate::driver::Opened;
use crate::error::{LinkError, ProviderError};
use crate::link::{Close, DatagramLink, End, Lane, Link, LinkMode, Outgoing, Protocol, Recv, Sent};
use crate::session::Clock;
use crate::wasm_compat::WasmCompatSend;

/// What a memory link is scripted to do, and what it was handed.
pub struct Script<P: Protocol> {
    /// What the link delivers next, in this order.
    pub inbound: VecDeque<Recv<P::Down, P::Lane>>,
    /// Lanes that are not ready.
    pub blocked: Vec<P::Lane>,
    /// When set, each readiness poll of a lane that is not blocked is pending or ready by this seed.
    pub shuffle: Option<u64>,
    /// Whether a flush returns.
    pub flushes: bool,
    /// Whether a close settles.
    pub settles: bool,
    /// Whether the sending side failed: readiness, a lane end, a flush and a
    /// close each return [`ProviderError::Truncated`].
    pub broken: bool,
    /// Whether the connection ended and the edge knows: a link with real
    /// lanes refuses at readiness, and holds what `inbound` has before its end.
    pub gone: bool,
    /// Whether the next read, once `inbound` is empty, fails with
    /// [`ProviderError::Truncated`]. It fails once.
    pub cut: bool,
    /// Whether a close status is refused with [`LinkError::Unsupported`].
    pub refuses: bool,
    /// Whether the link was read again after it delivered `Closed` or an error.
    pub overread: bool,
    /// Whether the link, as the sink of a folded link, was asked for
    /// anything but its close after it took a close status or after its
    /// close was first polled.
    pub late: bool,
    /// Datagrams the link still has room for.
    pub room: usize,
    /// Frames taken, in hand-over order.
    pub sent: Vec<(P::Lane, P::Up)>,
    /// Datagrams taken, in hand-over order.
    pub datagrams: Vec<P::Up>,
    /// Lane ends handed over, in order.
    pub ends: Vec<(P::Lane, End)>,
    /// The close the link was given: set once it closed, and for a folded
    /// link's status when the sink took it.
    pub closed: Option<Option<Close>>,
    ended: bool,
    /// The sink took a close status, or its close was polled.
    shutting: bool,
    waker: Option<Waker>,
}

impl<P: Protocol> Script<P> {
    /// Record a request of a sink that is shutting.
    fn asked(&mut self) {
        self.late |= self.shutting;
    }

    /// The error of a sending side that failed.
    fn sends(&self) -> Result<(), ProviderError> {
        match self.broken {
            true => Err(ProviderError::Truncated),
            false => Ok(()),
        }
    }

    /// The error of a close status the link refuses.
    fn carries(&self, status: bool) -> Result<(), ProviderError> {
        match status && self.refuses {
            true => Err(LinkError::unsupported("a close status on this memory link").into()),
            false => Ok(()),
        }
    }

    /// Leave a poll pending, to be woken when a test takes the script.
    fn park<T>(&mut self, cx: &Context<'_>) -> Poll<T> {
        self.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// A memory link, and the handle a test scripts it with.
pub struct Memory<P: Protocol>(Arc<Mutex<Script<P>>>);

impl<P: Protocol> Clone for Memory<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<P: Protocol> Default for Memory<P> {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(Script {
            inbound: VecDeque::new(),
            blocked: Vec::new(),
            shuffle: None,
            flushes: true,
            settles: true,
            broken: false,
            gone: false,
            cut: false,
            refuses: false,
            overread: false,
            late: false,
            room: usize::MAX,
            sent: Vec::new(),
            datagrams: Vec::new(),
            ends: Vec::new(),
            closed: None,
            ended: false,
            shutting: false,
            waker: None,
        })))
    }
}

impl<P: Protocol> Memory<P>
where
    P::Up: WasmCompatSend,
    P::Down: WasmCompatSend,
{
    /// How many other handles of this memory are alive: a link with real
    /// lanes is one, a folded link two, and each clone the caller keeps one
    /// more. A session that let go of its link, by an abort or after a
    /// close, holds none.
    pub fn links(&self) -> usize {
        Arc::strong_count(&self.0) - 1
    }

    /// The script, to read and change. Taking it wakes a session that waits on the link.
    pub fn script(&self) -> MutexGuard<'_, Script<P>> {
        let mut script = self.own();
        if let Some(waker) = script.waker.take() {
            waker.wake();
        }
        script
    }

    /// The script for the link's own calls, which wake nobody.
    fn own(&self) -> MutexGuard<'_, Script<P>> {
        let script = self.0.lock();
        script.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// This link with real lanes, in the mode `M`.
    pub fn opened<M: LinkMode>(&self) -> Opened<P::Down, P::Up, P::Lane, M> {
        Opened::datagram_link(self.clone())
    }

    /// This link with real lanes and no datagrams.
    pub fn ordered(&self) -> Opened<P::Down, P::Up, P::Lane> {
        Opened::link(self.clone())
    }

    /// This link folded onto one ordered stream each way: every frame taken is recorded on the main lane.
    pub fn folded(&self) -> Opened<P::Down, P::Up, P::Lane> {
        let down = self.clone();
        let down =
            futures::stream::poll_fn(move |cx| Pin::new(&mut down.clone()).poll_recv(cx).map(Some));
        Opened::duplex(self.clone(), down)
    }

    fn ready(&self, cx: &mut Context<'_>, lane: P::Lane) -> Poll<Result<(), ProviderError>> {
        let mut script = self.own();
        script.sends()?;
        let mut pending = script.blocked.contains(&lane);
        if let Some(seed) = &mut script.shuffle {
            // xorshift: a lane is ready on about half its polls.
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            if *seed & 1 == 1 && !pending {
                cx.waker().wake_by_ref();
                pending = true;
            }
        }
        match pending {
            true => script.park(cx),
            false => Poll::Ready(Ok(())),
        }
    }
}

impl<P: Protocol> Unpin for Memory<P> {}

impl<P: Protocol> Link<P::Down, P::Up, P::Lane> for Memory<P> {
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<P::Down, P::Lane>, ProviderError>> {
        let mut script = self.own();
        script.overread |= script.ended;
        let next = script.inbound.pop_front().map(Ok);
        let cut = next.is_none() && std::mem::take(&mut script.cut);
        let Some(next) = next.or(cut.then_some(Err(ProviderError::Truncated))) else {
            return script.park(cx);
        };
        script.ended = matches!(next, Ok(Recv::Closed(_)) | Err(_));
        Poll::Ready(next)
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        lane: P::Lane,
    ) -> Poll<Result<(), ProviderError>> {
        if self.own().gone {
            return Poll::Ready(Err(ProviderError::Truncated));
        }
        self.ready(cx, lane)
    }

    fn holds(&self) -> bool {
        let script = self.own();
        let held = |next: &Recv<_, _>| !matches!(next, Recv::Closed(_));
        script.gone && script.inbound.front().is_some_and(held)
    }

    fn start_send(self: Pin<&mut Self>, lane: P::Lane, frame: P::Up) -> Result<(), ProviderError> {
        self.own().sent.push((lane, frame));
        Ok(())
    }

    fn end(self: Pin<&mut Self>, lane: P::Lane, how: End) -> Result<(), ProviderError> {
        let mut script = self.own();
        script.sends()?;
        script.ends.push((lane, how));
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut script = self.own();
        script.sends()?;
        match script.flushes {
            true => Poll::Ready(Ok(())),
            false => script.park(cx),
        }
    }

    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        let mut script = self.own();
        script.sends()?;
        script.carries(close.is_some())?;
        match script.settles {
            true => {
                script.closed = Some(close.cloned());
                Poll::Ready(Ok(()))
            }
            false => script.park(cx),
        }
    }
}

impl<P: Protocol> DatagramLink<P::Down, P::Up, P::Lane> for Memory<P> {
    fn datagram(self: Pin<&mut Self>, frame: P::Up) -> Result<Sent, ProviderError> {
        let mut script = self.own();
        if script.room == 0 {
            return Ok(Sent::Dropped);
        }
        script.room -= 1;
        script.datagrams.push(frame);
        Ok(Sent::Taken)
    }
}

/// The memory link as the sink of a folded link: one stream, so one readiness.
impl<P: Protocol> futures::Sink<Outgoing<P::Up>> for Memory<P> {
    type Error = ProviderError;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.own().asked();
        self.ready(cx, P::Lane::MAIN)
    }

    fn start_send(self: Pin<&mut Self>, item: Outgoing<P::Up>) -> Result<(), ProviderError> {
        let mut script = self.own();
        script.asked();
        match item {
            Outgoing::Frame(frame) => script.sent.push((P::Lane::MAIN, frame)),
            Outgoing::Ping(_) => {}
            Outgoing::Close(close) => {
                script.carries(true)?;
                script.closed = Some(Some(close));
                script.shutting = true;
            }
        }
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.own().asked();
        Link::poll_flush(self, cx)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut script = self.own();
        script.shutting = true;
        script.sends()?;
        match script.settles {
            true => {
                script.closed.get_or_insert(None);
                Poll::Ready(Ok(()))
            }
            false => script.park(cx),
        }
    }
}

/// A clock that moves only when the test moves it, in microseconds. It
/// keeps the time of every timer asked of it that is still held, and can
/// cap how often it is read.
#[derive(Clone, Default)]
pub struct Manual(Arc<Dial>);

#[derive(Default)]
struct Dial {
    micros: AtomicU64,
    reads: AtomicU64,
    /// The reads allowed; 0 for no cap.
    cap: u64,
    /// Each timer held, by its own allocation: two for one time are two.
    timers: Mutex<Vec<Arc<Duration>>>,
}

/// `at` in the clock's microseconds, which stop at `u64::MAX`.
fn micros(at: Duration) -> u64 {
    u64::try_from(at.as_micros()).unwrap_or(u64::MAX)
}

impl Manual {
    /// A clock that fails the test once it was read more than `reads`
    /// times: a poll that spins on the clock ends the test and does not
    /// hang it. 0 is no cap.
    ///
    /// # Panics
    ///
    /// [`Clock::now`] panics at read `reads + 1`, unless `reads` is 0.
    pub fn capped(reads: u64) -> Self {
        Self(Arc::new(Dial {
            cap: reads,
            ..Dial::default()
        }))
    }

    /// Move the clock to `at`. The clock stops at `u64::MAX` microseconds.
    pub fn set(&self, at: Duration) {
        self.0.micros.store(micros(at), Ordering::Relaxed);
    }

    /// Move the clock on by `by`, and no further than `u64::MAX` microseconds.
    pub fn advance(&self, by: Duration) {
        let (by, order) = (micros(by), Ordering::Relaxed);
        let on = |at: u64| Some(at.saturating_add(by));
        let _ = self.0.micros.fetch_update(order, order, on);
    }

    /// The times of the timers asked of this clock that were not dropped
    /// yet, in the order they were asked for. A session holds at most one.
    pub fn timers(&self) -> Vec<Duration> {
        self.held().iter().map(|at| **at).collect()
    }

    fn held(&self) -> MutexGuard<'_, Vec<Arc<Duration>>> {
        let timers = self.0.timers.lock();
        timers.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn read(&self) -> Duration {
        Duration::from_micros(self.0.micros.load(Ordering::Relaxed))
    }
}

impl Clock for Manual {
    fn now(&self) -> Duration {
        let (reads, cap) = (self.0.reads.fetch_add(1, Ordering::Relaxed), self.0.cap);
        assert!(
            cap == 0 || reads < cap,
            "a capped clock was read more than {cap} times: a poll does not return"
        );
        self.read()
    }

    /// Ready when polled at or after `at`: a test polls again after it moved the clock.
    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        let at = Arc::new(at);
        self.held().push(at.clone());
        Timer(self.clone(), at)
    }
}

/// A timer of a [`Manual`] clock, on the clock's record until it is dropped.
struct Timer(Manual, Arc<Duration>);

impl Future for Timer {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        match self.0.read() >= *self.1 {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let mut held = self.0.held();
        if let Some(at) = held.iter().position(|at| Arc::ptr_eq(at, &self.1)) {
            held.remove(at);
        }
    }
}

/// Run `run`, and fail with `what` in front of the message if it panics:
/// the seed and the operation of a generated run, for a panic that knows neither.
#[cfg(test)]
pub(crate) fn located<T>(what: impl FnOnce() -> String, run: impl FnOnce() -> T) -> T {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    caught.unwrap_or_else(|panic| {
        let why = panic.downcast_ref::<String>().map(String::as_str);
        let why = why.or(panic.downcast_ref::<&str>().copied());
        panic!("{}: {}", what(), why.unwrap_or("a panic"))
    })
}

/// How many generated sequences a model test runs: the count in `var`, or `default`.
#[cfg(test)]
pub(crate) fn sequences(var: &str, default: u64) -> u64 {
    let asked = std::env::var(var).ok();
    asked
        .and_then(|asked| asked.parse().ok())
        .unwrap_or(default)
}

/// The draws of `seed`: each call gives a number below its argument, 0 for 0.
#[cfg(test)]
pub(crate) fn draws(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    move |below| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) % below.max(1)
    }
}

/// One order of every item of `lanes` that keeps each lane's own order, chosen by `seed`.
pub fn interleave<T>(seed: u64, lanes: Vec<Vec<T>>) -> Vec<T> {
    let mut lanes: Vec<VecDeque<T>> = lanes.into_iter().map(VecDeque::from).collect();
    let (mut state, mut merged) = (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1, Vec::new());
    loop {
        lanes.retain(|lane| !lane.is_empty());
        if lanes.is_empty() {
            return merged;
        }
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let at = (state % lanes.len() as u64) as usize;
        merged.extend(lanes.get_mut(at).and_then(VecDeque::pop_front));
    }
}

/// Run `run` under each seed and compare what it gives with the first seed's.
///
/// # Errors
///
/// The first seed whose run differs, with both results.
pub fn permute<T: PartialEq + Debug>(
    seeds: std::ops::Range<u64>,
    mut run: impl FnMut(u64) -> T,
) -> Result<(), (u64, T, T)> {
    let mut first = None;
    for seed in seeds {
        let got = run(seed);
        match first.take() {
            None => first = Some(got),
            Some(want) if want != got => return Err((seed, want, got)),
            Some(want) => first = Some(want),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
