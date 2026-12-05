//! The test kit of the link contract: a memory link with real lanes and
//! scripted per-lane readiness, the same as a folded link, a manual clock,
//! and seeded interleavings to show a machine does not depend on order
//! between lanes. [`model`] holds the lane lifecycle as a model, to compare
//! a session on any edge with.
//!
//! ```
//! use rig_core::kit::interleave;
//!
//! let merged = interleave(7, vec![vec![1, 2], vec![10, 20]]);
//! assert_eq!(merged.len(), 4);
//! ```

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
use crate::error::ProviderError;
use crate::link::{Close, DatagramLink, End, Lane, Link, LinkMode, Outgoing, Protocol, Recv, Sent};
use crate::session::Clock;
use crate::wasm_compat::WasmCompatSend;

/// What a memory link is scripted to do, and what it was handed.
pub struct Script<P: Protocol> {
    /// What the link delivers next, in this order.
    pub inbound: VecDeque<Recv<P::Down, P::Lane>>,
    /// Lanes that are not ready.
    pub blocked: Vec<P::Lane>,
    /// When set, each readiness poll of a lane is pending or ready by this seed.
    pub shuffle: Option<u64>,
    /// Whether a flush returns.
    pub flushes: bool,
    /// Whether a close settles.
    pub settles: bool,
    /// Datagrams the link still has room for.
    pub room: usize,
    /// Frames taken, in hand-over order.
    pub sent: Vec<(P::Lane, P::Up)>,
    /// Datagrams taken, in hand-over order.
    pub datagrams: Vec<P::Up>,
    /// Lane ends handed over, in order.
    pub ends: Vec<(P::Lane, End)>,
    /// The close the link was given, once closed.
    pub closed: Option<Option<Close>>,
    waker: Option<Waker>,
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
            room: usize::MAX,
            sent: Vec::new(),
            datagrams: Vec::new(),
            ends: Vec::new(),
            closed: None,
            waker: None,
        })))
    }
}

impl<P: Protocol> Memory<P>
where
    P::Up: WasmCompatSend,
    P::Down: WasmCompatSend,
{
    /// How many links made from this memory are alive. 0 once the session
    /// dropped its link: an abort.
    pub fn links(&self) -> usize {
        Arc::strong_count(&self.0) - 1
    }

    /// The script, to read and change. Changing it wakes the session.
    pub fn script(&self) -> MutexGuard<'_, Script<P>> {
        let mut script = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(waker) = script.waker.take() {
            waker.wake();
        }
        script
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
        let mut script = self.script();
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
            true => {
                script.waker = Some(cx.waker().clone());
                Poll::Pending
            }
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
        let mut script = self.script();
        if let Some(recv) = script.inbound.pop_front() {
            return Poll::Ready(Ok(recv));
        }
        script.waker = Some(cx.waker().clone());
        Poll::Pending
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        lane: P::Lane,
    ) -> Poll<Result<(), ProviderError>> {
        self.ready(cx, lane)
    }

    fn start_send(self: Pin<&mut Self>, lane: P::Lane, frame: P::Up) -> Result<(), ProviderError> {
        self.script().sent.push((lane, frame));
        Ok(())
    }

    fn end(self: Pin<&mut Self>, lane: P::Lane, how: End) -> Result<(), ProviderError> {
        self.script().ends.push((lane, how));
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut script = self.script();
        match script.flushes {
            true => Poll::Ready(Ok(())),
            false => {
                script.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        let mut script = self.script();
        match script.settles {
            true => {
                script.closed = Some(close.cloned());
                Poll::Ready(Ok(()))
            }
            false => {
                script.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

impl<P: Protocol> DatagramLink<P::Down, P::Up, P::Lane> for Memory<P> {
    fn datagram(self: Pin<&mut Self>, frame: P::Up) -> Result<Sent, ProviderError> {
        let mut script = self.script();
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
        self.ready(cx, P::Lane::MAIN)
    }

    fn start_send(self: Pin<&mut Self>, item: Outgoing<P::Up>) -> Result<(), ProviderError> {
        match item {
            Outgoing::Frame(frame) => self.script().sent.push((P::Lane::MAIN, frame)),
            Outgoing::Close(close) => self.script().closed = Some(Some(close)),
        }
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        Link::poll_flush(self, cx)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        let mut script = self.script();
        match script.settles {
            true => {
                script.closed.get_or_insert(None);
                Poll::Ready(Ok(()))
            }
            false => {
                script.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// A clock that moves only when the test moves it, in microseconds.
#[derive(Clone, Default)]
pub struct Manual(Arc<AtomicU64>);

impl Manual {
    /// Move the clock to `at`.
    pub fn set(&self, at: Duration) {
        self.0.store(at.as_micros() as u64, Ordering::Relaxed);
    }

    /// Move the clock on by `by`.
    pub fn advance(&self, by: Duration) {
        self.0.fetch_add(by.as_micros() as u64, Ordering::Relaxed);
    }
}

impl Clock for Manual {
    fn now(&self) -> Duration {
        Duration::from_micros(self.0.load(Ordering::Relaxed))
    }

    /// Ready when polled at or after `at`: a test polls again after it moved the clock.
    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        let clock = self.clone();
        let due = move || clock.now() >= at;
        std::future::poll_fn(move |_| due().then_some(()).map_or(Poll::Pending, Poll::Ready))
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
