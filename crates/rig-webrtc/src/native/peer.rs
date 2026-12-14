//! The peer driver: one connection, run only inside the calls of its links.
//! Whichever link is polled reads the socket, tells the stack the time and
//! arms the one timer, and what a send, a close or a drop has the stack write
//! goes to the socket in that call; a fan-out waker wakes every link when the
//! socket or the timer fires, or when one link's poll made something ready
//! for another.

use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use rig_core::ProviderError;
use rig_core::session::Clock;
use rig_core::wasm_compat::WasmBoxedFuture;
use str0m::RtcError;
use str0m::error::{ProtoError, SctpError};
use str0m::media::{Frequency, MediaTime, Pt};

use super::stack::Stack;
use crate::{Audio, Codec, Error};

/// The data channel is ready for one more message while it holds this many
/// unacknowledged bytes or fewer.
const LOW: usize = 64 * 1024;
/// How many bytes the data channel holds unacknowledged at most. A message
/// of up to `BUFFER - LOW` bytes always fits the buffer of a channel that is
/// ready; the peer's limit on one message is another matter.
pub(crate) const BUFFER: usize = 1024 * 1024;
/// How many packets and ticks one poll gives the stack before it yields.
const BUDGET: usize = 64;

/// A clock behind a pointer: [`Clock`] itself cannot be one.
pub(crate) trait Time: Send {
    fn now(&self) -> Duration;
    fn wait(&self, at: Duration) -> WasmBoxedFuture<'static, ()>;
}

impl<C: Clock + Send> Time for C {
    fn now(&self) -> Duration {
        Clock::now(self)
    }

    fn wait(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        Box::pin(self.wait_until(at))
    }
}

/// The wakers of every link polled since the last wake. A peer connection has
/// at most three links (data channel, publish, subscribe), so four inline
/// slots avoid heap allocations on the common wake cycle.
#[derive(Default)]
struct FanSlots {
    inline: [Option<Waker>; 4],
    overflow: Vec<Waker>,
}

#[derive(Default)]
struct Fan(Mutex<FanSlots>);

impl Fan {
    fn add(&self, waker: &Waker) {
        let mut slots = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slots
            .inline
            .iter()
            .flatten()
            .chain(slots.overflow.iter())
            .any(|held| held.will_wake(waker))
        {
            return;
        }
        if let Some(empty) = slots.inline.iter_mut().find(|slot| slot.is_none()) {
            *empty = Some(waker.clone());
        } else {
            slots.overflow.push(waker.clone());
        }
    }
}

impl Wake for Fan {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    /// The wakers are taken out under the lock and woken after it.
    fn wake_by_ref(self: &Arc<Self>) {
        let (inline, overflow) = {
            let mut slots = self.0.lock().unwrap_or_else(|p| p.into_inner());
            (
                std::mem::take(&mut slots.inline),
                std::mem::take(&mut slots.overflow),
            )
        };
        inline
            .into_iter()
            .flatten()
            .chain(overflow)
            .for_each(Waker::wake);
    }
}

/// One connection and what drives it.
pub(crate) struct Peer {
    pub(crate) stack: Stack,
    time: Box<dyn Time>,
    /// The stack's instant at the clock's zero, and the latest it was told.
    base: Instant,
    latest: Instant,
    /// The timer armed, and the deadline it was armed for.
    timer: Option<(Instant, WasmBoxedFuture<'static, ()>)>,
    fan: Arc<Fan>,
    fan_waker: Waker,
    /// The codecs agreed, each with its payload type.
    pub(crate) codecs: Vec<(Codec, Pt)>,
    closing: bool,
}

impl Peer {
    /// A peer whose stack `stack` makes, given the stack's time now.
    pub(crate) fn new(time: Box<dyn Time>, stack: impl FnOnce(Instant) -> Stack) -> Self {
        let base = Instant::now();
        let latest = base.checked_add(time.now()).unwrap_or(base);
        let fan = Arc::new(Fan::default());
        let fan_waker = Waker::from(fan.clone());
        Self {
            stack: stack(latest),
            time,
            base,
            latest,
            timer: None,
            fan,
            fan_waker,
            codecs: Vec::new(),
            closing: false,
        }
    }

    /// The clock's time as the stack counts it. It never goes back, and a
    /// time the platform cannot represent fails the connection: no deadline
    /// could be met from there on.
    fn now(&mut self) -> Result<Instant, Error> {
        let Some(now) = self.base.checked_add(self.time.now()) else {
            self.stack.state.fail(Error::Clock);
            return Err(Error::Clock);
        };
        self.latest = now.max(self.latest);
        Ok(self.latest)
    }

    /// Run the connection as far as it goes without waiting: tell the stack
    /// the time when its deadline has come, read the socket, and leave the
    /// socket and one timer armed with the fan. Each round does both, so
    /// neither a socket that stays readable nor a deadline that stays due
    /// keeps the other waiting. `true` when the budget ran out with more to do.
    fn drive(&mut self) -> Result<bool, Error> {
        for _ in 0..BUDGET {
            let now = self.now()?;
            let due = self.stack.alive() && self.stack.deadline() <= now;
            if due {
                self.stack.tick(now)?;
            }
            let mut cx = Context::from_waker(&self.fan_waker);
            if let Poll::Ready(read) = self.stack.receive(&mut cx, now) {
                read?;
                continue;
            }
            if due {
                continue;
            }
            if !self.stack.alive() {
                self.timer = None;
                return Ok(false);
            }
            let deadline = self.stack.deadline();
            if self.timer.as_ref().is_none_or(|(at, _)| *at != deadline) {
                let at = deadline.saturating_duration_since(self.base);
                self.timer = Some((deadline, self.time.wait(at)));
            }
            let mut cx = Context::from_waker(&self.fan_waker);
            let fired = self
                .timer
                .as_mut()
                .map(|(_, timer)| timer.as_mut().poll(&mut cx));
            if fired != Some(Poll::Ready(())) {
                return Ok(false);
            }
            self.timer = None;
        }
        Ok(true)
    }

    /// The bytes of messages the data channel took that the peer has not
    /// acknowledged, and `None` without a channel to ask. The stack reports
    /// ([`State::note`](super::stack::State::note)) when they fall to `low`.
    fn unacknowledged(&mut self, low: usize) -> Result<Option<usize>, Error> {
        let Some(id) = self.stack.state.channel else {
            return Ok(None);
        };
        self.stack.act(|rtc| {
            Ok(rtc.channel(id).map(|mut channel| {
                channel.set_buffered_amount_low_threshold(low);
                channel.buffered_amount()
            }))
        })
    }

    /// Whether the data channel can take one more message.
    pub(crate) fn roomy(&mut self) -> Result<bool, Error> {
        Ok(self.unacknowledged(LOW)?.is_some_and(|held| held <= LOW))
    }

    /// Whether the peer acknowledged every message taken. A peer that ended
    /// the connection or the channel cannot any more: that is an error when
    /// messages were owed, and nothing to wait for when none was. An
    /// acknowledgement in the same datagram as the end is not seen: still owed.
    pub(crate) fn delivered(&mut self) -> Result<bool, Error> {
        let state = &self.stack.state;
        match state.ended || state.shut {
            true if state.owed && !self.closing => Err(Error::Closed),
            true => Ok(true),
            false => Ok(self.unacknowledged(0)?.is_none_or(|held| held == 0)),
        }
    }

    /// Write one text message on the data channel.
    pub(crate) fn say(&mut self, text: &str) -> Result<(), Error> {
        let id = self.stack.state.channel.ok_or(Error::Closed)?;
        let wrote = self.stack.act(|rtc| match rtc.channel(id) {
            Some(mut channel) => match channel.write(false, text.as_bytes()) {
                // The peer's limit on one message: this message's failure, not the connection's.
                Err(RtcError::Sctp(SctpError::Proto(ProtoError::ErrOutboundPacketTooLarge))) => {
                    Ok(Some(false))
                }
                wrote => wrote.map(Some),
            },
            None => Ok(None),
        })?;
        self.stack.state.owed |= wrote == Some(true);
        match wrote {
            Some(true) => Ok(()),
            Some(false) => Err(Error::TooLarge(text.len())),
            None => Err(Error::Closed),
        }
    }

    /// Write one frame on the track; `first` when the frame before was on another lane.
    pub(crate) fn play(&mut self, frame: Audio, first: bool) -> Result<(), Error> {
        let unknown = Error::Codec(frame.codec);
        let mid = self.stack.state.mid.ok_or(Error::NoTrack)?;
        let agreed = self.codecs.iter().find(|(codec, _)| *codec == frame.codec);
        let Some((_, pt)) = agreed.copied() else {
            return Err(unknown);
        };
        let rate = Frequency::new(frame.codec.clock_rate()).ok_or(unknown)?;
        let (now, time) = (self.now()?, MediaTime::new(frame.time, rate));
        let wrote = self.stack.act(|rtc| match rtc.writer(mid) {
            Some(writer) => {
                let writer = writer.start_of_talkspurt(first || frame.spurt);
                writer.write(pt, now, time, frame.data).map(|()| true)
            }
            None => Ok(false),
        })?;
        wrote.then_some(()).ok_or(Error::Closed)
    }

    /// Begin the connection's one close, once, and wait for nothing. The
    /// stack queues an RTCP BYE, asks SCTP to shut down and closes DTLS, in
    /// that order: what reaches the socket in this call is DTLS's
    /// close_notify, when the handshake had finished, and the BYE. The SCTP
    /// shutdown comes after the DTLS close and does not go out.
    pub(crate) fn close(&mut self) -> Result<(), Error> {
        if !std::mem::replace(&mut self.closing, true) {
            self.stack.state.ended = true;
            self.stack.state.note();
            self.stack.act(|rtc| rtc.close())?;
        }
        Ok(())
    }
}

/// A connection as its links hold it.
#[derive(Clone)]
pub(crate) struct Shared(Arc<Mutex<Peer>>);

impl Shared {
    pub(crate) fn new(peer: Peer) -> Self {
        Self(Arc::new(Mutex::new(peer)))
    }

    fn lock(&self) -> MutexGuard<'_, Peer> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Run `ask` on the peer and then, with the lock let go, wake every link
    /// if something one may wait for happened.
    pub(crate) fn with<T>(&self, ask: impl FnOnce(&mut Peer) -> T) -> T {
        let mut peer = self.lock();
        let before = peer.stack.state.news;
        let answer = ask(&mut peer);
        let fan = (peer.stack.state.news != before).then(|| peer.fan.clone());
        drop(peer);
        if let Some(fan) = fan {
            fan.wake_by_ref();
        }
        answer
    }

    /// Run `ask` on a peer that has not failed, outside a poll. One that
    /// failed, before the asking or in it, answers with its failure.
    pub(crate) fn ask<T>(
        &self,
        ask: impl FnOnce(&mut Peer) -> Result<T, Error>,
    ) -> Result<T, ProviderError> {
        let asked = self.with(|peer| {
            peer.stack.state.unless_failed(Ok(()))?;
            let asked = ask(peer);
            peer.stack.state.unless_failed(asked)
        });
        Ok(asked?)
    }

    /// The connection's failure, if it has one: what a link's call asks
    /// before anything it can answer alone.
    pub(crate) fn sound(&self) -> Result<(), ProviderError> {
        self.ask(|_| Ok(()))
    }

    /// One poll of a link: keep its waker, drive the connection, then `ask`.
    /// A failure of the connection, found before, by the drive or by the
    /// asking, is the answer whatever `ask` said.
    pub(crate) fn poll<T>(
        &self,
        cx: &mut Context<'_>,
        ask: impl FnOnce(&mut Peer) -> Poll<Result<T, Error>>,
    ) -> Poll<Result<T, ProviderError>> {
        let polled = self.with(|peer| {
            peer.stack.state.unless_failed(Ok(()))?;
            peer.fan.add(cx.waker());
            let more = peer.drive().or_else(|error| {
                peer.stack.state.fail(error);
                peer.stack.state.unless_failed(Ok(false))
            })?;
            peer.stack.state.unless_failed(Ok(()))?;
            // What `ask` does to the stack can move its deadline, and the
            // timer is armed for the one before.
            let armed = peer.stack.deadline();
            let asked = ask(peer);
            // Work is left that no socket and no timer will announce. Every
            // link is woken, whatever this one answers: one of them does it.
            if more || peer.stack.deadline() != armed {
                peer.stack.state.note();
            }
            peer.stack.state.unless_failed(Ok(asked))
        });
        match polled {
            Ok(asked) => asked.map_err(ProviderError::from),
            Err(failed) => Poll::Ready(Err(failed.into())),
        }
    }
}
