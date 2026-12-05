//! Sessions: the one shape every model call runs on. A [`Machine`] is the
//! state of a session: stepped with one [`Input`] and the time, it writes
//! its events into a [`Tx`], and does no I/O, reads no clock and takes no
//! lock. A [`Session`] is the only I/O: it polls the link a transport opens
//! and a [`Clock`]'s timer, and steps the machine with what came. A plain
//! HTTP call is the session whose request went with the dial, so its
//! machine takes no command and sends no frame.
//!
//! ```
//! use rig_core::session::Tx;
//!
//! let mut out = Tx::<std::convert::Infallible, &str>::default();
//! assert!(out.emit("first").is_ok());
//! assert_eq!(out.take(), Some("first"));
//! ```

use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::Future;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use futures::Stream;

use crate::driver::{Frames, LinkMeta, Opened, Opening};
use crate::error::ProviderError;
use crate::wasm_compat::{WasmBoxedFuture, WasmCompatSend};

/// How a step or a turn went: `Break` ends the session, as an error does.
pub type Turn = Result<ControlFlow<()>, ProviderError>;

/// What a machine is stepped with.
pub enum Input<C, D> {
    /// The link opened, with what its transport learned.
    Opened(LinkMeta),
    /// The owner asked for something.
    Command(C),
    /// The link delivered a frame.
    Frame(D),
    /// The link ended without a failure.
    Eof,
    /// The link failed, opening or after. It delivers nothing more.
    Failed(ProviderError),
    /// The machine's [`deadline`](Machine::deadline) passed.
    Tick,
}

/// What a step writes: its events for the owner, in order. `U` is the frame
/// the session's uplink takes.
pub struct Tx<U, E> {
    pub(crate) events: VecDeque<E>,
    up: std::marker::PhantomData<fn(U)>,
}

impl<U, E> Default for Tx<U, E> {
    fn default() -> Self {
        let (events, up) = Default::default();
        Self { events, up }
    }
}

impl<U, E> Tx<U, E> {
    /// Deliver `event` to the owner, after those already emitted, or refuse it.
    pub fn emit(&mut self, event: E) -> Result<(), ProviderError> {
        self.events.push_back(event);
        Ok(())
    }

    /// The oldest event not taken yet.
    pub fn take(&mut self) -> Option<E> {
        self.events.pop_front()
    }
}

/// The state of one session, stepped with or without a link. A machine and
/// its session do no I/O, read no clock and take no lock. The reply machine
/// also runs its wire's decoder and the fold, which may record tracing
/// fields and mint an id for a tool call that came without one.
pub trait Machine {
    /// What the owner asks of the session.
    type Command;
    /// The frames it sends.
    type Up;
    /// The frames it reads.
    type Down;
    /// What it tells the owner.
    type Event;

    /// Take one input at `now`, the time since the session began. Nothing
    /// is read after `Break` or an error.
    fn step(
        &mut self,
        now: Duration,
        input: Input<Self::Command, Self::Down>,
        out: &mut Tx<Self::Up, Self::Event>,
    ) -> Turn;

    /// When the machine wants an [`Input::Tick`] if no other input comes
    /// first, as time since the session began. It gets one tick until it moves.
    fn deadline(&self) -> Option<Duration> {
        None
    }
}

/// Where a session reads the time, as time since the session began. A
/// test's clock moves only when the test moves it.
pub trait Clock {
    /// The time since the session began.
    fn now(&self) -> Duration;

    /// A timer that completes once [`Self::now`] reaches `at`.
    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static;
}

/// The wall clock, counted from this instant.
impl Clock for web_time::Instant {
    fn now(&self) -> Duration {
        self.elapsed()
    }

    fn wait_until(&self, at: Duration) -> impl Future<Output = ()> + WasmCompatSend + 'static {
        crate::wasm_compat::sleep(at.saturating_sub(self.now()))
    }
}

/// One session: a machine and the link it reads. It is the only place a
/// frame is read or a timer armed.
pub struct Session<M: Machine> {
    pub(crate) machine: M,
    link: Link<M::Down>,
    pub(crate) tx: Tx<M::Up, M::Event>,
    /// Armed when the link is pending under a deadline, with the deadline
    /// it was armed for: one that moved later costs no new timer.
    timer: Option<(Duration, WasmBoxedFuture<'static, ()>)>,
    /// The deadline already past when the last turn stepped a frame, and the last one ticked.
    late: Option<Duration>,
    ticked: Option<Duration>,
    /// Whether a turn ended the session. Its link is kept until aborted.
    over: bool,
}

enum Link<D> {
    Opening(Opening<D>),
    Open(Frames<D>),
    Closed,
}

impl<M: Machine<Up = Infallible, Down: 'static>> Session<M> {
    /// The session of `machine` over the link `opening` opens. Nothing is sent until its first turn.
    pub fn new(machine: M, opening: Opening<M::Down>) -> Self {
        Self {
            machine,
            link: Link::Opening(opening),
            tx: Tx::default(),
            timer: None,
            late: None,
            ticked: None,
            over: false,
        }
    }

    /// Run one turn: step the machine with the link's next input, or with
    /// [`Input::Tick`] when the link is pending and the timer `clock` set
    /// for the machine's deadline fired. An input in hand comes before a due
    /// tick, but the tick follows a frame that leaves a deadline already past
    /// where it was. `Break`, the step's error and the link's end or failure
    /// each end the session: every later turn is `Break`. An error drops the
    /// link at once; otherwise [`Self::abort`] does, after the last events.
    pub fn poll_turn(&mut self, cx: &mut Context<'_>, clock: &impl Clock) -> Poll<Turn> {
        let due = self.machine.deadline().filter(|t| self.ticked != Some(*t));
        let past = due.filter(|at| *at < clock.now());
        let polled = match &mut self.link {
            Link::Closed => return Poll::Ready(Ok(ControlFlow::Break(()))),
            _ if self.over => return Poll::Ready(Ok(ControlFlow::Break(()))),
            _ if past.is_some() && past == self.late => Poll::Ready(Input::Tick),
            Link::Opening(opening) => Pin::new(opening).poll(cx).map(|opened| match opened {
                Ok(Opened { frames, meta, .. }) => {
                    self.link = Link::Open(frames);
                    Input::Opened(meta)
                }
                Err(error) => Input::Failed(error),
            }),
            Link::Open(frames) => Pin::new(frames).poll_next(cx).map(|next| match next {
                Some(Ok(frame)) => Input::Frame(frame),
                Some(Err(error)) => Input::Failed(error),
                None => Input::Eof,
            }),
        };
        let input = match polled {
            Poll::Ready(input) => input,
            Poll::Pending => loop {
                let Some(at) = due else {
                    self.timer = None;
                    return Poll::Pending;
                };
                // An earlier deadline replaces the timer; a later one waits it out, with no tick.
                self.timer.take_if(|(armed, _)| *armed > at);
                let (_, timer) = self
                    .timer
                    .get_or_insert_with(|| (at, Box::pin(clock.wait_until(at))));
                ready!(timer.as_mut().poll(cx));
                // A timer that fired before the clock read its deadline is armed again.
                if self.timer.take().is_some_and(|(armed, _)| armed == at) && clock.now() >= at {
                    break Input::Tick;
                }
            },
        };
        self.late = past.filter(|_| matches!(input, Input::Frame(_)));
        self.ticked = due.filter(|_| matches!(input, Input::Tick)).or(self.ticked);
        let last = matches!(input, Input::Eof | Input::Failed(_));
        let flow = self.machine.step(clock.now(), input, &mut self.tx);
        self.over = last || !matches!(flow, Ok(ControlFlow::Continue(())));
        Poll::Ready(flow.inspect_err(|_| self.abort()))
    }

    /// Abort the link and drop the timer: nothing more is read.
    pub fn abort(&mut self) {
        self.link = Link::Closed;
        self.timer = None;
    }

    /// The oldest event the machine emitted that was not taken yet.
    pub fn event(&mut self) -> Option<M::Event> {
        self.tx.take()
    }

    /// Abort the session, as dropping it does, and give the machine back.
    pub fn into_machine(self) -> M {
        self.machine
    }
}

#[cfg(test)]
mod tests;
