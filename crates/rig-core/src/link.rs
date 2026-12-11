//! Links: what one open connection is to a session. A link is a set of
//! lanes, each an ordered reliable stream that ends on its own, plus, in one
//! of two modes, unordered datagrams. A [`Protocol`] names the types of one
//! wire; a [`Link`] is the side of an open link an edge implements. Every
//! [`Wire`] is the one-lane protocol whose request went with the dial. The
//! lane lifecycle and what an edge owes a session are in the crate's
//! `CONTRACT.md`.
//!
//! ```
//! use rig_core::link::{Dir, Lane, Sole};
//!
//! assert_eq!(Sole::MAIN.dir(), Dir::Both);
//! ```

#![deny(
    clippy::arithmetic_side_effects,
    clippy::wildcard_enum_match_arm,
    unused_must_use
)]

use std::convert::Infallible;
use std::fmt::Debug;
use std::hash::Hash;
use std::marker::PhantomData;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use crate::error::{LinkError, ProviderError};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::Wire;

mod fold;
pub mod socket;

/// The types of one wire.
pub trait Protocol: 'static {
    /// What opens the link: an HTTP request, a handshake, a room or track dial.
    type Dial: WasmCompatSend + 'static;
    /// One frame sent, on any lane or as a datagram.
    type Up: WasmCompatSend + 'static;
    /// One frame read, on any lane or as a datagram.
    type Down: WasmCompatSend + 'static;
    /// The names of this wire's lanes. [`Sole`] when it has one.
    type Lane: Lane;
    /// [`Ordered`], or [`Datagrams`] when the wire also needs unordered, unreliable delivery.
    type Mode: LinkMode;

    /// The bytes `frame` takes on the wire, as near as the protocol knows. 0
    /// means "not counted": the frame adds nothing to a byte limit.
    fn size(_frame: &Self::Up) -> usize {
        0
    }
}

/// Every wire is the one-lane protocol whose request went with the dial.
impl<W: Wire> Protocol for W {
    type Dial = W::Payload;
    type Up = Infallible;
    type Down = W::Frame;
    type Lane = Sole;
    type Mode = Ordered;
}

/// The one-lane protocol that only reads frames `F`: what a plain reply's machine speaks.
pub struct Downlink<F>(PhantomData<fn(F)>);

impl<F: WasmCompatSend + 'static> Protocol for Downlink<F> {
    type Dial = Infallible;
    type Up = Infallible;
    type Down = F;
    type Lane = Sole;
    type Mode = Ordered;
}

/// A lane's name. A lane says order and loss, never meaning: meaning is in the frame.
pub trait Lane: Copy + Eq + Hash + Debug + WasmCompatSend + WasmCompatSync + 'static {
    /// The stream the dial opens. Every link has it.
    const MAIN: Self;

    /// Which way frames go on this lane at this endpoint. An edge with real
    /// streams opens a `Both` lane as a two-way stream and an `Up` lane as a
    /// one-way stream. A `Down` lane is opened only by the peer; sending on
    /// it is [`LinkError::WrongWay`].
    ///
    /// The two ends of a one-way lane say opposite things about it: the
    /// sender names it with a value that is `Up`, the reader with one that
    /// is `Down`, and the edge maps both to one wire id. `WrongWay` checks
    /// the direction only, not who may speak in the application.
    ///
    /// A `Both` name made at run time has one opener on an edge with real
    /// streams: the protocol says which side opens it.
    fn dir(self) -> Dir {
        Dir::Both
    }
}

/// The lane of a link that has one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Sole;

impl Lane for Sole {
    const MAIN: Self = Sole;
}

/// Which way a lane's frames go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dir {
    /// Both ends send.
    Both,
    /// Only this end sends.
    Up,
    /// Only the peer sends.
    Down,
}

mod sealed {
    pub trait Sealed {}
}

/// The two capability modes. Sealed: there are two.
pub trait LinkMode: sealed::Sealed + 'static {}

/// Lanes only.
pub enum Ordered {}
/// Lanes, and datagrams.
pub enum Datagrams {}

impl sealed::Sealed for Ordered {}
impl sealed::Sealed for Datagrams {}
impl LinkMode for Ordered {}
impl LinkMode for Datagrams {}

/// What happened to a lane, apart from its frames. Always a fact about the
/// peer or the transport.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LaneEvent {
    /// The peer opened it. It comes before any frame and any other event
    /// of the lane, and opens both halves a two-way lane has here.
    Opened,
    /// The peer finished it: every frame it sent on the lane was delivered.
    /// (QUIC FIN.)
    Finished,
    /// The peer aborted its sending side: frames may be missing. (QUIC
    /// RESET_STREAM.)
    Reset(u64),
    /// The peer wants no more frames on it. (QUIC STOP_SENDING.) Only this side's sending is
    /// over: the session has already dropped the frames queued for the lane,
    /// reliable ones too, and a finish not handed over yet. The sending
    /// half stays held, and every send on it is [`LinkError::Ended`], until
    /// the machine calls `finish` or `reset` on it. That lets it go and
    /// hands nothing to the edge, which answers the transport's stop
    /// itself. Do so in the step that gets this event: a
    /// machine that does not keeps one entry per stopped lane, and a
    /// `send(..)?` on the lane ends the session. A stop is stepped only for
    /// a sending half that is open or finishing.
    Stopped(u64),
}

/// How this side ends one lane. Never an inbound fact, so it is not [`LaneEvent`].
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    /// Finish the sending side after the frames the edge took.
    Finish,
    /// Abort the sending side now; the peer sees `Reset(code)`.
    Reset(u64),
    /// Ask the peer to stop sending; this side reads nothing more from the
    /// lane. This side's own sending on a two-way lane goes on.
    Stop(u64),
}

/// How a whole link ended, or is to end.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Close {
    /// The transport's close code.
    pub code: u64,
    /// The reason given with it; empty for none.
    pub reason: String,
}

impl Close {
    /// A close with `code` and `reason`.
    pub fn new(code: u64, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self { code, reason }
    }
}

/// What a folded link's sink is given.
pub enum Outgoing<U> {
    /// One frame, of whichever lane.
    Frame(U),
    /// A transport-level ping frame (for example a WebSocket ping). Sinks that
    /// carry no pings ignore it.
    Ping(bytes::Bytes),
    /// The close status to send, last, before the sink is closed. Sent only
    /// when the close was given one. A sink that cannot carry it
    /// returns [`LinkError::Unsupported`] before it writes that status or
    /// begins its close.
    Close(Close),
}

/// What an edge delivers.
pub enum Recv<D, L: Lane = Sole> {
    /// A frame of a lane, in that lane's order.
    Frame(L, D),
    /// A datagram.
    Datagram(D),
    /// Something happened to a lane, apart from its frames.
    Lane(L, LaneEvent),
    /// A transport-level pong frame answering a previous [`Outgoing::Ping`].
    Pong(bytes::Bytes),
    /// The peer closed the link in order, with its status when the
    /// transport has one. Nothing follows.
    Closed(Option<Close>),
}

/// The edge-facing side of a link with real lanes. Poll-based and
/// object-safe. Dropping it aborts: an edge that owns a connection closes
/// it with its abort code if a native close can still begin, and releases
/// one whose close already began as it is. One that shares a connection
/// resets every sending side and stops every reading side of this link. An
/// edge whose transport has no abort signal may write its transport's only
/// close, and documents that its peer cannot tell a drop from a close. It
/// spawns no task and does not sleep to do so.
pub trait Link<D, U, L: Lane = Sole>: WasmCompatSend + 'static {
    /// The next thing the link has. Never held back by any send. After
    /// `Closed` or an error it is not polled again. A lane the peer opened
    /// is announced with `Opened` before its first frame and before any
    /// other event of it; a stream that ended before its name was known is
    /// the edge's to discard. On an edge with real streams, the peer's
    /// stream for a two-way name this side's stream holds is an error,
    /// never a second stream under that name. The session steps
    /// its machine only with what a lane's state allows, so an edge filters
    /// nothing: what it still delivers for a lane's receiving half after
    /// `end(lane, Stop(_))` is dropped by the session. A peer's `Stopped`
    /// for that lane is about its sending half, which that stop does not change.
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<D, L>, ProviderError>>;

    /// `Ready` when the edge has passed on to its transport every frame it
    /// took for `lane` before, and can take one more. Opens the lane on first
    /// use, as `lane.dir()` says. `Pending` for one lane says nothing about
    /// another. Readiness is "can take one more frame for this lane", no
    /// more: on `Pending` the frame offered stays with the caller, and a
    /// frame the edge took before and has not flushed is the edge's until
    /// `poll_flush`. `Ready` allows one `start_send` for that lane, at once
    /// or not at all.
    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        lane: L,
    ) -> Poll<Result<(), ProviderError>>;

    /// Whether `poll_recv` has a frame, a datagram or a lane event to give
    /// now. Asked when `poll_ready` refused: an edge that learns of its
    /// connection's end before its session read what came before it says
    /// so, and a session that reads again reads that first.
    fn holds(&self) -> bool {
        false
    }

    /// Take one frame after `Ready`. Taken is committed to the transport,
    /// not delivered. An error is not a hand-over, and fails the link.
    fn start_send(self: Pin<&mut Self>, lane: L, frame: U) -> Result<(), ProviderError>;

    /// End one half of a lane, once: the session asks only for a half it
    /// holds as open. `Finish`: the sending half, after the frames taken.
    /// `Reset`: the sending half, now, discarding them. `Stop`: the
    /// receiving half; tell the peer and free what the edge holds for it. A
    /// half whose stream the edge has not got yet (its frames were dropped
    /// before any was taken, or it is still opening) is ended when it has
    /// it, or by doing nothing. What the transport cannot do (a code too
    /// large for it) is [`LinkError::Unsupported`], never `Ok`.
    /// On a transport that has no lane ends on the wire (a track or a data
    /// channel of a peer connection), an end the edge can make on its own
    /// side alone is `Ok` and local, and its documentation says the peer
    /// is not told.
    ///
    /// No call here answers a peer's stop: the edge does that itself, as
    /// the crate's `CONTRACT.md` says, during a close too. It does not
    /// reset a stream for this side after `Finish`.
    fn end(self: Pin<&mut Self>, lane: L, how: End) -> Result<(), ProviderError>;

    /// Push taken frames towards the wire. The session polls it every turn
    /// and waits for it only in `close`.
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>>;

    /// Queue one transport-level ping frame (`payload`), when the transport
    /// supports pings (for example WebSocket). Returns `Ok(true)` once queued,
    /// `Ok(false)` when unsupported or the link is closing.
    fn poll_ping(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        _payload: bytes::Bytes,
    ) -> Poll<Result<bool, ProviderError>> {
        Poll::Ready(Ok(false))
    }

    /// Finish every lane, send `close`, and resolve when the transport's
    /// orderly shutdown has settled (FIN acknowledged, close capsule sent,
    /// closing handshake done). A status the transport cannot carry is
    /// [`LinkError::Unsupported`] before that status is sent or the
    /// shutdown begins, never truncated; frames and lane ends handed over
    /// before may have gone. On a connection the peer's close has ended
    /// nothing more can be sent: the shutdown is local, `Ok` with `None`
    /// and nothing owed, an error otherwise. The session
    /// bounds the wait with its clock and drops the link at the bound;
    /// what was already sent cannot be taken back.
    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>>;
}

/// A link that also has datagrams.
pub trait DatagramLink<D, U, L: Lane = Sole>: Link<D, U, L> {
    /// Hand over one datagram. Never waits. `Taken`: the edge will send it
    /// and will not evict it to make room for a later one. `Dropped`: the
    /// edge refused it (no room, too large), which is ordinary loss. An edge
    /// refuses rather than letting its stack evict something it already
    /// took: it makes one admission attempt that cannot evict. A room query
    /// followed by a send that may evict is not one. An error is a failure
    /// of the link, never a way to
    /// say "lost".
    fn datagram(self: Pin<&mut Self>, frame: U) -> Result<Sent, ProviderError>;
}

/// Whether an edge took a datagram.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sent {
    /// The edge will send it.
    Taken,
    /// The edge refused it: ordinary loss.
    Dropped,
}

/// A link behind one pointer, in either mode.
pub(crate) enum Boxed<D, U, L: Lane> {
    Lanes(Pin<Box<dyn Link<D, U, L>>>),
    Datagrams(Pin<Box<dyn DatagramLink<D, U, L>>>),
}

impl<D: 'static, U: 'static, L: Lane> Boxed<D, U, L> {
    pub(crate) fn link(&mut self) -> Pin<&mut dyn Link<D, U, L>> {
        match self {
            Self::Lanes(link) => link.as_mut(),
            Self::Datagrams(link) => link.as_mut(),
        }
    }

    /// Hand over one datagram. A link without datagrams is reached by no
    /// protocol that has the call, and refuses.
    pub(crate) fn datagram(&mut self, frame: U) -> Result<Sent, ProviderError> {
        match self {
            Self::Lanes(_) => {
                Err(LinkError::unsupported("datagrams on a link without them").into())
            }
            Self::Datagrams(link) => link.as_mut().datagram(frame),
        }
    }
}

/// One ordered reliable stream both ways, as a link: every lane is folded
/// onto the sink, one frame at a time, and every frame read arrives as the
/// stream delivers it. Its only lane end is `Finish` of the main lane: the
/// next flush that returns begins to close the sink, and reading goes on. What each call
/// does with the sink is decided by [`fold::Up::on`], and whether the
/// stream is polled by [`fold::Down`]; this type does it.
pub(crate) struct Folded<Up, Down> {
    up: Pin<Box<Up>>,
    down: Pin<Box<Down>>,
    side: fold::Up,
    read: fold::Down,
}

fn unsupported<L: Lane>(lane: L, what: &'static str) -> ProviderError {
    LinkError::unsupported_on(lane, what).into()
}

impl<Up, Down> Folded<Up, Down> {
    pub(crate) fn new(up: Up, down: Down) -> Self {
        Self {
            up: Box::pin(up),
            down: Box::pin(down),
            side: fold::Up::Open { unflushed: false },
            read: fold::Down::OPEN,
        }
    }

    /// Poll the stream, the one place that does, and record its end: its
    /// own, the peer's close, or an error.
    fn next<D, L: Lane>(&mut self, cx: &mut Context<'_>) -> Poll<Result<Recv<D, L>, ProviderError>>
    where
        Down: futures::Stream<Item = Result<Recv<D, L>, ProviderError>>,
    {
        let next = ready!(self.down.as_mut().poll_next(cx)).unwrap_or(Ok(Recv::Closed(None)));
        match &next {
            Ok(Recv::Closed(_)) | Err(_) => self.read = self.read.ended(),
            Ok(Recv::Frame(..) | Recv::Datagram(_) | Recv::Lane(..) | Recv::Pong(_)) => {}
        }
        Poll::Ready(next)
    }

    /// Ask the sending side what to do, and keep the state it gives.
    fn ask(&mut self, ask: fold::Ask) -> fold::Do {
        let (side, act) = self.side.on(ask);
        self.side = side;
        act
    }

    /// What the sink returned. A sink that failed is asked nothing more.
    fn sink<T>(&mut self, did: Result<T, ProviderError>) -> Result<T, ProviderError> {
        if did.is_err() {
            self.ask(fold::Ask::Failed);
        }
        did
    }

    /// One call of the link: each step [`fold::Up::on`] names is done on
    /// the sink and reported back, until the call is done or the sink is
    /// pending. `close` is the status of a close.
    fn drive<D, U, L>(
        &mut self,
        cx: &mut Context<'_>,
        call: fold::Call,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>>
    where
        L: Lane,
        Up: futures::Sink<Outgoing<U>, Error = ProviderError>,
        Down: futures::Stream<Item = Result<Recv<D, L>, ProviderError>>,
    {
        let mut act = self.ask(fold::Ask::Call(call));
        loop {
            let did = match act {
                fold::Do::Refuse(what) => return Poll::Ready(Err(unsupported(L::MAIN, what))),
                fold::Do::Done => return Poll::Ready(Ok(())),
                fold::Do::Ready => {
                    let ready = ready!(self.up.as_mut().poll_ready(cx));
                    return Poll::Ready(self.sink(ready));
                }
                fold::Do::Flush => {
                    let flushed = ready!(self.up.as_mut().poll_flush(cx));
                    self.sink(flushed)?;
                    fold::Ask::Flushed(call)
                }
                fold::Do::Status => {
                    let Some(close) = close else {
                        let what = "a close status that was not given";
                        return Poll::Ready(Err(unsupported(L::MAIN, what)));
                    };
                    let ready = ready!(self.up.as_mut().poll_ready(cx));
                    self.sink(ready)?;
                    let sent = self.up.as_mut().start_send(Outgoing::Close(close.clone()));
                    self.sink(sent)?;
                    fold::Ask::StatusTaken
                }
                fold::Do::Shut => {
                    let shut = ready!(self.up.as_mut().poll_close(cx));
                    self.sink(shut)?;
                    fold::Ask::Shut(call)
                }
                fold::Do::Push => {
                    let Poll::Ready(shut) = self.up.as_mut().poll_close(cx) else {
                        return Poll::Ready(Ok(()));
                    };
                    self.sink(shut)?;
                    fold::Ask::Shut(call)
                }
                fold::Do::Drain => break,
            };
            act = self.ask(did);
        }
        // Settled when the peer's side ended too: its close, or the stream's
        // end. Frames read meanwhile are discarded; a read error is the close's.
        // A peer that never stops sending must not keep this poll: the caller's bound is
        // checked between polls.
        let (read, mut drain) = self.read.drain();
        self.read = read;
        loop {
            match drain {
                fold::Drain::Settled => return Poll::Ready(Ok(())),
                fold::Drain::Yield => {
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                fold::Drain::Poll => {}
            }
            (self.read, drain) = match ready!(self.next::<D, L>(cx))? {
                Recv::Closed(_) => self.read.drain(),
                Recv::Frame(..) | Recv::Datagram(_) | Recv::Lane(..) | Recv::Pong(_) => {
                    self.read.discarded()
                }
            };
        }
    }
}

impl<D, U, L, Up, Down> Link<D, U, L> for Folded<Up, Down>
where
    L: Lane,
    Up: futures::Sink<Outgoing<U>, Error = ProviderError> + WasmCompatSend + 'static,
    Down: futures::Stream<Item = Result<Recv<D, L>, ProviderError>> + WasmCompatSend + 'static,
{
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<D, L>, ProviderError>> {
        let this = self.get_mut();
        // A stream that ended is not polled again, by a later close either.
        if let Err(what) = this.read.reads() {
            return Poll::Ready(Err(unsupported(L::MAIN, what)));
        }
        this.next(cx)
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        _lane: L,
    ) -> Poll<Result<(), ProviderError>> {
        self.get_mut().drive::<D, U, L>(cx, fold::Call::Offer, None)
    }

    fn start_send(self: Pin<&mut Self>, _lane: L, frame: U) -> Result<(), ProviderError> {
        let this = self.get_mut();
        if let fold::Do::Refuse(what) = this.ask(fold::Ask::Frame) {
            return Err(unsupported(L::MAIN, what));
        }
        let sent = this.up.as_mut().start_send(Outgoing::Frame(frame));
        this.sink(sent)
    }

    fn end(self: Pin<&mut Self>, lane: L, how: End) -> Result<(), ProviderError> {
        let main = lane == L::MAIN;
        if let fold::Do::Refuse(what) = self.get_mut().ask(fold::Ask::End { main, how }) {
            return Err(unsupported(lane, what));
        }
        Ok(())
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.get_mut().drive::<D, U, L>(cx, fold::Call::Flush, None)
    }

    fn poll_ping(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        payload: bytes::Bytes,
    ) -> Poll<Result<bool, ProviderError>> {
        let this = self.get_mut();
        match this.side {
            fold::Up::Open { unflushed: true } => {
                ready!(this.drive::<D, U, L>(cx, fold::Call::Flush, None))?;
            }
            fold::Up::Open { unflushed: false } => {}
            fold::Up::Owed { .. }
            | fold::Up::Finishing
            | fold::Up::Shutting(_)
            | fold::Up::Closed(_)
            | fold::Up::Dropped => return Poll::Ready(Ok(false)),
        }
        let ready = ready!(this.up.as_mut().poll_ready(cx));
        this.sink(ready)?;
        if let fold::Do::Refuse(_) = this.ask(fold::Ask::Frame) {
            return Poll::Ready(Ok(false));
        }
        let sent = this.up.as_mut().start_send(Outgoing::Ping(payload));
        this.sink(sent)?;
        Poll::Ready(Ok(true))
    }

    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        let status = close.is_some();
        self.get_mut()
            .drive::<D, U, L>(cx, fold::Call::Close { status }, close)
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
