//! Two connections wired back to back in memory, the machines the tests run
//! on them, and a driver that polls a session on a manual clock only when it
//! was woken: by the wire, by a timer the test's clock reached, by a command,
//! or by the edge. A wake the edge owes and does not make leaves its session
//! unpolled, and the test that needed it fails.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::VecDeque;
use std::convert::Infallible;
use std::io;
use std::net::SocketAddr;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

use rig_core::ProviderError;
use rig_core::error::ResponseFault;
use rig_core::kit::Manual;
use rig_core::link::{Close, Lane, LaneEvent, Ordered, Protocol, Sole};
use rig_core::session::{Clock, Input, LinkSession, Machine, Tx};
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_webrtc::{
    Answer, Audio, Codec, Connection, Counters, Heard, Published, Sent, Socket, Subscribed, WebRtc,
};

impl Wires {
    /// Packets put on or taken off a wire so far.
    pub fn moved(&self) -> u64 {
        self.moved
    }

    /// Packets on their way to `side` that it has not read.
    pub fn waiting(&self, side: usize) -> usize {
        self.queues[side].len()
    }

    /// Put `packet` on the wire to `side`, and wake whoever waits to read there.
    fn push(&mut self, side: usize, packet: Vec<u8>) {
        self.queues[side].push_back(packet);
        let reader = self.readers[side].take().filter(|_| !self.quiet);
        reader.into_iter().for_each(Waker::wake);
    }

    /// Join the DTLS records on their way to `side` into one last datagram, and count them.
    pub fn join(&mut self, side: usize) -> usize {
        let dtls = |packet: &Vec<u8>| packet.first().is_some_and(|b| (20..64).contains(b));
        let (records, rest): (Vec<_>, Vec<_>) = self.queues[side].drain(..).partition(dtls);
        self.queues[side] = rest.into();
        self.queues[side].push_back(records.concat());
        records.len()
    }

    /// `count` datagrams to `side` that are no protocol of a peer connection.
    pub fn junk(&mut self, side: usize, count: usize) {
        (0..count).for_each(|_| self.push(side, vec![0xff; 8]));
    }
}

/// The wires between two sockets, and what a test does to them.
#[derive(Default)]
pub struct Wires {
    queues: [VecDeque<Vec<u8>>; 2],
    /// Who waits to read at each end.
    readers: [Option<Waker>; 2],
    moved: u64,
    /// Every send is refused, and every read fails.
    pub refuse: bool,
    pub broken: bool,
    /// A packet that arrives wakes nobody: the reader was not waiting on the socket.
    pub quiet: bool,
    /// Nothing sent arrives.
    pub cut: bool,
    /// Media packets the dialing side sent so far, and which of them vanish, counted from 1.
    pub media: u64,
    pub lose: Vec<u64>,
}

#[derive(Clone, Default)]
pub struct Net(Arc<Mutex<Wires>>);

impl Net {
    pub fn wires(&self) -> MutexGuard<'_, Wires> {
        self.0.lock().unwrap()
    }

    fn end(&self, side: usize) -> End {
        End(self.clone(), side)
    }
}

/// One end of the wires.
pub struct End(Net, usize);

fn address(side: usize) -> SocketAddr {
    ["10.0.0.1:5000", "10.0.0.2:5000"][side].parse().unwrap()
}

impl Socket for End {
    fn local(&self) -> SocketAddr {
        address(self.1)
    }

    fn poll_recv(
        &mut self,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<(usize, SocketAddr)>> {
        let mut wires = self.0.wires();
        if wires.broken {
            return Poll::Ready(Err(io::ErrorKind::ConnectionReset.into()));
        }
        let Some(packet) = wires.queues[self.1].pop_front() else {
            wires.readers[self.1] = Some(cx.waker().clone());
            return Poll::Pending;
        };
        wires.moved += 1;
        buf[..packet.len()].copy_from_slice(&packet);
        Poll::Ready(Ok((packet.len(), address(1 - self.1))))
    }

    fn send(&mut self, packet: &[u8], to: SocketAddr) -> io::Result<()> {
        let mut wires = self.0.wires();
        if wires.refuse {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        wires.moved += 1;
        // RTP, and not RTCP: version 2 with a payload type outside 64 to 95.
        let media = packet[0] >> 6 == 2 && !(64..96).contains(&(packet[1] & 0x7f));
        if media && self.1 == 0 {
            wires.media += 1;
        }
        let lost = media && self.1 == 0 && wires.lose.contains(&wires.media);
        if !wires.cut && !lost && to == address(1 - self.1) {
            wires.push(1 - self.1, packet.to_vec());
        }
        Ok(())
    }
}

/// Text frames on one lane: what a machine for a socket speaks.
pub enum Chat {}

impl Protocol for Chat {
    type Dial = Infallible;
    type Up = String;
    type Down = String;
    type Lane = Sole;
    type Mode = Ordered;

    fn size(frame: &String) -> usize {
        frame.len()
    }
}

pub enum Say {
    Text(String),
    /// A text the edge must take before the time, or never.
    Until(String, Duration),
    Close(Option<Close>),
}

/// Says what it is told and emits what it reads.
#[derive(Default)]
pub struct Talk {
    pub opened: bool,
    pub id: Option<String>,
}

impl Machine for Talk {
    type Link = Chat;
    type Command = Say;
    type Event = String;

    fn step(
        &mut self,
        _: Duration,
        input: Input<Say, Chat>,
        out: &mut Tx<Chat, String>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Opened(meta) => (self.opened, self.id) = (true, meta.request_id),
            Input::Command(Say::Text(text)) => out.send(Sole, text)?,
            Input::Command(Say::Until(text, until)) => out.send_until(Sole, text, until)?,
            Input::Command(Say::Close(status)) => out.close(status),
            Input::Frame(Sole, text) => out.emit(text)?,
            Input::Closed(None) => return Ok(ControlFlow::Break(())),
            Input::Closed(Some(status)) => {
                return Err(ProviderError::response(
                    ResponseFault::OutOfOrder,
                    status.reason,
                ));
            }
            Input::Failed(error) => return Err(error),
            Input::Datagram(_) | Input::Lane(..) | Input::Tick => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

pub enum Play {
    Frame(Audio),
    /// This lane is over: the next frame goes on a new one.
    Cut,
    /// The next frame goes on this lane, and the one before stays open.
    Lane(u64),
}

/// Publishes frames on one lane until it is cut.
#[derive(Default)]
pub struct Mic(u64);

impl Machine for Mic {
    type Link = Published;
    type Command = Play;
    type Event = Infallible;

    fn step(
        &mut self,
        _: Duration,
        input: Input<Play, Published>,
        out: &mut Tx<Published, Infallible>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Command(Play::Frame(frame)) => out.send(Sent(self.0), frame)?,
            Input::Command(Play::Cut) => {
                out.reset(Sent(self.0), 0)?;
                self.0 += 1;
            }
            Input::Command(Play::Lane(lane)) => self.0 = lane,
            Input::Lane(lane, LaneEvent::Stopped(_)) => out.reset(lane, 0)?,
            Input::Closed(None) => return Ok(ControlFlow::Break(())),
            Input::Closed(Some(status)) => {
                return Err(ProviderError::response(
                    ResponseFault::OutOfOrder,
                    status.reason,
                ));
            }
            Input::Failed(error) => return Err(error),
            Input::Opened(_)
            | Input::Frame(..)
            | Input::Datagram(_)
            | Input::Lane(..)
            | Input::Tick => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

/// The listener's cut: stop the lane being heard.
pub struct Cut;

/// Emits every frame with its lane, and stops the open lane when told.
pub struct Ear(Option<Heard>);

impl Default for Ear {
    fn default() -> Self {
        Self(Some(Heard::MAIN))
    }
}

impl Machine for Ear {
    type Link = Subscribed;
    type Command = Cut;
    type Event = (Heard, Audio);

    fn step(
        &mut self,
        _: Duration,
        input: Input<Cut, Subscribed>,
        out: &mut Tx<Subscribed, Self::Event>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Lane(lane, LaneEvent::Opened) => self.0 = Some(lane),
            Input::Frame(lane, frame) => out.emit((lane, frame))?,
            Input::Command(Cut) => {
                if let Some(lane) = self.0.take() {
                    out.stop(lane, 0)?;
                }
            }
            Input::Closed(None) => return Ok(ControlFlow::Break(())),
            Input::Closed(Some(status)) => {
                return Err(ProviderError::response(
                    ResponseFault::OutOfOrder,
                    status.reason,
                ));
            }
            Input::Failed(error) => return Err(error),
            Input::Opened(_) | Input::Datagram(_) | Input::Lane(..) | Input::Tick => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

/// The kit's manual clock, whose timers wake when the test moves it past them.
#[derive(Clone, Default)]
pub struct Time(Manual, Arc<Mutex<Vec<(Duration, Waker)>>>);

impl Time {
    /// Move the clock to `at`, and wake whoever waited for a time up to it.
    pub fn set(&self, at: Duration) {
        self.0.set(at);
        let mut waiting = self.1.lock().unwrap();
        let (due, later) = waiting.drain(..).partition(|(due, _)| *due <= at);
        *waiting = later;
        Vec::into_iter(due).for_each(|(_, waker)| waker.wake());
    }
}

impl Clock for Time {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        let (mut timer, waiting) = (self.0.wait_until(at), self.1.clone());
        Box::pin(std::future::poll_fn(move |cx| {
            let polled = timer.as_mut().poll(cx);
            if polled.is_pending() {
                waiting.lock().unwrap().push((at, cx.waker().clone()));
            }
            polled
        }))
    }
}

/// A session, how it ended, and the waker it is polled with. It is polled
/// when that waker was woken since its last poll, and not otherwise.
pub struct Seat<M: Machine> {
    pub session: LinkSession<M>,
    pub end: Option<Result<(), ProviderError>>,
    pub woken: Arc<Woken>,
    seen: Option<usize>,
}

impl<M: Machine> Seat<M> {
    pub fn new(session: LinkSession<M>) -> Self {
        let (woken, seen) = (Arc::default(), None);
        Self {
            session,
            end: None,
            woken,
            seen,
        }
    }

    /// Step the machine with `command` at `now`. The session's owner polls it next.
    pub fn tell(&mut self, now: Duration, command: M::Command) {
        let told = self.session.command(now, command).unwrap();
        assert!(told.is_continue(), "the session is over");
        self.wake();
    }

    /// Have the session polled next, woken or not.
    pub fn wake(&mut self) {
        self.seen = None;
    }

    /// Every event not taken yet.
    pub fn events(&mut self) -> Vec<M::Event> {
        std::iter::from_fn(|| self.session.event()).collect()
    }

    /// The edge's error the session ended with.
    pub fn failure(&self) -> &rig_webrtc::Error {
        match &self.end {
            Some(Err(error)) => cause(error).unwrap_or_else(|| panic!("not the edge's: {error}")),
            other => panic!(
                "the session did not fail: {:?}",
                other.as_ref().map(|end| end.is_ok())
            ),
        }
    }

    /// Whether the session ended in order.
    pub fn ended(&self) -> bool {
        matches!(self.end, Some(Ok(())))
    }
}

impl Seat<Mic> {
    /// Publish `count` frames of `codec` from the one that says `first`.
    pub fn play(&mut self, now: Duration, codec: Codec, first: u8, count: u8) {
        for frame in frames(codec, first, count) {
            self.tell(now, Play::Frame(frame));
        }
    }
}

/// Something a driver can turn.
pub trait Turns {
    /// Turn it until it waits, if it was woken since it last waited. Whether it was.
    fn poll(&mut self, clock: &Time) -> bool;
}

impl<M: Machine> Turns for Seat<M> {
    fn poll(&mut self, clock: &Time) -> bool {
        let woken = Some(self.woken.count());
        if self.end.is_some() || self.seen == woken {
            return false;
        }
        self.seen = woken;
        let waker = Waker::from(self.woken.clone());
        for _ in 0..1_000 {
            match self
                .session
                .poll_turn(&mut Context::from_waker(&waker), clock)
            {
                Poll::Pending => return true,
                Poll::Ready(Ok(ControlFlow::Continue(()))) => continue,
                Poll::Ready(Ok(ControlFlow::Break(()))) => self.end = Some(Ok(())),
                Poll::Ready(Err(error)) => self.end = Some(Err(error)),
            }
            return true;
        }
        panic!("the session never waits");
    }
}

/// Poll the `seats` that were woken, in rounds, until none is.
pub fn settle(clock: &Time, seats: &mut [&mut dyn Turns]) {
    for _ in 0..1_000 {
        if !seats
            .iter_mut()
            .fold(false, |any, seat| seat.poll(clock) | any)
        {
            return;
        }
    }
    panic!("the sessions never come to rest");
}

/// Let `time` pass: settle, move the clock to the next timer anyone holds, and again.
pub fn run(clock: &Time, seats: &mut [&mut dyn Turns], time: Duration) {
    let until = clock.now() + time;
    loop {
        settle(clock, seats);
        let now = clock.now();
        let next = clock.0.timers().into_iter().filter(|at| *at > now).min();
        match next.filter(|at| *at < until) {
            Some(next) => clock.set(next),
            None => break,
        }
    }
    clock.set(until);
    settle(clock, seats);
}

/// One side: the three sessions of its connection.
pub struct Side {
    pub talk: Seat<Talk>,
    pub mic: Seat<Mic>,
    pub ear: Seat<Ear>,
    pub codecs: Vec<Codec>,
    pub counters: Counters,
}

impl Side {
    pub fn of(connection: Connection) -> Self {
        let Connection {
            channel,
            publish,
            subscribe,
            codecs,
            counters,
            ..
        } = connection;
        Self {
            talk: Seat::new(LinkSession::new(Talk::default(), channel.opening())),
            mic: Seat::new(LinkSession::new(Mic::default(), publish.opening())),
            ear: Seat::new(LinkSession::new(Ear::default(), subscribe.opening())),
            codecs,
            counters,
        }
    }

    pub fn seats(&mut self) -> [&mut dyn Turns; 3] {
        [&mut self.talk, &mut self.mic, &mut self.ear]
    }
}

/// Two edges on one net and one clock, not yet connected.
pub fn edges() -> (Net, Time, WebRtc, WebRtc) {
    let (net, clock) = (Net::default(), Time::default());
    let edge = |side| WebRtc::new(net.end(side), clock.clone()).label("control");
    let (dialing, answering) = (edge(0), edge(1));
    (net, clock, dialing, answering)
}

/// `dialing` offers, `answering` answers with the id "call-7".
pub fn connect(
    dialing: WebRtc,
    answering: WebRtc,
) -> Result<(Connection, Connection), rig_webrtc::Error> {
    connect_through(dialing, answering, |sdp| sdp, |sdp| sdp)
}

/// As [`connect`], with the offer and the answer changed on their way by `offered` and `answered`.
pub fn connect_through(
    dialing: WebRtc,
    answering: WebRtc,
    offered: impl FnOnce(String) -> String,
    answered: impl FnOnce(String) -> String,
) -> Result<(Connection, Connection), rig_webrtc::Error> {
    let mut accepted = None;
    let dialed = futures::executor::block_on(dialing.dial(|offer| {
        let accepting = answering.accept(&offered(offer));
        async {
            let (connection, answer) = accepting?;
            accepted = Some(connection);
            Ok(Answer {
                sdp: answered(answer),
                id: Some("call-7".into()),
            })
        }
    }))?;
    Ok((dialed, accepted.unwrap()))
}

/// Two connected sides, `a` the one that dialed.
pub struct World {
    pub net: Net,
    pub clock: Time,
    pub a: Side,
    pub b: Side,
}

impl World {
    /// Two sides with the edges as they come.
    pub fn new() -> Self {
        Self::with(|dialing, answering| (dialing, answering))
    }

    /// Two sides whose edges `shape` changed first.
    pub fn with(shape: impl FnOnce(WebRtc, WebRtc) -> (WebRtc, WebRtc)) -> Self {
        let (net, clock, dialing, answering) = edges();
        let (dialing, answering) = shape(dialing, answering);
        let (a, b) = connect(dialing, answering).unwrap();
        let (a, b) = (Side::of(a), Side::of(b));
        Self { net, clock, a, b }
    }

    pub fn seats(&mut self) -> (&Time, [&mut dyn Turns; 6]) {
        let [a, b, c] = self.a.seats();
        let [d, e, f] = self.b.seats();
        (&self.clock, [a, b, c, d, e, f])
    }

    /// Turn every session until nothing moves.
    pub fn settle(&mut self) {
        let (clock, mut seats) = self.seats();
        settle(clock, &mut seats);
    }

    /// Turn every session while `time` passes.
    pub fn run(&mut self, time: Duration) {
        let (clock, mut seats) = self.seats();
        run(clock, &mut seats, time);
    }

    /// Turn every session until both data channels are open.
    pub fn up(mut self) -> Self {
        for _ in 0..100 {
            self.run(Duration::from_millis(50));
            if self.a.talk.session.machine().opened && self.b.talk.session.machine().opened {
                return self;
            }
        }
        panic!("the connection did not come up in five seconds of its clock");
    }
}

/// Close `session`, turning `others` meanwhile: how the close settled. The
/// close is polled again only once its waker was woken, and time moves only
/// while it was not.
pub fn close<M: Machine>(
    session: LinkSession<M>,
    clock: &Time,
    others: &mut [&mut dyn Turns],
) -> Result<M, ProviderError> {
    let mut closing = std::pin::pin!(session.close(clock));
    let woken = Arc::new(Woken::default());
    let (waker, mut seen) = (Waker::from(woken.clone()), None);
    // Ten seconds of the clock, 10 ms at a time, and as many polls it was woken for.
    for _ in 0..2_000 {
        if seen == Some(woken.count()) {
            run(clock, others, Duration::from_millis(10));
            continue;
        }
        seen = Some(woken.count());
        if let Poll::Ready(closed) = closing.as_mut().poll(&mut Context::from_waker(&waker)) {
            settle(clock, others);
            return closed;
        }
        settle(clock, others);
    }
    Err(ProviderError::response(
        ResponseFault::Missing,
        "the close did not settle",
    ))
}

/// The edge's own error inside the session's.
pub fn cause(error: &ProviderError) -> Option<&rig_webrtc::Error> {
    // The transport error an edge's failure is the source of.
    let ProviderError::Http(error) = error else {
        return None;
    };
    let mut source = Some(&**error as &(dyn std::error::Error + 'static));
    while let Some(error) = source {
        if let Some(found) = error.downcast_ref() {
            return Some(found);
        }
        source = error.source();
    }
    None
}

/// `count` frames of `codec`, 20 ms each, whose bytes say which frame they are, from `first`.
pub fn frames(codec: Codec, first: u8, count: u8) -> Vec<Audio> {
    let step = u64::from(codec.clock_rate() / 50);
    let frame = |at: u8| Audio::new(codec, u64::from(at) * step, vec![at; 160]);
    (first..first + count).map(frame).collect()
}

/// Which frames were heard, by the byte each is made of.
pub fn heard(events: &[(Heard, Audio)]) -> Vec<u8> {
    events.iter().map(|(_, frame)| frame.data[0]).collect()
}

/// A waker that counts its wakes.
#[derive(Default)]
pub struct Woken(AtomicUsize);

impl Woken {
    pub fn count(&self) -> usize {
        self.0.load(Relaxed)
    }
}

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Relaxed);
    }
}
