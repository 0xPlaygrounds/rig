//! The stack and its one door. The stack is sans-I/O and has one rule: after
//! anything changes it, everything it has to say is taken before the next
//! change. [`Stack::act`] is the only way to it, and drains after every
//! change, so no caller can skip the drain.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::task::{Context, Poll};
use std::time::Instant;

use str0m::channel::{ChannelConfig, ChannelId, Reliability::Reliable};
use str0m::media::Mid;
use str0m::net::{Protocol, Receive};
use str0m::{Event, IceConnectionState, Input, Output, Rtc, RtcError};

use super::net::Socket;
use crate::{Audio, Codec, Error};

/// What a connection dropped, for its owner to read. A clone reads the same counts.
#[derive(Clone, Debug)]
pub struct Counters(Arc<Counts>);

#[derive(Default, Debug)]
struct Counts {
    unread: AtomicU64,
    unsent: AtomicU64,
}

impl Counters {
    /// Audio frames read from the track and dropped at the edge's cap because
    /// the subscribed track's session did not take them.
    pub fn unread(&self) -> u64 {
        self.0.unread.load(Relaxed)
    }

    /// Packets the socket refused. Each is a packet lost on the way.
    pub fn unsent(&self) -> u64 {
        self.0.unsent.load(Relaxed)
    }
}

/// What the stack told the edge and no link has taken yet.
pub(crate) struct State {
    /// The audio track's media line, once known.
    pub(crate) mid: Option<Mid>,
    /// The data channel, once known.
    pub(crate) channel: Option<ChannelId>,
    /// The data channel is open.
    pub(crate) open: bool,
    /// The data channel closed and the connection did not.
    pub(crate) shut: bool,
    /// A message was written to the data channel, and the channel has not
    /// been seen with everything acknowledged since.
    pub(crate) owed: bool,
    /// ICE and DTLS are up.
    pub(crate) connected: bool,
    /// The connection ended, by the peer's close or this side's.
    pub(crate) ended: bool,
    /// The connection failed: every link's next call gets this.
    pub(crate) failed: Option<Error>,
    /// Messages of the data channel its link has not taken, and their bytes.
    pub(crate) messages: VecDeque<String>,
    bytes: usize,
    /// Frames of the track its link has not taken.
    pub(crate) audio: VecDeque<Audio>,
    /// The frames before the next one read were dropped here.
    gap: bool,
    /// The subscribed track's link is gone: no frame is kept for it.
    deaf: bool,
    /// How many unread frames and unread bytes of messages are kept.
    caps: (usize, usize),
    /// Counts up at each thing a link may be waiting for.
    pub(crate) news: u64,
    pub(crate) counters: Counters,
}

impl State {
    pub(crate) fn new(frames: usize, bytes: usize) -> Self {
        Self {
            mid: None,
            channel: None,
            open: false,
            shut: false,
            owed: false,
            connected: false,
            ended: false,
            failed: None,
            messages: VecDeque::new(),
            bytes: 0,
            audio: VecDeque::new(),
            gap: false,
            deaf: false,
            caps: (frames.max(1), bytes.max(1)),
            news: 0,
            counters: Counters(Arc::default()),
        }
    }

    /// Record that something a link may wait for happened.
    pub(crate) fn note(&mut self) {
        self.news = self.news.wrapping_add(1);
    }

    /// Fail the connection, once: the first failure is the one every link gets.
    pub(crate) fn fail(&mut self, error: Error) {
        self.failed.get_or_insert(error);
        self.note();
    }

    /// `answer`, unless the connection failed, and then its first failure.
    /// Every call of every link is answered through here.
    pub(crate) fn unless_failed<T>(&self, answer: Result<T, Error>) -> Result<T, Error> {
        self.failed.clone().map_or(answer, Err)
    }

    /// The next unread message, for the data channel's link.
    pub(crate) fn message(&mut self) -> Option<String> {
        let text = self.messages.pop_front()?;
        self.bytes = self.bytes.saturating_sub(text.len().max(1));
        Some(text)
    }

    /// Drop every frame held: this side stopped listening to them.
    pub(crate) fn discard(&mut self) {
        self.audio.clear();
        self.gap = false;
    }

    /// Drop every frame held and keep none from here on: nobody can read them.
    pub(crate) fn deafen(&mut self) {
        self.deaf = true;
        self.discard();
    }

    fn on(&mut self, event: Event) {
        match event {
            Event::Connected => self.connected = true,
            Event::IceConnectionStateChange(IceConnectionState::Disconnected) => {
                return self.fail(Error::Lost);
            }
            Event::ChannelOpen(id, _) if self.channel.is_none_or(|ours| ours == id) => {
                (self.channel, self.open) = (Some(id), true);
            }
            Event::ChannelData(data) if Some(data.id) == self.channel => {
                let Ok(text) = String::from_utf8(data.data) else {
                    return self.fail(Error::NotText);
                };
                // An empty message is held too: it counts as one byte.
                self.bytes = self.bytes.saturating_add(text.len().max(1));
                if self.bytes > self.caps.1 {
                    return self.fail(Error::Unread(self.caps.1));
                }
                self.messages.push_back(text);
            }
            Event::ChannelClose(id) if Some(id) == self.channel => self.shut = true,
            Event::ChannelBufferedAmountLow(_) => {}
            Event::MediaData(data) if Some(data.mid) == self.mid && !self.deaf => {
                // Only the three codecs of this crate are ever offered or answered.
                let Some(codec) = Codec::of(data.params.spec().codec) else {
                    return;
                };
                let after_loss = !data.contiguous || std::mem::take(&mut self.gap);
                let spurt = data.audio_start_of_talk_spurt;
                let (time, data) = (data.time.numer(), data.data.to_vec());
                self.audio.push_back(Audio {
                    codec,
                    time,
                    data,
                    after_loss,
                    spurt,
                });
                while self.audio.len() > self.caps.0 {
                    self.audio.pop_front();
                    self.counters.0.unread.fetch_add(1, Relaxed);
                    match self.audio.front_mut() {
                        Some(next) => next.after_loss = true,
                        None => self.gap = true,
                    }
                }
            }
            Event::Closed => self.ended = true,
            _ => return,
        }
        self.note();
    }
}

/// The stack, its socket, and what it told the edge.
pub(crate) struct Stack {
    rtc: Rtc,
    socket: Box<dyn Socket>,
    local: SocketAddr,
    /// When the stack next wants the time, as of the last drain.
    deadline: Instant,
    buf: Vec<u8>,
    pub(crate) state: State,
}

impl Stack {
    /// A stack that wants the time at once: its first tick starts it.
    pub(crate) fn new(rtc: Rtc, socket: Box<dyn Socket>, state: State, now: Instant) -> Self {
        let (local, buf) = (socket.local(), vec![0; 2_000]);
        Self {
            rtc,
            socket,
            local,
            deadline: now,
            buf,
            state,
        }
    }

    /// Change the stack with `change`, then take everything it has to say:
    /// packets go to the socket, events to [`State`], and its next deadline
    /// is kept. The drain runs whether or not the change succeeded, and an
    /// error of either fails the connection for every link.
    pub(crate) fn act<T>(
        &mut self,
        change: impl FnOnce(&mut Rtc) -> Result<T, RtcError>,
    ) -> Result<T, Error> {
        let changed = change(&mut self.rtc).map_err(Error::stack);
        let drained = self.drain();
        let done = changed.and_then(|done| drained.map(|()| done));
        if let Err(error) = &done {
            self.state.fail(error.clone());
        }
        done
    }

    fn drain(&mut self) -> Result<(), Error> {
        loop {
            match self.rtc.poll_output().map_err(Error::stack)? {
                Output::Timeout(at) => {
                    self.deadline = at;
                    return Ok(());
                }
                Output::Transmit(packet) => {
                    let sent = self.socket.send(&packet.contents, packet.destination);
                    if sent.is_err() {
                        self.state.counters.0.unsent.fetch_add(1, Relaxed);
                    }
                }
                Output::Event(Event::ChannelOpen(id, _)) if !self.carries(id) => {
                    self.state.fail(Error::Unreliable);
                }
                Output::Event(event) => self.state.on(event),
            }
        }
    }

    /// Whether channel `id`, just opened, can be a link: it is not the
    /// connection's, or the stack knows it as ordered and fully reliable.
    fn carries(&mut self, id: ChannelId) -> bool {
        let channel = self.rtc.channel(id);
        let config = channel.as_ref().and_then(|channel| channel.config());
        let whole = |config: &ChannelConfig| config.ordered && config.reliability == Reliable;
        self.state.channel.is_some_and(|ours| ours != id) || config.is_some_and(whole)
    }

    /// Read one datagram, if the socket has one, and give it to the stack.
    pub(crate) fn receive(
        &mut self,
        cx: &mut Context<'_>,
        now: Instant,
    ) -> Poll<Result<(), Error>> {
        let mut buf = std::mem::take(&mut self.buf);
        let read = self.socket.poll_recv(cx, &mut buf);
        let taken = read.map(|read| {
            let (len, source) = read.map_err(|error| Error::Socket(Arc::new(error)))?;
            // A datagram that is none of the stack's protocols is not this connection's.
            let Some(contents) = buf.get(..len).and_then(|bytes| bytes.try_into().ok()) else {
                return Ok(());
            };
            let (proto, destination) = (Protocol::Udp, self.local);
            let packet = Receive {
                proto,
                source,
                destination,
                contents,
            };
            let taken = self.act(|rtc| rtc.handle_input(Input::Receive(now, packet)));
            // Whether the channel still owes is asked while it can be: after its end it cannot.
            if let Some(mut channel) = self.state.channel.and_then(|id| self.rtc.channel(id)) {
                self.state.owed &= channel.buffered_amount() > 0;
            }
            taken
        });
        self.buf = buf;
        taken
    }

    /// Tell the stack the time.
    pub(crate) fn tick(&mut self, now: Instant) -> Result<(), Error> {
        self.act(|rtc| rtc.handle_input(Input::Timeout(now)))
    }

    /// When the stack next wants [`Self::tick`].
    pub(crate) fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Whether the stack still has anything to do: false once it closed.
    pub(crate) fn alive(&self) -> bool {
        self.rtc.is_alive()
    }
}

#[cfg(test)]
pub(crate) mod tests;
