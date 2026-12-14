//! The three links of a connection. Each drives the shared connection when
//! its session polls it, and takes only what is its own.

use std::convert::Infallible;
use std::future::poll_fn;
use std::marker::PhantomData;
use std::pin::Pin;
use std::task::{Context, Poll};

use rig_core::ProviderError;
use rig_core::driver::{Opened, Opening};
use rig_core::error::LinkError;
use rig_core::link::{Close, Dir, End, Lane, Link, Recv};

use super::peer::Shared;
use crate::{Audio, Error, Heard, Sent};

fn refuse<T>(lane: impl Lane, what: &'static str) -> Result<T, ProviderError> {
    Err(LinkError::unsupported_on(lane, what).into())
}

/// A close carries no status on a peer connection.
fn plain(close: Option<&Close>) -> Result<(), ProviderError> {
    match close {
        Some(_) => Err(LinkError::unsupported("a close status on a peer connection").into()),
        None => Ok(()),
    }
}

/// The data channel, and the owner of the connection: closing its link
/// closes the connection, and dropping it, as a link or before, writes the
/// connection's close to the socket without waiting. The peer cannot tell
/// that drop from a close.
pub struct Channel {
    shared: Shared,
    id: Option<String>,
}

impl Channel {
    pub(crate) fn new(shared: Shared, id: Option<String>) -> Self {
        Self { shared, id }
    }

    /// The channel as a link of text messages, open once ICE, DTLS and SCTP
    /// are up and the channel is. Every lane is the one channel, so a
    /// machine written for a socket's text frames runs on it as it is: `L`
    /// is a lane type whose main lane goes both ways, and any other fails
    /// the opening as `Unsupported`. The link's request id is the id the
    /// answer came with, when that is not empty.
    pub fn opening<L: Lane>(self) -> Opening<String, String, L> {
        Opening::new(async move {
            if L::MAIN.dir() != Dir::Both {
                return refuse(L::MAIN, "a data channel on a lane that goes one way");
            }
            // One drive can see the channel open and then close: the close
            // wins, unless the channel holds messages its reader takes first.
            let opened = |cx: &mut Context<'_>| {
                self.shared.poll(cx, |peer| match &peer.stack.state {
                    state if state.open && !state.messages.is_empty() => Poll::Ready(Ok(())),
                    state if state.ended || state.shut => Poll::Ready(Err(Error::Closed)),
                    state if state.open => Poll::Ready(Ok(())),
                    _ => Poll::Pending,
                })
            };
            poll_fn(opened).await?;
            let id = self.id.clone();
            let link = ChannelLink(self, PhantomData::<fn(L)>);
            Ok(Opened::link(link).with_request_id(id))
        })
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        // A close that fails here has no caller: it fails the connection for the tracks.
        self.shared.with(|peer| {
            if let Err(error) = peer.close() {
                peer.stack.state.fail(error);
            }
        });
    }
}

struct ChannelLink<L>(Channel, PhantomData<fn(L)>);

impl<L: Lane> Link<String, String, L> for ChannelLink<L> {
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<String, L>, ProviderError>> {
        self.0.shared.poll(cx, |peer| {
            let state = &mut peer.stack.state;
            match state.message() {
                Some(text) => Poll::Ready(Ok(Recv::Frame(L::MAIN, text))),
                None if state.ended || state.shut => Poll::Ready(Ok(Recv::Closed(None))),
                None => Poll::Pending,
            }
        })
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        _lane: L,
    ) -> Poll<Result<(), ProviderError>> {
        self.0.shared.poll(cx, |peer| {
            if peer.stack.state.ended || peer.stack.state.shut {
                return Poll::Ready(Err(Error::Closed));
            }
            match peer.roomy() {
                Ok(true) => Poll::Ready(Ok(())),
                // Woken when the stack reports the buffer low again.
                Ok(false) => Poll::Pending,
                Err(error) => Poll::Ready(Err(error)),
            }
        })
    }

    /// The messages read before the connection's end are the session's before that end is.
    fn holds(&self) -> bool {
        self.0.shared.with(|peer| {
            let state = &peer.stack.state;
            state.failed.is_none() && !state.messages.is_empty()
        })
    }

    fn start_send(self: Pin<&mut Self>, lane: L, frame: String) -> Result<(), ProviderError> {
        self.0.shared.sound()?;
        // The stack gives an empty message its place in the order and sends nothing.
        if frame.is_empty() {
            return refuse(lane, "an empty message on a data channel");
        }
        self.0.shared.ask(|peer| peer.say(&frame))
    }

    fn end(self: Pin<&mut Self>, lane: L, how: End) -> Result<(), ProviderError> {
        self.0.shared.sound()?;
        match how {
            // A data channel has no half-close: a finish sends nothing.
            End::Finish => Ok(()),
            _ => refuse(lane, "a reset or a stop on a data channel"),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.0.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }

    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        self.0.shared.sound()?;
        plain(close)?;
        self.0.shared.poll(cx, |peer| {
            // The close cuts what is on its way: every message taken goes first.
            if !peer.delivered()? {
                return Poll::Pending;
            }
            peer.close()?;
            match peer.stack.alive() {
                true => Poll::Pending,
                false => Poll::Ready(Ok(())),
            }
        })
    }
}

/// The audio track this side sends on.
pub struct Publish {
    shared: Shared,
    /// The lane last sent on: a frame on another starts a talk spurt.
    lane: Option<Sent>,
}

impl Publish {
    pub(crate) fn new(shared: Shared) -> Self {
        Self { shared, lane: None }
    }

    /// The track as a link, open at once. A frame is taken only once ICE and
    /// DTLS are up: until then it waits in the session, where it may expire.
    pub fn opening(self) -> Opening<Infallible, Audio, Sent> {
        Opening::ready(Opened::link(self))
    }
}

impl Link<Infallible, Audio, Sent> for Publish {
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<Infallible, Sent>, ProviderError>> {
        self.shared.poll(cx, |peer| match peer.stack.state.ended {
            true => Poll::Ready(Ok(Recv::Closed(None))),
            false => Poll::Pending,
        })
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        _lane: Sent,
    ) -> Poll<Result<(), ProviderError>> {
        self.shared.poll(cx, |peer| match &peer.stack.state {
            state if state.ended => Poll::Ready(Err(Error::Closed)),
            // The stack drops media written before this in silence.
            state if state.connected => Poll::Ready(Ok(())),
            _ => Poll::Pending,
        })
    }

    fn start_send(self: Pin<&mut Self>, lane: Sent, frame: Audio) -> Result<(), ProviderError> {
        let this = self.get_mut();
        let first = this.lane.replace(lane) != Some(lane);
        this.shared.ask(|peer| peer.play(frame, first))
    }

    fn end(self: Pin<&mut Self>, lane: Sent, how: End) -> Result<(), ProviderError> {
        self.shared.sound()?;
        match how {
            // Neither reaches the peer: a packet sent is sent, and the track goes on.
            End::Finish | End::Reset(_) => Ok(()),
            _ => refuse(lane, "a stop on a published track"),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }

    /// A track ends only with its connection: the link is let go of locally.
    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        self.shared.sound()?;
        plain(close)?;
        self.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }
}

/// The audio track this side reads.
pub struct Subscribe {
    shared: Shared,
    /// The lane frames are delivered on, and whether it was announced.
    lane: Heard,
    announced: bool,
}

impl Subscribe {
    pub(crate) fn new(shared: Shared) -> Self {
        let (lane, announced) = (Heard::MAIN, true);
        Self {
            shared,
            lane,
            announced,
        }
    }

    /// The track as a link, open at once.
    pub fn opening(self) -> Opening<Audio, Infallible, Heard> {
        Opening::ready(Opened::link(self))
    }
}

impl Drop for Subscribe {
    /// Nobody can read the track any more: what the edge held for it goes,
    /// and nothing more is kept. The connection stays.
    fn drop(&mut self) {
        self.shared.with(|peer| peer.stack.state.deafen());
    }
}

impl Link<Audio, Infallible, Heard> for Subscribe {
    fn poll_recv(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<Audio, Heard>, ProviderError>> {
        let this = self.get_mut();
        this.shared.poll(cx, |peer| {
            let state = &mut peer.stack.state;
            if !state.audio.is_empty() && !std::mem::replace(&mut this.announced, true) {
                return Poll::Ready(Ok(Recv::Lane(this.lane, rig_core::link::LaneEvent::Opened)));
            }
            match state.audio.pop_front() {
                Some(frame) => Poll::Ready(Ok(Recv::Frame(this.lane, frame))),
                None if state.ended => Poll::Ready(Ok(Recv::Closed(None))),
                None => Poll::Pending,
            }
        })
    }

    fn poll_ready(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        _lane: Heard,
    ) -> Poll<Result<(), ProviderError>> {
        self.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }

    fn start_send(
        self: Pin<&mut Self>,
        _lane: Heard,
        frame: Infallible,
    ) -> Result<(), ProviderError> {
        match frame {}
    }

    fn end(self: Pin<&mut Self>, lane: Heard, how: End) -> Result<(), ProviderError> {
        let this = self.get_mut();
        this.shared.sound()?;
        match how {
            // The peer cannot be told. What the edge holds is dropped, and
            // what arrives from here on is the next lane's.
            End::Stop(_) if lane == this.lane => {
                let next = lane.0.checked_add(1).ok_or(Error::Lanes)?;
                (this.lane, this.announced) = (Heard(next), false);
                this.shared.with(|peer| peer.stack.state.discard());
                Ok(())
            }
            End::Stop(_) => Ok(()),
            _ => refuse(lane, "a finish or a reset on a subscribed track"),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), ProviderError>> {
        self.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }

    /// A track ends only with its connection: the link is let go of locally.
    fn poll_close(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        close: Option<&Close>,
    ) -> Poll<Result<(), ProviderError>> {
        self.shared.sound()?;
        plain(close)?;
        self.shared.poll(cx, |_| Poll::Ready(Ok(())))
    }
}

#[cfg(test)]
mod tests;
