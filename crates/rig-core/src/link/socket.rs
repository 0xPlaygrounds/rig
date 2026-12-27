//! A websocket as a link. [`opened`] is the only place an accepted socket
//! becomes one: a folded link whose frames are the socket's text messages,
//! all on the main lane, with the handshake's status and headers. It sends
//! at most one close frame for a link's close, however the close reaches it,
//! and none once the peer's close was read.
//!
//! ```
//! use rig_core::link::{Sole, socket};
//! use rig_core::ws_client::WebSocket;
//!
//! fn link(socket: WebSocket) -> rig_core::driver::Opened<String, String, Sole> {
//!     socket::opened(socket)
//! }
//! ```

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::task::{Context, Poll, ready};

use futures::{Sink, StreamExt, stream};

use super::{Close, Lane, Ordered, Outgoing, Protocol, Recv};
use crate::driver::{Exchange, Opened, Opening, Transport};
use crate::error::{LinkError, ProviderError, ResponseError, ResponseFault};
use crate::http_client::{NoBody, Request};
use crate::ws_client::{CloseFrame, ConnectOptions, Frame, WebSocket, WebSocketClientExt};

/// What each half tells the other about the two closes.
#[derive(Default)]
struct Closes {
    /// This side's close began: its close frame was made, or found not owed.
    local: AtomicBool,
    /// The peer's close frame was read.
    peer: AtomicBool,
}

impl Closes {
    /// The close frame this side owes for a close with `status`, asked once
    /// for the status and once for the sink's close. Only the first call can
    /// give a frame, and none is owed once the peer closed: the backend's
    /// reply settled that. A status that cannot go is refused, never dropped,
    /// and begins no close.
    fn local(&self, status: Option<Close>) -> Result<Option<Frame>, ProviderError> {
        let (began, answered) = (|| self.local.swap(true, Relaxed), self.peer.load(Relaxed));
        let Some(Close { code, reason }) = status else {
            return Ok((!began() && !answered).then_some(Frame::Close(None)));
        };
        // A control frame carries 125 bytes, two of them the code, and only
        // these codes may be sent in one (RFC 6455 section 7.4).
        match u16::try_from(code) {
            Ok(code @ (1000..=1003 | 1007..=1014 | 3000..=4999))
                if reason.len() <= 123 && !answered && !began() =>
            {
                Ok(Some(Frame::Close(Some(CloseFrame { code, reason }))))
            }
            _ => Err(LinkError::unsupported("a close status this websocket cannot carry").into()),
        }
    }
}

/// The sending half: text frames, and at most one close frame.
struct Up {
    #[cfg(not(target_family = "wasm"))]
    sink: Pin<Box<dyn Sink<Frame, Error = crate::http_client::Error> + Send>>,
    #[cfg(target_family = "wasm")]
    sink: Pin<Box<dyn Sink<Frame, Error = crate::http_client::Error>>>,
    closes: Arc<Closes>,
    /// Once the sink's close began: the close frame it found owed and has not sent yet.
    owed: Option<Option<Frame>>,
}

impl Up {
    fn sent(sent: Result<(), crate::http_client::Error>) -> Result<(), ProviderError> {
        sent.map_err(ProviderError::from_transport_error)
    }
}

impl Sink<Outgoing<String>> for Up {
    type Error = ProviderError;

    fn poll_ready(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.sink.as_mut().poll_ready(cx).map(Self::sent)
    }

    fn start_send(mut self: Pin<&mut Self>, out: Outgoing<String>) -> Result<(), Self::Error> {
        let frame = match out {
            Outgoing::Frame(text) => Frame::Text(text),
            Outgoing::Ping(payload) => Frame::Ping(payload),
            Outgoing::Close(status) => match self.closes.local(Some(status))? {
                Some(close) => close,
                None => return Ok(()),
            },
        };
        Self::sent(self.sink.as_mut().start_send(frame))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.sink.as_mut().poll_flush(cx).map(Self::sent)
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        if self.owed.is_none() {
            self.owed = Some(self.closes.local(None)?);
        }
        // The peer's close, read while this one waited for room, settled it.
        if matches!(self.owed, Some(Some(_))) && !self.closes.peer.load(Relaxed) {
            ready!(self.as_mut().poll_ready(cx))?;
            if let Some(close) = self.owed.replace(None).flatten() {
                Self::sent(self.sink.as_mut().start_send(close))?;
            }
        }
        self.sink.as_mut().poll_close(cx).map(Self::sent)
    }
}

/// `socket` as a folded link of text frames on the main lane.
///
/// A text message is a frame, and so is a binary one that is UTF-8. Pongs
/// are forwarded. The backend answers pings, and a read yields after 64
/// consecutive pings. The peer's close frame is the link's `Closed`, with its status.
///
/// A close sends one close frame at most: with the status when the link was
/// given one, and otherwise with none when its sink is closed. No frame is
/// sent once the peer's close was read, and a status asked for then is
/// [`LinkError::Unsupported`], as is one a close frame cannot carry.
///
/// The stream's end without a close frame is [`ProviderError::Truncated`]
/// before this side's close began, and the link's end after it.
pub fn opened<L: Lane>(socket: WebSocket) -> Opened<String, String, L> {
    let closes = Arc::new(Closes::default());
    let read = closes.clone();
    let mut incoming = Some(socket.stream);
    let mut skipped = 0_u8;
    let down = stream::poll_fn(move |cx| {
        loop {
            let Some(stream) = &mut incoming else {
                return Poll::Ready(None);
            };
            let item = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(Frame::Ping(_))) => {
                    skipped = skipped.wrapping_add(1) % 64;
                    if skipped != 0 {
                        continue;
                    }
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                Some(Ok(Frame::Text(text))) => Ok(Recv::Frame(L::MAIN, text)),
                Some(Ok(Frame::Binary(bytes))) => String::from_utf8(bytes.into())
                    .map(|text| Recv::Frame(L::MAIN, text))
                    .map_err(|error| {
                        let detail = "a binary message is not UTF-8 text";
                        ResponseError::new(ResponseFault::Malformed, detail)
                            .caused_by(error.utf8_error())
                            .into()
                    }),
                Some(Ok(Frame::Pong(bytes))) => Ok(Recv::Pong(bytes)),
                Some(Ok(Frame::Close(status))) => {
                    read.peer.store(true, Relaxed);
                    Ok(Recv::Closed(
                        status.map(|close| Close::new(close.code.into(), close.reason)),
                    ))
                }
                Some(Err(error)) => Err(ProviderError::from_transport_error(error)),
                None => {
                    incoming = None;
                    let closing = read.local.load(Relaxed) || read.peer.load(Relaxed);
                    return Poll::Ready((!closing).then_some(Err(ProviderError::Truncated)));
                }
            };
            skipped = 0;
            return Poll::Ready(Some(item));
        }
    });
    let up = Up {
        sink: socket.sink,
        closes,
        owed: None,
    };
    Opened::duplex(up, down).with_http(socket.status, socket.headers)
}

/// A websocket backend as an edge: it opens the link of every wire whose
/// dial is the handshake request and whose frames are text, with [`opened`].
/// A rejected upgrade fails the opening with its status and body.
#[derive(Clone)]
pub struct Sockets<W> {
    backend: W,
    timeout: Option<std::time::Duration>,
}

impl<W: WebSocketClientExt> Sockets<W> {
    /// Sockets of `backend`, each given 30 seconds to connect.
    pub fn new(backend: W) -> Self {
        let timeout = Some(std::time::Duration::from_secs(30));
        Self { backend, timeout }
    }

    /// Give each connection `timeout` to open, or no limit.
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
        self.timeout = timeout;
        self
    }
}

impl<P, W> Transport<P> for Sockets<W>
where
    P: Protocol<Dial = Request<NoBody>, Up = String, Down = String, Mode = Ordered>,
    W: WebSocketClientExt,
{
    fn send(&self, dial: Request<NoBody>, _: Exchange) -> Opening<String, String, P::Lane> {
        let options = ConnectOptions::new().with_timeout(self.timeout);
        let backend = self.backend.clone();
        Opening::new(async move {
            let socket = backend.connect(dial, options).await;
            Ok(opened(socket.map_err(ProviderError::from_transport_error)?))
        })
    }
}

#[cfg(test)]
mod tests;
