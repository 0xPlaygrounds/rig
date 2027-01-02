//! The two halves of an accepted socket. The caller polls both itself, each
//! poll in the runtime context of [`crate::runtime`].

use crate::http_client::Error;
use crate::ws_client::{CloseFrame, Frame};
use futures::{Sink, Stream};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Wake, Waker, ready};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::runtime::Handle;
use tokio_tungstenite::tungstenite::protocol::CloseFrame as TungsteniteCloseFrame;
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{self, Message},
};

/// One socket behind both halves. Dropping the last half drops the
/// transport; a poll that was cancelled leaves unread frames in the socket.
struct Shared<S> {
    socket: Mutex<WebSocketStream<S>>,
    handle: Handle,
    writers: Arc<Writers>,
    /// Pre-built waker for `writers`, reused across write polls so no `Arc`
    /// clone or `Waker` construction runs on every `poll_ready` / `poll_flush`.
    write_waker: Waker,
}

/// The task each half last polled a write from: the sender, and the reader
/// while it flushes the reply to a close. The socket keeps one waker for its
/// writes, and this is the only one it is given: it wakes the tasks that
/// wait when it is woken, whichever poll handed it over last.
#[derive(Default)]
struct Writers(Mutex<[Option<Waker>; 2]>);

impl Writers {
    fn waiting(&self) -> std::sync::MutexGuard<'_, [Option<Waker>; 2]> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Wake for Writers {
    fn wake(self: Arc<Self>) {
        // Woken with the lock released: a waker may run its task at once.
        let waiting = self.waiting().clone();
        waiting.iter().flatten().for_each(Waker::wake_by_ref);
    }
}

impl<S> Shared<S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    /// One poll of the socket, in the runtime's context. The lock is held
    /// for that poll only, so a poisoned one guards nothing half-done.
    fn poll<T>(&self, poll: impl FnOnce(Pin<&mut WebSocketStream<S>>) -> T) -> T {
        let _entered = self.handle.enter();
        let mut socket = self.socket.lock().unwrap_or_else(PoisonError::into_inner);
        poll(Pin::new(&mut socket))
    }

    /// Note that the half `me` waits on a write without cloning the waker if
    /// the stored one already wakes the same task.
    fn register(&self, me: usize, cx: &Context<'_>) -> &Waker {
        if let Some(mine) = self.writers.waiting().get_mut(me)
            && !mine.as_ref().is_some_and(|w| w.will_wake(cx.waker()))
        {
            *mine = Some(cx.waker().clone());
        }
        &self.write_waker
    }

    /// One poll of the socket's write side for the half `me`, which wakes
    /// the other half too while that one waits on a write.
    fn write<T>(
        &self,
        me: usize,
        cx: &mut Context<'_>,
        poll: impl FnOnce(Pin<&mut WebSocketStream<S>>, &mut Context<'_>) -> Poll<T>,
    ) -> Poll<T> {
        let both = self.register(me, cx);
        let polled = self.poll(|socket| poll(socket, &mut Context::from_waker(both)));
        if polled.is_ready() {
            self.writers.waiting().get_mut(me).map(Option::take);
        }
        polled
    }

    /// Flush the socket, then its transport, for the half `me`.
    fn flush(&self, me: usize, cx: &mut Context<'_>) -> Poll<Result<(), tungstenite::Error>> {
        self.write(me, cx, |mut socket, cx| {
            ready!(socket.as_mut().poll_flush(cx))?;
            // A server's flush of its reply to a close skips the transport's
            // own flush, and a buffering one such as TLS would keep the reply.
            // Until the peer's close, the socket's flush reports the
            // transport's errors. After it, a peer that dropped the transport
            // loses only the reply, and its close must still be read.
            let transport = Pin::new(socket.get_mut().get_mut());
            transport.poll_flush(cx).map(|_| Ok(()))
        })
    }
}

/// The sending half. Its close flushes and sends no frame.
pub(crate) struct Up<S>(Arc<Shared<S>>);

/// The reading half, with the peer's close while the reply to it is flushed.
pub(crate) struct Down<S> {
    shared: Arc<Shared<S>>,
    closed: Option<Frame>,
}

/// `socket` as its two halves, polled in the context of `handle`.
pub(crate) fn split<S>(socket: WebSocketStream<S>, handle: Handle) -> (Up<S>, Down<S>)
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let socket = Mutex::new(socket);
    let writers: Arc<Writers> = Arc::default();
    let write_waker = Waker::from(writers.clone());
    let shared = Arc::new(Shared {
        socket,
        handle,
        writers,
        write_waker,
    });
    let closed = None;
    (Up(shared.clone()), Down { shared, closed })
}

impl<S> Sink<Frame> for Up<S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    type Error = Error;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        let ready = self.0.write(0, cx, |socket, cx| socket.poll_ready(cx));
        ready.map_err(super::from_tungstenite)
    }

    fn start_send(self: Pin<&mut Self>, frame: Frame) -> Result<(), Error> {
        let sent = self.0.poll(|socket| socket.start_send(into_message(frame)));
        sent.map_err(super::from_tungstenite)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.0.flush(0, cx).map_err(super::from_tungstenite)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.poll_flush(cx)
    }
}

impl<S> Stream for Down<S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    type Item = Result<Frame, Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame, Error>>> {
        let this = self.get_mut();
        while this.closed.is_none() {
            let next = this.shared.poll(|socket| socket.poll_next(cx));
            match ready!(next) {
                Some(Ok(message)) => match from_message(message) {
                    Some(closed @ Frame::Close(_)) => this.closed = Some(closed),
                    Some(frame) => return Poll::Ready(Some(Ok(frame))),
                    // A raw frame carries no protocol payload.
                    None => {}
                },
                // A peer that dropped the transport sent no close: the
                // stream ends, and its reader sees that none came.
                None
                | Some(Err(tungstenite::Error::Protocol(
                    tungstenite::error::ProtocolError::ResetWithoutClosingHandshake,
                ))) => return Poll::Ready(None),
                Some(Err(error)) => return Poll::Ready(Some(Err(super::from_tungstenite(error)))),
            }
        }
        // tungstenite queued the reply when it read the close.
        let flushed = ready!(this.shared.flush(1, cx));
        let closed = this.closed.take().map(Ok);
        Poll::Ready(match flushed {
            // A transport that failed after the peer's close loses only the reply.
            Ok(()) | Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::Io(_)) => {
                closed
            }
            Err(error) => Some(Err(super::from_tungstenite(error))),
        })
    }
}

fn into_message(frame: Frame) -> Message {
    match frame {
        Frame::Text(text) => Message::text(text),
        Frame::Binary(bytes) => Message::binary(bytes),
        Frame::Ping(bytes) => Message::Ping(bytes),
        Frame::Pong(bytes) => Message::Pong(bytes),
        Frame::Close(frame) => Message::Close(frame.map(|frame| TungsteniteCloseFrame {
            code: frame.code.into(),
            reason: frame.reason.into(),
        })),
    }
}

/// Convert a tungstenite message to a transport frame, returning `None` for raw
/// frames without a session-level protocol payload.
fn from_message(message: Message) -> Option<Frame> {
    Some(match message {
        Message::Text(text) => {
            let bytes: tungstenite::Bytes = text.into();
            Frame::Text(crate::http_client::lossy_text(bytes.into()))
        }
        Message::Binary(bytes) => Frame::Binary(bytes),
        Message::Ping(bytes) => Frame::Ping(bytes),
        Message::Pong(bytes) => Frame::Pong(bytes),
        Message::Close(frame) => Frame::Close(frame.map(|frame| CloseFrame {
            code: frame.code.into(),
            reason: frame.reason.to_string(),
        })),
        Message::Frame(_) => return None,
    })
}

#[cfg(test)]
mod tests;
