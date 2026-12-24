//! The server side: a socket whose handshake is complete as a [`WebSocket`].
//! The server owns its listener and its handshake.

use crate::http_client::Error;
use crate::ws_client::WebSocket;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;

/// A socket built with a write buffer, which cannot be changed afterwards.
#[derive(Debug, thiserror::Error)]
#[error("the websocket has a write buffer of {0} bytes: build it with write_buffer_size(0)")]
struct BufferedWrites(usize);

/// A server's upgraded `socket` as a [`WebSocket`], with status 101 and empty
/// headers. A caller that knows the headers it replied with assigns them.
///
/// Build `socket` with `write_buffer_size(0)`, and call [`tune`] on the raw
/// [`TcpStream`] before TLS or an HTTP upgrade takes it. This function cannot
/// reach the socket through `S`, so it does not check that `tune` ran.
///
/// ```no_run
/// use rig_http::tungstenite::tokio_tungstenite::accept_async_with_config;
/// use rig_http::tungstenite::tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
/// use rig_http::tungstenite::{accepted, tune};
///
/// async fn serve(listener: tokio::net::TcpListener) -> Result<(), Box<dyn std::error::Error>> {
///     let (stream, _) = listener.accept().await?;
///     tune(&stream)?;
///     let config = WebSocketConfig::default().write_buffer_size(0);
///     let socket = accept_async_with_config(stream, Some(config)).await?;
///     let socket = accepted(socket)?;
///     Ok(())
/// }
/// ```
///
/// tungstenite does not limit its queued writes by default, so a peer that
/// pings and never reads grows the server's memory. A server open to untrusted
/// peers sets `max_write_buffer_size` above its largest outgoing frame, as a
/// larger frame is refused.
///
/// After an HTTP upgrade, wrap the upgraded I/O with
/// `WebSocketStream::from_raw_socket(io, Role::Server, Some(config))`. The I/O
/// must implement tokio's [`AsyncRead`] and [`AsyncWrite`]: hyper 1's
/// `Upgraded` does not, and `hyper_util::rt::TokioIo` adapts it. Do not
/// take the I/O out of an accepted `WebSocketStream`: bytes already read are
/// lost.
///
/// After the closing handshake the stream ends, but the transport closes only
/// when both halves are dropped. Drop them then: the peer waits for the server
/// to close it. Dropping a TLS transport sends no `close_notify`, so a strict
/// TLS peer may report an unexpected end of file after the close frame.
///
/// The halves are polled in the context of [`crate::runtime::handle`] as of
/// this call. The I/O stays registered with the runtime that created it, which
/// must stay driven while the halves are used.
///
/// # Errors
///
/// A permanent error when `socket` has a nonzero write buffer, and as
/// [`crate::runtime::handle`].
pub fn accepted<S>(socket: WebSocketStream<S>) -> Result<WebSocket, Error>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let buffer = socket.get_config().write_buffer_size;
    if buffer != 0 {
        return Err(Error::permanent(BufferedWrites(buffer)));
    }
    Ok(super::web_socket(
        socket,
        crate::runtime::handle()?,
        http::StatusCode::SWITCHING_PROTOCOLS,
        http::HeaderMap::new(),
    ))
}

/// Set `TCP_NODELAY` on a server's `socket`, and on Linux and Android a
/// `TCP_NOTSENT_LOWAT` of 4 KiB. Other systems get no bound on unsent bytes.
///
/// Call it on the accepted stream before TLS or an HTTP upgrade hides it from
/// the server. [`accepted()`] cannot check that it ran.
///
/// # Errors
///
/// When the system refuses an option.
pub fn tune(socket: &TcpStream) -> Result<(), Error> {
    let failed = |error: std::io::Error| super::from_tungstenite(error.into());
    socket.set_nodelay(true).map_err(failed)?;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    super::bound_unsent(socket).map_err(failed)?;
    Ok(())
}

#[cfg(test)]
mod tests;
