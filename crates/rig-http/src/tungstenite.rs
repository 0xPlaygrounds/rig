//! Native [`WebSocketClientExt`] implementation over tokio-tungstenite.
//! The caller polls each socket in the current Tokio runtime or the lazy
//! fallback provided by [`crate::runtime`]. A server's upgraded socket becomes
//! the same [`WebSocket`] through [`accepted()`].
//!
//! ```
//! let backend = rig_http::tungstenite::TungsteniteClient::new();
//! ```

pub use accepted::{accepted, tune};
pub use tokio_tungstenite;

mod accepted;
mod connection;

use crate::http_client::{Error, NoBody, Request};
use crate::ws_client::{ConnectOptions, WebSocket, WebSocketClientExt};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::runtime::Handle;
use tokio_tungstenite::connect_async_with_config;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest};

/// A stateless websocket backend that takes handshake configuration from each
/// request.
///
/// Every socket is opened with the settings a folded link asks of its edge:
/// no user-space write buffer, `TCP_NODELAY`, and on Linux and Android a
/// `TCP_NOTSENT_LOWAT` of 4 KiB. On other systems no bound on the kernel's
/// unsent bytes is set. A setting that cannot be applied fails `connect`.
/// No bound on how long a control frame waits behind frames already handed
/// over is claimed on any system: this backend has not been measured.
#[derive(Clone, Copy, Debug, Default)]
pub struct TungsteniteClient;

impl TungsteniteClient {
    /// The bundled backend.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl WebSocketClientExt for TungsteniteClient {
    async fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket, Error> {
        let request = client_request(request)?;
        let handle = crate::runtime::handle()?;
        let (socket, response) =
            crate::runtime::bind(Box::pin(handshake(request, options.timeout)))?.await?;
        let (parts, _) = response.into_parts();
        Ok(web_socket(socket, handle, parts.status, parts.headers))
    }
}

fn web_socket<S>(
    socket: tokio_tungstenite::WebSocketStream<S>,
    handle: Handle,
    status: http::StatusCode,
    headers: http::HeaderMap,
) -> WebSocket
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (up, down) = connection::split(socket, handle);
    WebSocket {
        status,
        headers,
        sink: Box::pin(up),
        stream: Box::pin(down),
    }
}

/// Build a tungstenite handshake request, returning an error for an invalid URI.
/// Caller headers, including authentication, override generated handshake headers.
fn client_request(
    request: Request<NoBody>,
) -> Result<tungstenite::handshake::client::Request, Error> {
    let (parts, _) = request.into_parts();
    let mut request = parts
        .uri
        .to_string()
        .into_client_request()
        .map_err(from_tungstenite)?;
    for (name, value) in &parts.headers {
        request.headers_mut().insert(name, value.clone());
    }
    Ok(request)
}

/// A handshake that did not complete in time.
#[derive(Debug, thiserror::Error)]
#[error("timed out connecting the websocket after {0:?}")]
struct ConnectTimeout(Duration);

async fn handshake(
    request: tungstenite::handshake::client::Request,
    timeout: Option<Duration>,
) -> Result<
    (
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        tungstenite::handshake::client::Response,
    ),
    Error,
> {
    let connect = async {
        // No user-space write buffer and no send delay: a setting that
        // cannot be applied fails the connection.
        let config = WebSocketConfig::default().write_buffer_size(0);
        let connected = connect_async_with_config(request, Some(config), true).await;
        let (socket, response) = connected.map_err(from_tungstenite)?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        bound_unsent(socket.get_ref().get_ref()).map_err(|error| from_tungstenite(error.into()))?;
        Ok((socket, response))
    };

    match timeout {
        Some(timeout) => crate::wasm_compat::timeout(timeout, connect)
            .await
            .map_err(|_| Error::transient(ConnectTimeout(timeout)))?,
        None => connect.await,
    }
}

/// Set `TCP_NOTSENT_LOWAT` to 4 KiB: the kernel reports the socket writable
/// only while it holds fewer unsent bytes than that.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn bound_unsent(socket: &tokio::net::TcpStream) -> std::io::Result<()> {
    socket2::SockRef::from(socket).set_tcp_notsent_lowat(4 * 1024)
}

/// Convert a tungstenite failure to a transport error, preserving the status,
/// headers, and body of a rejected upgrade. A connection that dropped or
/// could not be made, and any TLS failure, is [`Error::Transient`]; a URL,
/// request, message or protocol error that the same send meets again is
/// [`Error::Permanent`].
fn from_tungstenite(error: tungstenite::Error) -> Error {
    use tungstenite::error::{ProtocolError, UrlError};
    match error {
        tungstenite::Error::Http(response) => {
            let (parts, body) = (*response).into_parts();
            let body = body
                .map(|body| String::from_utf8_lossy(&body).into_owned())
                .unwrap_or_default();
            Error::non_success_with_details(parts.status, parts.headers, body)
        }
        tungstenite::Error::ConnectionClosed
        | tungstenite::Error::WriteBufferFull(_)
        | tungstenite::Error::Url(UrlError::UnableToConnect(_))
        | tungstenite::Error::Protocol(
            ProtocolError::HandshakeIncomplete | ProtocolError::ResetWithoutClosingHandshake,
        ) => Error::transient(error),
        // rustls reports a certificate it rejects as invalid data.
        tungstenite::Error::Io(ref io) if io.kind() != std::io::ErrorKind::InvalidData => {
            Error::transient(error)
        }
        // native-tls reports a handshake the peer reset as it reports a
        // certificate it refused.
        tungstenite::Error::Tls(_) => Error::transient(error),
        error => Error::permanent(error),
    }
}

#[cfg(test)]
mod tests;
