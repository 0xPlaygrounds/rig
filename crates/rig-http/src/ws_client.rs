//! Transport-independent websocket handshakes, sockets, and frames.
//! Backends preserve rejected upgrades as HTTP errors with status, headers, and body.
//!
//! ```
//! use rig_http::ws_client::websocket_url;
//!
//! assert_eq!(websocket_url("https://example.com/v1", "responses")?,
//!            "wss://example.com/v1/responses");
//! # Ok::<(), rig_http::http_client::Error>(())
//! ```

use crate::http_client::{Error, NoBody, Request};
use crate::wasm_compat::{WasmBoxedStream, WasmCompatSend, WasmCompatSync};
use bytes::Bytes;
use futures::Sink;
use std::pin::Pin;
use std::time::Duration;

/// One websocket data or control frame, in either direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frame {
    /// A UTF-8 text frame.
    Text(String),
    /// A binary frame.
    Binary(Bytes),
    /// A ping, with its application payload.
    Ping(Bytes),
    /// A pong, with its application payload.
    Pong(Bytes),
    /// A close frame, with the peer's status and reason when it sent one.
    Close(Option<CloseFrame>),
}

/// The status code and reason carried by a websocket close frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloseFrame {
    /// The RFC 6455 close code.
    pub code: u16,
    /// The peer's reason, empty when it sent none.
    pub reason: String,
}

/// Options enforced by the backend during the handshake.
#[derive(Clone, Debug, Default)]
pub struct ConnectOptions {
    /// Backend-enforced handshake timeout, separate from session event timeouts.
    /// `None` imposes no handshake deadline.
    pub timeout: Option<Duration>,
}

impl ConnectOptions {
    /// Options with no connect timeout.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the handshake timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }
}

/// Opens websocket connections from requests with WS(S) URIs and authentication
/// headers. Backends supply websocket handshake headers such as
/// `Sec-WebSocket-Key`; callers must not supply those headers.
pub trait WebSocketClientExt: Clone + WasmCompatSend + WasmCompatSync + 'static {
    /// Opens a connection and returns the accepted socket. A rejected upgrade
    /// is the error, with its HTTP status, headers, and response body.
    fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> impl Future<Output = Result<WebSocket, Error>> + WasmCompatSend;
}

/// One accepted websocket: what the handshake answered, and the socket as a
/// sink and a stream of frames that are polled independently.
///
/// A close is a [`Frame::Close`] sent like any frame. Closing the sink only
/// flushes it and starts no close. The backend answers a ping itself, and has
/// flushed the reply it owes to the peer's close, if any, before the stream
/// yields that close. Those automatic pong and close replies are not reported:
/// they do not pass through the sink, while the ping and the peer's close do
/// reach the stream.
///
/// The stream ends when the transport does: after the peer's close, or with no
/// close frame when the peer dropped the transport, which is for the reader to
/// tell apart. Dropping both halves drops the transport
/// with no closing handshake.
pub struct WebSocket {
    /// The status of the handshake's reply.
    pub status: http::StatusCode,
    /// Its headers.
    pub headers: http::HeaderMap,
    /// The sending half.
    #[cfg(not(target_family = "wasm"))]
    pub sink: Pin<Box<dyn Sink<Frame, Error = Error> + Send>>,
    /// The sending half.
    #[cfg(target_family = "wasm")]
    pub sink: Pin<Box<dyn Sink<Frame, Error = Error>>>,
    /// The reading half.
    pub stream: WasmBoxedStream<'static, Result<Frame, Error>>,
}

/// A base URL that cannot be turned into a websocket URL.
#[derive(Debug, thiserror::Error)]
pub enum InvalidWebSocketUrl {
    /// It does not parse.
    #[error("invalid websocket base URL: {0}: {1}")]
    Parse(String, #[source] url::ParseError),
    /// Its scheme is none of `http`, `https`, `ws` and `wss`.
    #[error("invalid websocket base URL: unsupported base URL scheme for websocket mode: {0}")]
    Scheme(String),
}

/// Appends `path` to a base URL, converting HTTP(S) to WS(S) and retaining
/// existing WS(S) schemes, query, and fragment. Trims boundary slashes from the
/// appended path. Returns an error for invalid URLs or unsupported schemes.
pub fn websocket_url(base_url: &str, path: &str) -> Result<String, Error> {
    let mut url = url::Url::parse(base_url).map_err(|error| {
        Error::permanent(InvalidWebSocketUrl::Parse(base_url.to_owned(), error))
    })?;
    let unsupported =
        |scheme: &str| Error::permanent(InvalidWebSocketUrl::Scheme(scheme.to_owned()));
    let scheme = match url.scheme() {
        "https" | "wss" => "wss",
        "http" | "ws" => "ws",
        other => return Err(unsupported(other)),
    };
    url.set_scheme(scheme).map_err(|()| unsupported(scheme))?;

    let path = format!(
        "{}/{}",
        url.path().trim_end_matches('/'),
        path.trim_matches('/')
    );
    url.set_path(&path);
    Ok(url.into())
}

#[cfg(test)]
mod tests;
