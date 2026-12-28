//! Transport-independent HTTP requests, lazy response bodies, and errors.
//!
//! ```
//! use rig_http::http_client::{Bytes, Request};
//!
//! let request = Request::get("https://example.com/v1/models").body(Bytes::new())?;
//! assert_eq!(request.uri().path(), "/v1/models");
//! # Ok::<(), rig_http::http_client::Error>(())
//! ```

pub use bytes::Bytes;
pub use http::{
    HeaderMap, HeaderValue, Method, Request, Response, StatusCode, Uri, request::Builder,
};
mod erased;
pub mod framing;
pub mod middleware;
pub mod multipart;
use crate::wasm_compat::*;
pub use erased::DynHttpClient;
pub use middleware::{Exchange, HttpMiddleware};
pub use multipart::MultipartForm;

/// Request extension instructing transports not to follow HTTP redirects so a
/// 3xx response surfaces directly as a non-success error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoRedirects;

/// Why an HTTP request failed: a protocol or header error, a non-success
/// reply a caller rejected ([`reject_non_success`]), or the transport's own
/// error, which says whether sending the same request again may work.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The request could not be built.
    #[error("Http error: {0}")]
    Protocol(#[from] http::Error),
    /// Failed HTTP response preserving its status, body, and headers.
    /// `Display` omits the body; use [`Self::non_success_body`] for diagnostics.
    /// Transport failures without a response use [`Self::Transient`],
    /// [`Self::Permanent`] or a protocol variant.
    #[error("Invalid status code {status}")]
    InvalidStatusCodeWithDetails {
        /// The non-success status.
        status: StatusCode,
        /// The raw response body.
        body: String,
        /// The failed response's headers, verbatim.
        headers: http::HeaderMap,
    },
    /// The response stream ended before it was done.
    #[error("Stream ended")]
    StreamEnded,
    /// The response's content type was not the one expected.
    #[error("Invalid content type was returned: {0:?}")]
    InvalidContentType(HeaderValue),
    /// The transport failed without a reply, and sending the same request
    /// again may work: a refused or reset connection, a timeout, a body cut
    /// short.
    #[error("Http client error: {0}")]
    Transient(
        #[cfg(not(target_family = "wasm"))]
        #[source]
        Box<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")]
        #[source]
        Box<dyn std::error::Error>,
    ),
    /// The transport failed without a reply, and sending the same request
    /// again fails the same way: a request it cannot send as it is, missing
    /// credentials, a client that could not be built.
    #[error("Http client error: {0}")]
    Permanent(
        #[cfg(not(target_family = "wasm"))]
        #[source]
        Box<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")]
        #[source]
        Box<dyn std::error::Error>,
    ),
}

impl Error {
    /// Preserved HTTP failure status, or `None` for other error variants.
    pub fn non_success_status(&self) -> Option<StatusCode> {
        match self {
            Self::InvalidStatusCodeWithDetails { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// The response body this error preserved, when it has one. Companion to
    /// [`Self::non_success_status`] and [`Self::non_success_headers`].
    pub fn non_success_body(&self) -> Option<&str> {
        match self {
            Self::InvalidStatusCodeWithDetails { body, .. } => Some(body.as_str()),
            _ => None,
        }
    }

    /// Constructs a failure from its HTTP status, headers, and body without
    /// validating that the status is non-successful.
    pub fn non_success_with_details(status: StatusCode, headers: HeaderMap, body: String) -> Self {
        Self::InvalidStatusCodeWithDetails {
            status,
            body,
            headers,
        }
    }

    /// Returns the failed response's headers, when this error preserved them.
    /// Don't parse `Retry-After` from them by hand: a provider error carries
    /// these headers into rig-core's `ErrorReport`, whose `retry_after` reads
    /// every form of the wait a provider asks for.
    ///
    /// Returns `None` for a response-less failure: every non-success error
    /// carries its headers.
    pub fn non_success_headers(&self) -> Option<&HeaderMap> {
        match self {
            Self::InvalidStatusCodeWithDetails { headers, .. } => Some(headers),
            _ => None,
        }
    }

    /// Whether sending the same request again may pass: after `StreamEnded`
    /// and what the transport called [`Error::Transient`] it may, a status
    /// decides through [`retryable_status`], and after anything else
    /// (protocol, header and content-type errors, [`Error::Permanent`]) it
    /// does not. A retry may repeat a request the server already processed.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::StreamEnded | Self::Transient(_) => true,
            Self::InvalidStatusCodeWithDetails { status, .. } => {
                retryable_status(Some(status.as_u16()))
            }
            _ => false,
        }
    }

    /// A transport's own error after which sending the same request again
    /// may work, such as a reset connection or a timeout. A non-success
    /// reply goes through [`Error::non_success_with_details`] instead, so its
    /// status decides.
    pub fn transient(
        #[cfg(not(target_family = "wasm"))] error: impl Into<Box<dyn std::error::Error + Send + Sync>>,
        #[cfg(target_family = "wasm")] error: impl Into<Box<dyn std::error::Error>>,
    ) -> Self {
        Self::Transient(error.into())
    }

    /// A transport's own error that sending the same request again meets
    /// again, such as a request it cannot send or a client it could not
    /// build.
    pub fn permanent(
        #[cfg(not(target_family = "wasm"))] error: impl Into<Box<dyn std::error::Error + Send + Sync>>,
        #[cfg(target_family = "wasm")] error: impl Into<Box<dyn std::error::Error>>,
    ) -> Self {
        Self::Permanent(error.into())
    }
}

/// The one status → retryable table.
///
/// Request Timeout (408), Too Early (425), Too Many Requests (429) and every
/// server error (5xx) are retryable; every other status is not. A missing
/// status decides nothing here: a failure with no status is classified by
/// what its transport called it ([`Error::Transient`] or
/// [`Error::Permanent`]), not by what it lacks.
pub const fn retryable_status(status: Option<u16>) -> bool {
    matches!(status, Some(408 | 425 | 429 | 500..=599))
}

/// What a request carries: bytes, or a multipart form.
#[derive(Clone, Debug)]
pub enum RequestBody {
    /// A serialized body; a request with no body sends `Bytes::new()`.
    Bytes(Bytes),
    /// A multipart form, encoded by the transport.
    Multipart(MultipartForm),
}

impl From<Bytes> for RequestBody {
    fn from(bytes: Bytes) -> Self {
        Self::Bytes(bytes)
    }
}

impl From<MultipartForm> for RequestBody {
    fn from(form: MultipartForm) -> Self {
        Self::Multipart(form)
    }
}

/// The empty body of a WebSocket handshake request. An HTTP request with no
/// body sends `Bytes::new()`.
#[derive(Debug, Clone, Copy)]
pub struct NoBody;

impl From<NoBody> for Bytes {
    fn from(_: NoBody) -> Self {
        Bytes::new()
    }
}

/// The most of a non-success reply's body its error keeps.
pub const DEFAULT_ERROR_BODY_LIMIT: usize = 64 * 1024;

/// The head of a body, read by [`ResponseBody::read_bounded`].
#[derive(Debug)]
pub struct BoundedBody {
    /// At most the limit's bytes, in order.
    pub bytes: Bytes,
    /// Why reading stopped, independent of the number of retained bytes.
    pub end: BodyEnd,
}

/// The first condition that ended a bounded read.
#[derive(Debug)]
pub enum BodyEnd {
    /// The source ended within the limit.
    Complete,
    /// The source delivered more than the limit.
    Truncated,
    /// The source or the empty-chunk guard failed before completion.
    Failed(Error),
}

impl BoundedBody {
    /// Lossy UTF-8 of the bytes received, or the read error if no bytes arrived.
    /// The text may contain sensitive provider data.
    pub fn diagnostic(&self) -> String {
        match &self.end {
            BodyEnd::Failed(error) if self.bytes.is_empty() => {
                format!("failed to read error response body: {error}")
            }
            _ => String::from_utf8_lossy(&self.bytes).into_owned(),
        }
    }
}

/// The most empty chunks [`ResponseBody::read_bounded`] accepts before it gives up on a
/// body that never makes progress.
const MAX_EMPTY_CHUNKS: usize = 4096;

/// An HTTP reply's unread bytes. Polling yields the transport's chunks in order.
/// Dropping the body drops its source without polling it again.
#[non_exhaustive]
pub enum ResponseBody {
    /// No chunks.
    Empty,
    /// Exactly one chunk, even for zero bytes.
    Complete(Bytes),
    /// A live source or a replay with its original chunk boundaries.
    Streaming(WasmBoxedStream<'static, Result<Bytes, Error>>),
}

impl futures::Stream for ResponseBody {
    type Item = Result<Bytes, Error>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        let body = self.get_mut();
        match body {
            Self::Empty => Poll::Ready(None),
            Self::Complete(bytes) => {
                let chunk = std::mem::take(bytes);
                *body = Self::Empty;
                Poll::Ready(Some(Ok(chunk)))
            }
            Self::Streaming(stream) => stream.as_mut().poll_next(cx),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::Complete(_) => (1, Some(1)),
            Self::Streaming(stream) => stream.size_hint(),
        }
    }
}

impl ResponseBody {
    /// Own a lazy source without polling it.
    pub fn stream(
        source: impl futures::Stream<Item = Result<Bytes, Error>> + WasmCompatSend + 'static,
    ) -> Self {
        Self::Streaming(Box::pin(source))
    }

    /// Reads the remaining body without a size limit. A body of one chunk is returned uncopied.
    pub async fn read_all(mut self) -> Result<Bytes, Error> {
        use futures::StreamExt;
        let Some(first) = self.next().await.transpose()? else {
            return Ok(Bytes::new());
        };
        let Some(second) = self.next().await.transpose()? else {
            return Ok(first);
        };
        let mut all = [first, second].concat();
        while let Some(chunk) = self.next().await {
            all.extend_from_slice(&chunk?);
        }
        Ok(all.into())
    }

    /// Keeps at most `limit` bytes. Stops on the first chunk past the limit.
    /// A read error or more than 4096 empty chunks ends the read and keeps
    /// the bytes before the failure.
    pub async fn read_bounded(self, limit: usize) -> BoundedBody {
        self.read_prefix(limit, limit).await
    }

    // Count the entire response against the limit even when only a diagnostic prefix is needed.
    async fn read_prefix(mut self, mut remaining: usize, keep: usize) -> BoundedBody {
        use futures::StreamExt;
        let mut bytes = Vec::new();
        let mut empty = 0;
        let end = loop {
            let chunk = match self.next().await {
                Some(Ok(chunk)) => chunk,
                Some(Err(error)) => break BodyEnd::Failed(error),
                None => break BodyEnd::Complete,
            };
            if chunk.is_empty() {
                empty += 1;
                if empty > MAX_EMPTY_CHUNKS {
                    break BodyEnd::Failed(Error::transient(
                        "response body sent too many empty chunks",
                    ));
                }
                continue;
            }
            let room = keep.saturating_sub(bytes.len());
            bytes.extend_from_slice(chunk.get(..room).unwrap_or(&chunk));
            let Some(left) = remaining.checked_sub(chunk.len()) else {
                break BodyEnd::Truncated;
            };
            remaining = left;
        };
        BoundedBody {
            bytes: bytes.into(),
            end,
        }
    }

    /// Reads a non-success body under a hard response limit. Returns `None` on
    /// excess. Counts past the diagnostic prefix without storing the rest. A
    /// failed read keeps only provider bytes, not local error text.
    pub async fn read_limited_error_body(self, limit: usize) -> Option<String> {
        // Allow for a leading BOM and one byte to distinguish exact fit from truncation.
        let keep = limit.min(DEFAULT_ERROR_BODY_LIMIT + BOM.len() + 1);
        let read = self.read_prefix(limit, keep).await;
        (!matches!(read.end, BodyEnd::Truncated)).then(|| error_text(read))
    }
}

const BOM: &[u8] = b"\xef\xbb\xbf";

fn error_text(read: BoundedBody) -> String {
    let bytes = Vec::from(read.bytes);
    let body = bytes.strip_prefix(BOM).unwrap_or(&bytes);
    let prefix = body.get(..DEFAULT_ERROR_BODY_LIMIT).unwrap_or(body);
    let truncated = matches!(read.end, BodyEnd::Truncated) || prefix.len() < body.len();
    // Reuse a full buffer without retaining spare capacity on the error.
    let mut text = if prefix.len() == bytes.capacity() {
        lossy_text(bytes)
    } else {
        String::from_utf8_lossy(prefix).into_owned()
    };
    if truncated {
        text.push_str("\n[Response body truncated after 64 KiB]");
    }
    text
}

/// Transfer the transport's buffer to the text when it is valid UTF-8.
pub(crate) fn lossy_text(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes)
        .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
}

/// The error a non-success reply becomes: its status and headers, and at
/// most the first [`DEFAULT_ERROR_BODY_LIMIT`] bytes of its body as UTF-8
/// text (a leading BOM dropped, invalid bytes replaced), with a truncation
/// marker when there was more. The bytes read before a read error are kept;
/// with none, the error is the text. Every caller builds the error here, so
/// the same reply gives the same error whichever transport carried it.
pub async fn into_status_error(
    status: StatusCode,
    headers: HeaderMap,
    body: ResponseBody,
) -> Error {
    let read = body.read_bounded(DEFAULT_ERROR_BODY_LIMIT).await;
    let text = if read.bytes.is_empty() {
        read.diagnostic()
    } else {
        error_text(read)
    };
    Error::non_success_with_details(status, headers, text)
}

/// `response` when its status is a success, else its [`into_status_error`].
pub async fn reject_non_success(
    response: Response<ResponseBody>,
) -> Result<Response<ResponseBody>, Error> {
    if response.status().is_success() {
        return Ok(response);
    }
    let (parts, body) = response.into_parts();
    Err(into_status_error(parts.status, parts.headers, body).await)
}

/// An HTTP client Rig sends through.
///
/// `rig-reqwest`'s `ReqwestClient` is the bundled implementation; a provider
/// configuration takes any implementation with `connect(client)`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an HTTP client Rig can send through",
    label = "not an `HttpClientExt`",
    note = "use `rig_reqwest::ReqwestClient` (wrap a configured `reqwest::Client` with `ReqwestClient::from(client)`), erase a client with `DynHttpClient::new(client)`, or implement `HttpClientExt`; a provider configuration takes it with `.connect(client)`"
)]
pub trait HttpClientExt: WasmCompatSend + WasmCompatSync {
    /// Sends `req` and returns the reply's head with its body's chunks.
    /// Every status, a 4xx or 5xx included, is `Ok`: a caller rejects one
    /// with [`reject_non_success`]. `Err` is a failure with no reply.
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static;
}

#[cfg(test)]
mod non_success_header_tests;
